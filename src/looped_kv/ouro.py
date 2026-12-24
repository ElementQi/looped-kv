"""Frozen Ouro reference for writer/reader interventions at a token boundary."""

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from looped_kv import Policy, relax_update

NATIVE = Policy.parse("1234")


def load_ouro(checkpoint: Path, device: str = "cuda"):
    """Load a trusted local ByteDance Ouro snapshot, including its modeling code."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if model.config.model_type != "ouro" or model.config.total_ut_steps != 4:
        raise ValueError("Expected four-pass Ouro")
    return model.eval().requires_grad_(False).to(device)


class Replay:
    """Tokenwise SDPA with four scratch banks to match the evaluation protocol.

    The serving backend uses physical two-bank storage. Here each pass has a
    private scratch row for fresh self KV. After the token finishes we route its
    writes into the rows that later tokens will read.
    """

    def __init__(
        self,
        model,
        batch: int,
        capacity: int,
        *,
        extra_passes: int = 0,
        layout: str = "rtr-ro",
        alpha: float = 0.5,
    ):
        if batch < 1 or capacity < 1 or extra_passes < 0:
            raise ValueError("Invalid batch, capacity or extra depth")
        if layout not in ("rtr-ro", "rtr-ow"):
            raise ValueError("layout must be 'rtr-ro' or 'rtr-ow'")
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must lie in (0, 1]")
        self.model = model
        self.batch = batch
        self.extra_passes = extra_passes
        self.layout = layout
        self.alpha = alpha
        c = model.config
        self.layers = c.num_hidden_layers
        self.device = model.device
        self.kv = torch.zeros(
            4,
            self.layers,
            2,
            batch,
            c.num_key_value_heads,
            capacity,
            c.head_dim,
            device=self.device,
            dtype=model.dtype,
        )
        self.columns = torch.arange(capacity, device=self.device)
        self.starts = torch.zeros(batch, dtype=torch.long, device=self.device)
        self.position = torch.zeros(1, dtype=torch.long, device=self.device)
        self.tokens = torch.zeros((batch, 1), dtype=torch.long, device=self.device)
        self.sources = torch.arange(4, device=self.device)
        self._graph = None

    def update(self, key, value, layer_idx, cache_kwargs=None):
        """Ouro calls this after rotary embedding and before attention."""
        step, layer = divmod(layer_idx, self.layers)
        k, v = self.kv[step, layer].unbind(0)
        if self._writing:
            k.index_copy_(2, self.position, key)
            v.index_copy_(2, self.position, value)
        return k, v

    def _route(self, positions: Tensor) -> None:
        # Gather all sources before modifying any destination, including swaps.
        rows = self.kv.index_select(-2, positions).index_select(0, self.sources)
        self.kv.index_copy_(-2, positions, rows)

    def _step(self) -> Tensor:
        core = self.model.model
        pos = (self.position[None, :] - self.starts[:, None]).clamp_min(0)
        h = core.embed_tokens(self.tokens)
        rotary = core.rotary_emb(h, pos)
        visible = (self.columns >= self.starts[:, None]) & (self.columns <= self.position)
        mask = torch.zeros_like(visible, dtype=h.dtype).masked_fill_(
            ~visible, torch.finfo(h.dtype).min
        )
        for step in range(4 + self.extra_passes):
            self._writing = step < 4 or self.layout == "rtr-ow"
            previous = h
            for layer in core.layers:
                h = layer(
                    h,
                    attention_mask=mask[:, None, None, :],
                    position_ids=pos,
                    past_key_value=self,
                    use_cache=True,
                    cache_position=self.position,
                    position_embeddings=rotary,
                    current_ut=min(step, 3),
                )
            h = core.norm(h)
            if step >= 4:
                # Extra passes apply Eq. (1) in FP32 and cast back.
                h = relax_update(previous, h, step - 3, alpha=self.alpha)
        self._route(self.position)
        return self.model.lm_head(h[:, -1]).float()

    @torch.inference_mode()
    def capture(self) -> None:
        """Capture the fixed-shape step once for repeated GPU evaluations."""
        if self.device.type != "cuda":
            raise ValueError("CUDA graphs require a CUDA model")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._output = self._step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._graph = graph

    def _use(self, policy: Policy) -> None:
        self.sources.copy_(torch.tensor(policy.sources, device=self.device) - 1)

    @torch.inference_mode()
    def score(
        self, prompts: Sequence[Sequence[int]], *, writer: Policy, reader: Policy
    ) -> Tensor:
        """Score the next token. The reader takes over on the final prompt token."""
        if len(prompts) != self.batch or any(len(p) == 0 for p in prompts):
            raise ValueError("Supply one nonempty prompt per batch row")
        if len(writer.sources) != 4 or len(reader.sources) != 4:
            raise ValueError("Ouro requires four pass sources")
        if self.extra_passes and (writer != NATIVE or reader != NATIVE):
            raise ValueError("Read-only depth extension uses the native writer and reader")
        if not set(reader.retained).issubset(writer.retained):
            raise ValueError("The writer did not retain a requested source")
        width = max(map(len, prompts))
        if width > len(self.columns):
            raise ValueError("Prompt exceeds cache capacity")
        pads = [width - len(p) for p in prompts]
        padded = [[0] * pad + list(p) for pad, p in zip(pads, prompts, strict=True)]
        inputs = torch.tensor(padded, device=self.device)
        self.starts.copy_(torch.tensor(pads, device=self.device))
        self.kv.zero_()
        self._use(writer)
        for i in range(width):
            if i == width - 1 and writer != reader:
                # Prefix rows are in writer order. Locate each requested bank.
                indices = [writer.sources.index(source) for source in reader.sources]
                self.sources.copy_(torch.tensor(indices, device=self.device))
                for start in range(0, i, 8):
                    self._route(self.columns[start : min(start + 8, i)])
                self._use(reader)
            self.position.fill_(i)
            self.tokens[:, 0].copy_(inputs[:, i])
            if self._graph is None:
                logits = self._step()
            else:
                self._graph.replay()
                logits = self._output
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite Ouro logits")
        return logits.clone()
