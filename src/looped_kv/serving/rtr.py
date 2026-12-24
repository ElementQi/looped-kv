"""Cross-depth Ouro serving for vLLM V1 (Private, RTR-OW, and RTR-RO; Section 5).

Register by import path before launching vLLM so engine workers resolve it.
Set ``total_ut_steps=4`` (for RTR) or ``total_ut_steps=depth`` (for Private),
along with ``trajectory_depth``, ``trajectory_cache_policy`` (``rtr-ro``,
``rtr-ow``, or ``private``), and ``trajectory_alpha`` (default 0.5) in
``hf_overrides``.
"""

from types import MethodType

import torch
from vllm.attention.layer import get_attention_context
from vllm.model_executor.models.ouro import OuroAttention, OuroForCausalLM

from looped_kv.depth import DepthPolicy, relax_update

TRAIN_DEPTH = 4


def _read_only_terminal_attention(self, positions, hidden_states, current_ut):
    """Read slot T via FlashAttention without writing KV when ``current_ut == -1``."""
    if current_ut != -1:
        return OuroAttention.forward(self, positions, hidden_states, current_ut)
    qkv, _ = self.qkv_proj(hidden_states)
    query, key, _ = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
    query, _ = self.rotary_emb(positions, query, key)
    query = query.view(-1, self.num_heads, self.head_dim)
    name = self.attn[TRAIN_DEPTH - 1].layer_name
    metadata, terminal, kv_cache = get_attention_context(name)
    output = torch.empty_like(query)
    # Passing K=V=None reads the paged terminal slot while leaving cached KV intact.
    terminal.impl.forward(terminal, query, None, None, kv_cache, metadata, output=output)
    result, _ = self.o_proj(output.view(-1, self.q_size))
    return result


class CrossDepthOuro(OuroForCausalLM):
    """vLLM V1 Ouro adapter supporting Private, RTR-OW, and RTR-RO across depths."""

    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_config
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError(
                "Looped execution requires pipeline_parallel_size=1; use tensor parallelism."
            )
        depth = getattr(config, "trajectory_depth", TRAIN_DEPTH)
        layout = getattr(config, "trajectory_cache_policy", "rtr-ro")
        alpha = float(getattr(config, "trajectory_alpha", 0.5))
        self.depth_policy = DepthPolicy(
            trained=TRAIN_DEPTH, depth=depth, layout=layout, alpha=alpha
        )
        if config.total_ut_steps != self.depth_policy.slots:
            raise ValueError(
                f"Expected total_ut_steps={self.depth_policy.slots} for {self.depth_policy}"
            )
        if (
            self.depth_policy.layout == "rtr-ow"
            and self.depth_policy.depth > TRAIN_DEPTH
            and vllm_config.cache_config.enable_prefix_caching
        ):
            raise ValueError(
                "RTR-OW overwrites slot T on extra passes and depends on chunk boundaries; "
                "disable prefix caching or use rtr-ro for cross-depth prefix sharing."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.depth_policy.layout == "rtr-ro":
            from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

            for layer in self.model.layers:
                attn = layer.self_attn
                if not isinstance(attn.attn[TRAIN_DEPTH - 1].impl, FlashAttentionImpl):
                    raise ValueError("RTR-RO requires the vLLM V1 FlashAttention backend")
                attn.forward = MethodType(_read_only_terminal_attention, attn)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None:
            raise ValueError("Pipeline intermediate tensors are not supported")
        model = self.model
        state = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        policy = self.depth_policy
        for pass_index in range(1, policy.depth + 1):
            extra_step = pass_index - TRAIN_DEPTH
            previous = state.clone() if extra_step >= 1 and policy.alpha < 1.0 else None
            residual = None
            slot = (
                -1
                if (policy.layout == "rtr-ro" and extra_step >= 1)
                else policy.slot(pass_index) - 1
            )
            for layer in model.layers[model.start_layer : model.end_layer]:
                state, residual = layer(positions, state, slot, residual)
            state, _ = model.norm(state, residual)
            if previous is not None:
                state = relax_update(previous, state, extra_step, alpha=policy.alpha)
        return state


class DepthWorker:
    """Worker extension for switching branch depth under RTR-RO on a shared prefix."""

    def set_depth(self, depth: int, alpha: float | None = None) -> int:
        model = self.model_runner.get_model()
        cur = model.depth_policy
        if cur.layout != "rtr-ro":
            raise ValueError(
                "Dynamic depth switching on a shared prefix requires layout='rtr-ro'"
            )
        model.depth_policy = DepthPolicy(
            trained=cur.trained,
            depth=depth,
            layout="rtr-ro",
            alpha=cur.alpha if alpha is None else alpha,
        )
        return depth
