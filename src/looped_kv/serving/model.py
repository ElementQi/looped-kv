"""Four model passes with two physical KV banks in vLLM V1."""

from types import MethodType
from typing import NamedTuple

import torch
from vllm._custom_ops import reshape_and_cache_flash
from vllm.attention.layer import get_attention_context
from vllm.model_executor.models.ouro import OuroAttention, OuroForCausalLM

from looped_kv import Policy
from looped_kv.serving.attention import attend


class _Read(NamedTuple):
    write: bool
    bank: int
    starts: torch.Tensor
    lengths: torch.Tensor
    table: torch.Tensor
    slots: torch.Tensor
    max_query: int


def _attention(self, positions, hidden_states, current_ut):
    # The native kernel handles pass one and vLLM's memory profiling run.
    if isinstance(current_ut, int):
        return OuroAttention.forward(self, positions, hidden_states, current_ut)
    step = current_ut
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
    q, k = self.rotary_emb(positions, q, k)
    q = q.view(-1, self.num_heads, self.head_dim)
    k = k.view(-1, self.num_kv_heads, self.head_dim)
    v = v.view_as(k)
    _, _, first = get_attention_context(self.attn[0].layer_name)
    _, layer, other = get_attention_context(self.attn[1].layer_name)
    if step.write:
        reshape_and_cache_flash(
            k, v, other[0], other[1], step.slots, "auto", layer._k_scale, layer._v_scale
        )
    out = attend(
        q,
        k,
        v,
        (first, other)[step.bank],
        step.starts,
        step.lengths,
        step.table,
        step.max_query,
        self.scaling,
    )
    return self.o_proj(out.flatten(1))[0]


class GroupedOuro(OuroForCausalLM):
    """Offline greedy generation with one fixed policy per drained batch."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.policy = Policy.parse("1222")
        if self.model.total_ut_steps != 2:
            raise ValueError("Configure two physical banks with total_ut_steps=2")
        for layer in self.model.layers:
            layer.self_attn.forward = MethodType(_attention, layer.self_attn)

    def _pass(self, x, positions, step):
        residual = None
        for layer in self.model.layers:
            x, residual = layer(positions, x, step, residual)
        x, _ = self.model.norm(x, residual)
        return x

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None or inputs_embeds is not None:
            raise ValueError("Only single-stage token inputs are supported")
        x = self.model.embed_input_ids(input_ids)
        meta, _, _ = get_attention_context(self.model.layers[0].self_attn.attn[0].layer_name)
        if meta is None:
            return self._pass(self._pass(x, positions, 0), positions, 1)
        if not meta.causal or meta.use_cascade or len(x) != meta.num_actual_tokens:
            raise ValueError("Use eager causal attention with cascade disabled")

        last_write, _ = self.policy.writer_key
        x = self._pass(x, positions, 0)
        starts, width = meta.query_start_loc, meta.max_query_len
        keep = None
        for r, source in enumerate(self.policy.sources[1:], start=2):
            if r == last_write + 1 and width > 1:
                # All persistent KV is ready. Greedy sampling only needs the last row.
                keep = (starts[1:] - 1).long()
                full = x
                positions = positions.index_select(0, keep)
                x = x.index_select(0, keep)
                starts = torch.arange(len(starts), device=x.device, dtype=starts.dtype)
                width = 1
            step = _Read(
                r == last_write,
                int(source != 1),
                starts,
                meta.seq_lens,
                meta.block_table,
                meta.slot_mapping,
                width,
            )
            x = self._pass(x, positions, step)
        if keep is not None:
            return full.index_copy_(0, keep, x)
        return x


class PolicyWorker:
    """Worker extension for offline, single-policy waves only."""

    def set_policy(self, code: str):
        policy = Policy.parse(code)
        if len(policy.sources) != 4:
            raise ValueError("Expected four passes")
        key = policy.writer_key
        self.model_runner.get_model().policy = policy
        return key
