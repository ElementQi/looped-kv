"""Fused strict-past and fresh-self attention on vLLM NHD pages.

The loader always reads source K and V from the same bank. A separate
write kernel completes the entire packed tile before this kernel starts.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _read(
    Q,
    K,
    V,
    Bank,
    Y,
    Starts,
    Lengths,
    Table,
    sq: tl.constexpr,
    sk: tl.constexpr,
    sv: tl.constexpr,
    st: tl.constexpr,
    plane: tl.constexpr,
    scale: tl.constexpr,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # Grid axes are query tile, head and request. A capture may include empty requests.
    tile = tl.program_id(0)
    head = tl.program_id(1)
    req = tl.program_id(2)
    begin = tl.load(Starts + req)
    end = tl.load(Starts + req + 1)
    length = tl.load(Lengths + req)
    if (begin >= end) | (length <= 0):
        return
    base = length - (end - begin)
    first = tile * M
    limit = end - begin
    if first >= limit:
        return
    row = first + tl.arange(0, M)
    valid = row < limit
    ix = (begin + row)[:, None]
    kvh = head // (H // KV)
    d = tl.arange(0, D)
    q = tl.load(Q + ix * sq + head * D + d[None, :], valid[:, None], 0.0)
    k = tl.load(K + ix * sk + kvh * D + d[None, :], valid[:, None], 0.0)
    v = tl.load(V + ix * sv + kvh * D + d[None, :], valid[:, None], 0.0)
    # Start the online softmax with this query's own fresh entry. This also
    # handles the first position with an empty prefix without inf - inf.
    mx = tl.sum(q.to(tl.float32) * k.to(tl.float32), 1) * scale
    acc = v.to(tl.float32)
    denom = tl.full((M,), 1.0, tl.float32)
    stop = base + tl.minimum(first + M, limit) - 1
    for start in range(0, stop, N):
        col = start + tl.arange(0, N)
        live = col < stop
        page = tl.load(Table + req * st + col // PAGE, live, 0).to(tl.int64)
        off = ((page * PAGE + col % PAGE) * KV + kvh)[:, None] * D + d[None, :]
        src = Bank + off
        past_k = tl.load(src, live[:, None], 0.0)
        past_v = tl.load(src + plane, live[:, None], 0.0)
        if M == 1:
            dot = tl.sum(q.to(tl.float32) * past_k.to(tl.float32), 1)[None, :]
        else:
            dot = tl.dot(q, tl.trans(past_k), input_precision="ieee")
        scores = tl.where(col[None, :] < (base + row)[:, None], dot * scale, -float("inf"))
        new_mx = tl.maximum(mx, tl.max(scores, 1))
        w = tl.exp(scores - new_mx[:, None])
        alpha = tl.exp(mx - new_mx)
        if M == 1:
            z = tl.sum(tl.trans(w) * past_v.to(tl.float32), 0)[None, :]
        else:
            z = tl.dot(w.to(past_v.dtype), past_v, input_precision="ieee")
        acc = acc * alpha[:, None] + z
        denom = denom * alpha + tl.sum(w, 1)
        mx = new_mx
    tl.store(Y + ix * (H * D) + head * D + d[None, :], acc / denom[:, None], valid[:, None])


def attend(q, k, v, bank, starts, lengths, table, max_query, scale):
    """Read the selected bank for strict predecessors and the live K/V for self."""
    n, heads, d = q.shape
    kv = k.shape[1]
    if bank.shape[0] != 2 or bank.shape[2:] != (16, kv, d) or not bank.is_contiguous():
        raise ValueError("Expected contiguous NHD pages of 16 tokens")
    if d != 128 or heads % kv or k.shape != v.shape or k.shape != (n, kv, d):
        raise ValueError("Unexpected Ouro head layout")
    if any(x.stride()[-2:] != (d, 1) or x.dtype != bank.dtype for x in (q, k, v)):
        raise ValueError("KV precision and head strides must match the cache")
    if table.stride(1) != 1 or len(starts) != len(lengths) + 1:
        raise ValueError("Invalid block table or query offsets")
    y = torch.empty_like(q, memory_format=torch.contiguous_format)
    m = 1 if max_query == 1 else 32
    _read[(triton.cdiv(max_query, m), heads, len(lengths))](
        q,
        k,
        v,
        bank,
        y,
        starts,
        lengths,
        table,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        table.stride(0),
        bank.stride(0),
        scale,
        heads,
        kv,
        d,
        16,
        m,
        32,
        num_warps=4,
    )
    return y
