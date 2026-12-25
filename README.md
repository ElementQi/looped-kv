# Looped KV

Code for **Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models**  
Mengqi Li, Xiao Li (The Chinese University of Hong Kong, Shenzhen)

**Paper:** [arXiv:2612.41143](https://arxiv.org/abs/2612.41143) | [PDF](https://arxiv.org/pdf/2612.41143)

<p align="center">
  <img src="assets/figure1.png" alt="Reads before the last saved write reshape the cache and can reverse which policy wins" width="100%">
</p>

## Overview

A looped Transformer runs the same layers across several passes per token, generating a new key–value (KV) entry on each pass. Because each pass reads earlier tokens' KV and forwards its updated hidden state to the next pass, **even a pass whose own KV is discarded can reshape what later passes write**.

This repository provides the dependency analysis, frozen-model replay harnesses, and vLLM prefix-sharing adapters behind our paper:

- **Reader–writer coupling (Section 3):** Separating the prefix writer from the reader on frozen Ouro and ARLoop models shows that a strong reader can be a poor writer. On Ouro-1.4B across 1,280 MMLU-Pro questions, policy `1133` leads `1222` by `+4.38` percentage points on Ouro's native cache (`1234`) yet falls `-8.04` points behind when each policy builds its own prefix. On ARLoop, pairing one policy's writes with another's reads beats using either alone (`475/512` documents flip preference), and modified writes can propagate even through passes a reader never accesses.
- **Exact dependency laws (Section 4.1):** Exact formulas for the prefill critical path $D[R + (L - 1)a]$ (Proposition 5), indirect reachability (Proposition 6), sharp layer-copying bounds (Proposition 7), minimum-work parallel forks (Proposition 8), and exact prefix-equivalence classes ($2R - 3$ distinct histories covering $2^R - R - 1$ parallel two-slot policies).
- **Fixed-depth & cross-depth prefix sharing in vLLM (Sections 4.2 & 5):** Keying cached blocks by writer equivalence classes prevents silent corruption from incompatible hits and halves 8K serving time for eight-token replies under tight memory (`1.04×` at 256 tokens). Extending the same rule across depths via **read-only terminal reuse (RTR-RO)** allows branches running different pass counts (e.g., 4 vs. 12) to share one $T$-pass prefix with exact-arithmetic invariance and clean eviction recovery (`2.97×` faster 8K prefill; `72 → 24 GiB` cache at 12 passes).

## Quickstart (CPU, ~5 seconds)

Install the lightweight analysis extras and reproduce the paper's headline numbers and theoretical laws on CPU:

```bash
python -m pip install -e '.[analysis]'
python experiments/figure1.py        # Recompute Figure 1b (Ouro MMLU-Pro reversal + 95% CIs)
python experiments/reader_writer.py  # Recompute Figure 2 & Table 2 (ARLoop & Ouro writer-by-reader loss)
python experiments/verify_theory.py  # Verify Propositions 5-8, Table 4, and Section 5 KV accounting
```

For full GPU reproduction on Ouro, ARLoop, and vLLM, see [experiments/README.md](experiments/README.md).

## Python API

```python
from looped_kv import (
    DepthPolicy,
    Policy,
    first_reachable_reader,
    fork_schedule,
    two_slot_policies,
)

# 1. Fixed-depth prefix sharing & critical paths (Section 4)
a, b, c = map(Policy.parse, ("1133", "1131", "1113"))
assert a.retained == b.retained == c.retained == (1, 3)
assert a.writer_key == b.writer_key != c.writer_key  # (3, 3) vs (3, 1)
assert Policy.parse("1333").span(tokens=64, layers=1) == 67  # 67D vs 4D for 1133
assert len(list(two_slot_policies(4))) == 11
assert len({p.writer_key for p in two_slot_policies(4)}) == 5

# 2. Exact indirect reachability (Section 3.2, Proposition 6)
# Reader queries only W1, W2, W2; writer differs only on pass-3 keys (K1 vs K2).
assert (
    first_reachable_reader(((1, 2, 1), (1, 3, 3)), ((1, 2, 2), (1, 3, 3)), (1, 2, 2), 24) == 4
)
assert (
    first_reachable_reader(((1, 2, 1), (1, 2, 3)), ((1, 2, 2), (1, 2, 3)), (1, 2, 2), 24)
    is None
)

# 3. Cross-depth prefix sharing & storage accounting (Section 5)
ro4 = DepthPolicy(trained=4, depth=4, layout="rtr-ro")
ro12 = DepthPolicy(trained=4, depth=12, layout="rtr-ro")
priv12 = DepthPolicy(trained=4, depth=12, layout="private")
assert ro4.shares_prefix_with(ro12)
assert priv12.kv_bytes(16_384, 48, 16, 128) // (1024**3) == 72
assert ro12.kv_bytes(16_384, 48, 16, 128) // (1024**3) == 24
```

## Repository layout

| Path | Contents |
|---|---|
| `src/looped_kv/policy.py` | Fixed-depth read schedules, critical path `span`, `writer_key`, `common_projections`, `reusable_writes`, `first_reachable_reader`, `fork_schedule`, and `prefix_block_key` |
| `src/looped_kv/depth.py` | Cross-depth `DepthPolicy` (`private`, `rtr-ro`, `rtr-ow`), exact KV byte accounting, and Eq. (1) FP32 `relax_update` |
| `src/looped_kv/ouro.py` | Frozen Ouro PyTorch SDPA replay for writer/reader swaps and cross-depth `rtr-ro` / `rtr-ow` |
| `src/looped_kv/arloop.py` | Frozen ARLoop independent key/value schedule replay |
| `src/looped_kv/serving/attention.py` | Fused Triton kernel for strict-past paged bank reads + fresh self KV |
| `src/looped_kv/serving/model.py` | Two-bank fixed-depth `GroupedOuro` + `PolicyWorker` adapter for vLLM V1 |
| `src/looped_kv/serving/rtr.py` | Cross-depth `CrossDepthOuro` (`private`, `rtr-ow`, `rtr-ro` FlashAttention) + `DepthWorker` adapter for vLLM V1 |
| `experiments/` | CPU verification (`figure1.py`, `reader_writer.py`, `verify_theory.py`) and GPU runners (`evaluate.py`, `check_prefix.py`, `arloop.py`, `serve.py`) |
| `tests/` | Unit tests for policy laws, depth policies, archived results, and Triton paged attention |

## Citation

If you find this work useful, please cite:

```bibtex
@article{li2026loopedkv,
  title={Good Readers Can Be Poor Writers: {KV} Cache Reuse in Looped Language Models},
  author={Li, Mengqi and Li, Xiao},
  journal={arXiv preprint arXiv:2612.41143},
  year={2026}
}
```

## License

Released under the [MIT License](LICENSE).
