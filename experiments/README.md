# Reproduction

Run from the repository root with Python 3.10 or 3.11. Use separate environments
for the GPU backends. The GPU scripts load modeling code from trusted local snapshots.

## CPU analysis & theory verification

```bash
python -m pip install -e '.[analysis]'
python experiments/figure1.py
python experiments/reader_writer.py
python experiments/verify_theory.py
```

- `figure1.py` recomputes Figure 1b from paired correct counts across ten option orderings
  per MMLU-Pro question (`n = 1,280`). The two `1222` conditions share a column because
  their logits match exactly. We resample questions 50,000 times and keep the paper's
  simultaneous 95% confidence interval correction across 24 contrasts.
- `reader_writer.py` recomputes Figure 2 and Table 2 from mean cross-entropy over the
  final 16 targets per document. Each column names the writer first and the reader second,
  and each document ID is the SHA-256 digest of the UTF-8 text. No prompts, answers, or
  model weights are bundled.
- `verify_theory.py` verifies Propositions 5–8, Table 4's exact reusable writes,
  Section 4.2's multi-block policy-switch keys, and Section 5.3's KV memory accounting.

## Ouro (PyTorch SDPA)

Use the [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)
and [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd)
snapshots and the [MMLU-Pro test shard](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be/data).
Set `OURO14`, `OURO26`, and `MMLU` to the two snapshot directories and the Parquet file.

```bash
python -m pip install -e '.[ouro]'
python experiments/check_prefix.py "$OURO14"
python experiments/evaluate.py "$OURO14" "$MMLU" --output small.csv --prompts prompts.json
python experiments/evaluate.py "$OURO26" "$MMLU" --output large.csv
python experiments/figure1.py small.csv large.csv
```

Add `--batches 1` to check 16 questions before a full run. The reader takes over
on the final colon and scores space-prefixed answer tokens. The PyTorch reference
uses four scratch banks and also supports cross-depth `rtr-ro` / `rtr-ow` replay via
`Replay(..., extra_passes=4, layout="rtr-ro", alpha=0.5)`. The archived panel used BF16
on A800 GPUs; other GPUs can shift BF16 logits and close option rankings.

## ARLoop

Set `ARLOOP` to the [ARLoop-1.2B snapshot](https://huggingface.co/osunlp/ARLoop-1.2B/tree/a29f310ac46646edf5c462425dc546b2ce7ea985).
Use the [Pile validation split](https://huggingface.co/datasets/mit-han-lab/pile-val-backup/tree/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4)
in JSONL format with a `text` field. The loader matches the 512 document hashes.

```bash
python -m pip install -e '.[arloop]'
python experiments/arloop.py "$ARLOOP" validation.jsonl --output losses.csv
python experiments/reader_writer.py losses.csv
```

Use `--limit 2` for a short check. The original run used batches of 64 and
PyTorch 2.9, which matters for the checkpoint's RMSNorm behavior.

## vLLM prefix sharing

Use one CUDA GPU. The offline fixed-depth driver switches policies only between completed
batches. The first command uses synthetic prefixes; the second uses the token IDs saved by
the Ouro evaluation run.

```bash
python -m pip install -e '.[serving]'
python experiments/serve.py "$OURO14"
python experiments/serve.py "$OURO14" --prompts prompts.json --tokens 8
```

The driver alternates `1131` and `1133`, verifies prefix hits, and compares output token IDs.
Use `--tokens 256` for longer replies, `--pages 2560` for the larger pool, and
`--cohort 1` for the second prompt pair. The install extra targets vLLM 0.12.0 for RTX 3090
verification; the paper's A800 timing runs used vLLM 0.11.1.

For cross-depth prefix sharing (`RTR-RO`, `RTR-OW`, and `Private`), register
`looped_kv.serving.rtr:CrossDepthOuro` in vLLM's `ModelRegistry` with
`trajectory_cache_policy` (`rtr-ro`, `rtr-ow`, or `private`), `trajectory_depth`,
and `trajectory_alpha` in `hf_overrides`, and optionally pass
`worker_extension_cls="looped_kv.serving.rtr.DepthWorker"` to vary branch depth under
`rtr-ro` on a shared 4-pass prefix.

## Tests

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The Triton paged-attention kernel tests run automatically when CUDA, PyTorch, and Triton
are available.
