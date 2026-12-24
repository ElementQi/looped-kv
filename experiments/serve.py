"""Compare private and writer-grouped prefix keys on matched vLLM requests."""

import argparse
import json
import os
import time
from pathlib import Path
from statistics import median

from looped_kv import Policy


def prompts(path, cohort):
    if path is None:
        # Deterministic plumbing check. Use the question panel for timings.
        return [[(i + k) % 4000 + 100 for i in range(8192)] for k in (1, 3)], list(
            range(80, 87)
        )
    rows = json.loads(path.read_text())
    if len(rows) != 1280:
        raise ValueError("Use the full question panel")
    result = []
    for offset in (1, 3):
        ranks = list(range(64 * cohort + offset, 64 * cohort + 64, 8))
        order = ranks + [j for j in range(1, len(rows), 2) if j not in ranks]
        tokens = [token for j in order for token in rows[j]]
        result.append(tokens[:8192])
    return result, rows[16][-8:-1]


def engine(checkpoint, pages):
    from vllm import LLM, __version__
    from vllm.model_executor.models import ModelRegistry

    if __version__.split("+")[0] not in ("0.11.1", "0.12.0"):
        raise RuntimeError("Use vLLM 0.11.1 or 0.12.0")
    config = json.loads((checkpoint / "config.json").read_text())
    if config["model_type"] != "ouro" or config["total_ut_steps"] != 4:
        raise ValueError("Expected a four-pass Ouro checkpoint")
    # BF16 bytes * K/V * two banks * tokens per block.
    page_bytes = (
        2
        * 2
        * 2
        * 16
        * config["num_hidden_layers"]
        * config["num_key_value_heads"]
        * config["head_dim"]
    )
    ModelRegistry.register_model("GroupedOuro", "looped_kv.serving.model:GroupedOuro")
    return LLM(
        model=str(checkpoint),
        trust_remote_code=True,
        worker_extension_cls="looped_kv.serving.model.PolicyWorker",
        hf_overrides=dict(architectures=["GroupedOuro"], total_ut_steps=2),
        dtype="bfloat16",
        enforce_eager=True,
        seed=21,
        block_size=16,
        disable_log_stats=False,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        disable_cascade_attn=True,
        max_num_seqs=2,
        max_num_batched_tokens=16384,
        max_model_len=8464,
        long_prefill_token_threshold=8192,
        kv_cache_memory_bytes=pages * page_bytes,
    )


def trace(llm, texts, suffix, order, shared, pages, tokens):
    from vllm import SamplingParams

    if llm.reset_prefix_cache() is False:
        raise RuntimeError("Could not clear the previous trace")
    params = SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True, detokenize=False)
    replies, hits, elapsed = [], [], 0.0
    for i, code in enumerate(order):
        key = Policy.parse(code).writer_key
        salt = f"writer-{key[0]}-{key[1]}" if shared else f"reader-{code}"
        batch = [dict(prompt_token_ids=x + [300 + i] + suffix, cache_salt=salt) for x in texts]
        start = time.perf_counter()
        (routed,) = llm.collective_rpc("set_policy", args=(code,))
        if tuple(routed) != key:
            raise RuntimeError("Worker policy mismatch")
        outputs = llm.generate(batch, params, use_tqdm=False)
        elapsed += time.perf_counter() - start
        expected = 8192 if (shared and i > 0) or (pages == 2560 and i >= 2) else 0
        for request, out in zip(batch, outputs, strict=True):
            if (
                out.num_cached_tokens != expected
                or list(out.prompt_token_ids) != request["prompt_token_ids"]
            ):
                raise RuntimeError(
                    f"Unexpected prefix hit for {code}: {out.num_cached_tokens}, expected {expected}"
                )
            hits.append(out.num_cached_tokens)
            ids = list(out.outputs[0].token_ids)
            if len(ids) != tokens:
                raise RuntimeError("Incomplete reply")
            replies.append(ids)
    return replies, hits, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompts", type=Path, help="Token IDs from evaluate.py")
    parser.add_argument("--cohort", type=int, choices=(0, 1), default=0)
    parser.add_argument("--pages", type=int, choices=(1536, 2560), default=1536)
    parser.add_argument("--tokens", type=int, choices=(8, 64, 256), default=8)
    args = parser.parse_args()
    for name, value in {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
        "VLLM_NO_USAGE_STATS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }.items():
        os.environ[name] = value
    texts, suffix = prompts(args.prompts, args.cohort)
    llm = engine(args.checkpoint, args.pages)
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    try:
        compare(llm, texts, suffix, args)
    finally:
        del llm
        cleanup_dist_env_and_memory()


def compare(llm, texts, suffix, args):
    pair = ["1131", "1133"]
    trace(llm, texts, suffix, pair, True, args.pages, 8)
    ratios = []
    for rep in range(3 if args.prompts else 1):
        order = (pair if rep == 0 else pair[::-1]) * 2
        layouts = (True, False) if (rep + args.cohort) % 2 else (False, True)
        runs = {
            shared: trace(llm, texts, suffix, order, shared, args.pages, args.tokens)
            for shared in layouts
        }
        if runs[False][0] != runs[True][0]:
            raise RuntimeError("Reply mismatch under matched scheduling")
        print(
            "Matched replies",
            len(runs[True][0]),
            "cached tokens",
            runs[False][1],
            runs[True][1],
        )
        if args.prompts:
            print("Elapsed seconds (private, shared)", runs[False][2], runs[True][2])
            ratios.append(runs[False][2] / runs[True][2])
    if ratios:
        print("Median paired speedup", median(ratios))


if __name__ == "__main__":
    main()
