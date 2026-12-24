"""Cross ARLoop writers and readers on the fixed Pile validation panel."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from reader_writer import COLUMNS, PANEL
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from looped_kv.arloop import crossed_losses


def load_panel(path, tokenizer):
    with PANEL.open() as f:
        keys = [r["document"] for r in csv.DictReader(f) if r["model"] == "ARLoop-1.2B"]
    wanted = set(keys)
    tokens = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest in wanted:
                tokens[digest] = tokenizer.encode(text[:20000], add_special_tokens=False).ids[
                    :512
                ]
    if len(tokens) != 512 or any(len(x) != 512 for x in tokens.values()):
        raise ValueError("Expected all 512 documents with at least 512 tokens each")
    return keys, [tokens[k] for k in keys]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pile", type=Path, help="Validation JSONL with a text field")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=512)
    args = parser.parse_args()
    if not 1 <= args.batch <= 64 or not 1 <= args.limit <= 512:
        parser.error("Expected 1–64 rows per batch and 1–512 documents")
    if not torch.__version__.startswith("2.9."):
        raise RuntimeError("Use PyTorch 2.9 for the checkpoint's RMSNorm behavior")
    keys, panel = load_panel(
        args.pile, Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(args.checkpoint),
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        .eval()
        .cuda()
    )
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "document", *COLUMNS])
        for i in range(0, args.limit, args.batch):
            end = min(i + args.batch, args.limit)
            tokens = torch.tensor(panel[i:end], device="cuda")
            values = crossed_losses(model, tokens).flatten(1).tolist()
            for key, row in zip(keys[i:end], values, strict=True):
                writer.writerow(["ARLoop-1.2B", key, *row])
            f.flush()
            print(f"{end}/{args.limit} documents", flush=True)


if __name__ == "__main__":
    main()
