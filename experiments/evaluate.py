"""Run the Figure 1b writer and reader interventions on a frozen Ouro checkpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from figure1 import PANEL, SIZES
from tokenizers import Tokenizer

from looped_kv import Policy
from looped_kv.ouro import NATIVE, Replay, load_ouro

LETTERS = "ABCDEFGHIJ"
DATA_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
BATCH = 16
ROTATIONS = 10


def rotations(uid: int) -> list[list[int]]:
    """Reconstruct the frozen ten-cycle from the public question ID."""

    def rank(i):
        # Frozen domain-separation seed matching the pinned figure1.csv rotations.
        return hashlib.sha256(f"dec21-balance-v1/{uid}/{i}".encode()).digest()

    cycle = sorted(range(ROTATIONS), key=rank)
    successor = dict(zip(cycle, cycle[1:] + cycle[:1], strict=True))
    orders = [list(range(ROTATIONS))]
    for _ in range(1, ROTATIONS):
        orders.append([successor[i] for i in orders[-1]])
    return orders


def panel(checkpoint, parquet):
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Use the pinned MMLU-Pro test shard")
    with PANEL.open() as f:
        ids = [int(row["question_id"]) for row in csv.DictReader(f)]
    if len(ids) != 1280 or len(set(ids)) != 1280:
        raise ValueError("Incomplete question panel")
    cols = ["question_id", "question", "options", "answer_index"]
    rows = pq.read_table(parquet, columns=cols).to_pylist()
    lookup = {row["question_id"]: row for row in rows}
    tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    labels = [tok.encode(" " + letter).ids for letter in LETTERS]
    if any(len(label) != 1 for label in labels):
        raise ValueError("Each space-prefixed answer must be a single token")
    prompts, targets = [], []
    for uid in ids:
        row = lookup[uid]
        group, gold = [], []
        for order in rotations(uid):
            options = [
                f"{letter}. {row['options'][i].strip()}"
                for letter, i in zip(LETTERS, order, strict=True)
            ]
            text = "\n".join([row["question"].strip(), *options, "Answer:"])
            tokens = tok.encode(text).ids
            if tokens[-1] != 42 or len(tokens) >= 512:
                raise ValueError(f"Unexpected tokenization of question {uid}")
            group.append(tokens)
            gold.append(order.index(row["answer_index"]))
        prompts.append(group)
        targets.append(gold)
    return ids, prompts, targets, [label[0] for label in labels]


def score_batch(runner, prompts, labels):
    first, second = map(Policy.parse, ("1133", "1222"))
    native = runner.score(prompts, writer=NATIVE, reader=first)
    own = runner.score(prompts, writer=first, reader=first)
    control = runner.score(prompts, writer=NATIVE, reader=second)
    if not torch.equal(control, runner.score(prompts, writer=second, reader=second)):
        raise RuntimeError("The 1222 invariant failed")
    return torch.stack([x[:, labels].argmax(dim=1) for x in (native, own, control)], dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batches", type=int, default=80, help="Use 1 for a smoke test")
    parser.add_argument("--prompts", type=Path, help="Save token IDs for the vLLM workload")
    args = parser.parse_args()
    if not 1 <= args.batches <= 80:
        parser.error("Select between 1 and 80 batches")
    ids, prompts, targets, labels = panel(args.checkpoint, args.parquet)
    if args.prompts:
        with args.prompts.open("x") as f:
            json.dump([group[0] + [216] for group in prompts], f)
    model = load_ouro(args.checkpoint)
    size = {24: SIZES[0], 48: SIZES[1]}[model.config.num_hidden_layers]
    runner = Replay(model, BATCH, 512)
    runner.capture()
    with args.output.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["question_id", *[f"{size}_{c}" for c in ("native_1133", "own_1133", "both_1222")]]
        )
        for start in range(0, args.batches * BATCH, BATCH):
            stop = start + BATCH
            counts = torch.zeros((BATCH, 3), dtype=torch.long)
            for j in range(ROTATIONS):
                batch = [group[j] for group in prompts[start:stop]]
                predicted = score_batch(runner, batch, labels).cpu()
                counts += predicted == torch.tensor(targets[start:stop])[:, j, None]
            for uid, row in zip(ids[start:stop], counts.tolist(), strict=True):
                writer.writerow([uid, *row])
            output.flush()
            print(f"{size}  {stop}/{args.batches * BATCH} questions", flush=True)


if __name__ == "__main__":
    main()
