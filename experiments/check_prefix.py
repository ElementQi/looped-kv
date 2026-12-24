"""Check the Figure 1a cache boundary and read-only depth extension."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from looped_kv import Policy
from looped_kv.ouro import NATIVE, Replay, load_ouro


def check(checkpoint: Path):
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    tokens = tokenizer.encode("The boat crossed the lake and came to rest near the").ids
    model = load_ouro(checkpoint)
    runner = Replay(model, 1, len(tokens))
    a, b, c = map(Policy.parse, ("1133", "1131", "1113"))

    def run(writer, reader):
        logits = runner.score([tokens], writer=writer, reader=reader)
        # Extract W3 from a reader row that consumes it. Exclude the query.
        w3 = runner.kv[reader.sources.index(3), :, :, :, :, :-1].clone()
        return logits, w3

    logits, prefix = run(a, a)
    _, compatible = run(b, b)
    _, other = run(c, c)
    swapped, _ = run(b, a)
    if not torch.equal(prefix, compatible) or not torch.equal(logits, swapped):
        raise RuntimeError("Compatible prefix changed the fixed reader")
    if not torch.equal(prefix[0], other[0]) or torch.equal(prefix[1], other[1]):
        raise RuntimeError("Unexpected third-pass KV boundary on the test prompt")
    print("1133 and 1131 share W3. The first changed layer for 1113 is layer 2.")

    runner.score([tokens], writer=NATIVE, reader=NATIVE)
    deep = Replay(model, 1, len(tokens), extra_passes=4)
    deep.score([tokens], writer=NATIVE, reader=NATIVE)
    if not torch.equal(runner.kv, deep.kv):
        raise RuntimeError("Read-only passes changed persistent KV")
    print("Four and eight passes retain identical native KV.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint)
