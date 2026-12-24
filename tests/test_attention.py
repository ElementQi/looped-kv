"""Compare the paged implementation with an independent dense calculation."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("width,history", [(1, 0), (1, 41), (33, 0), (7, 29)])
def test_strict_past_and_fresh_self(width, history):
    from looped_kv.serving.attention import attend

    rng = torch.Generator(device="cuda").manual_seed(11)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng, dtype=torch.bfloat16)

    def indices(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    q, k, v = rand(width, 4, 128), rand(width, 2, 128), rand(width, 2, 128)
    bank = rand(2, 3, 16, 2, 128)
    table = indices([[2, 0, 1]])
    scale = 128**-0.5
    out = attend(
        q, k, v, bank, indices([0, width]), indices([history + width]), table, width, scale
    )
    past = bank[:, table[0].long()].flatten(1, 2)
    expected = []
    for i in range(width):
        # The bank's diagonal is deliberately unrelated to live K/V.
        diagonal = torch.stack([k[i], v[i]])[:, None]
        keys, values = (
            torch.cat([past[:, : history + i], diagonal], dim=1)
            .float()
            .repeat_interleave(2, dim=2)
        )
        scores = (q[i].float() * keys).sum(-1) * scale
        expected.append((scores.softmax(0).unsqueeze(-1) * values).sum(0))
    torch.testing.assert_close(out.float(), torch.stack(expected), atol=0.015, rtol=0.015)
