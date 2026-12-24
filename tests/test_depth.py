import numpy as np
import pytest

from looped_kv import DepthPolicy, relax_update


def test_depth_policy_slots_writes_and_steps():
    ro = DepthPolicy(trained=4, depth=12, layout="rtr-ro", alpha=0.5)
    ow = DepthPolicy(trained=4, depth=12, layout="rtr-ow", alpha=0.5)
    priv = DepthPolicy(trained=4, depth=12, layout="private", alpha=0.5)

    assert ro.slots == ow.slots == 4
    assert priv.slots == 12
    assert ro.kv_fraction() == pytest.approx(1 / 3)
    assert priv.kv_fraction() == 1.0

    for r in range(1, 13):
        assert ro.slot(r) == ow.slot(r) == min(r, 4)
        assert priv.slot(r) == r
        assert ro.writes(r) is (r <= 4)
        assert ow.writes(r) is True
        assert priv.writes(r) is True
        expected_step = 1.0 if r <= 4 else 0.5 ** (r - 4)
        assert ro.step_size(r) == pytest.approx(expected_step)


def test_cross_depth_prefix_sharing():
    ro4 = DepthPolicy(trained=4, depth=4, layout="rtr-ro")
    ro8 = DepthPolicy(trained=4, depth=8, layout="rtr-ro")
    ro12 = DepthPolicy(trained=4, depth=12, layout="rtr-ro")
    ow8 = DepthPolicy(trained=4, depth=8, layout="rtr-ow")
    priv8 = DepthPolicy(trained=4, depth=8, layout="private")
    ro_t3 = DepthPolicy(trained=3, depth=9, layout="rtr-ro")

    assert ro4.shares_prefix_with(ro8)
    assert ro8.shares_prefix_with(ro12)
    assert not ro8.shares_prefix_with(ow8)
    assert not ro8.shares_prefix_with(priv8)
    assert not ro8.shares_prefix_with(ro_t3)
    assert ow8.shares_prefix_with(ow8)


def test_kv_bytes_accounting():
    gib = 1024**3
    # Ouro-2.6B (48 looped attention layers, 16 KV heads, head_dim 128, BF16, 16,384 tokens).
    priv12 = DepthPolicy(trained=4, depth=12, layout="private")
    rtr12 = DepthPolicy(trained=4, depth=12, layout="rtr-ro")
    assert priv12.kv_bytes(16_384, 48, 16, 128) == 72 * gib
    assert rtr12.kv_bytes(16_384, 48, 16, 128) == 24 * gib

    # Ouro-2.6B at 2T=8 saves 24 GiB (48 -> 24 GiB).
    priv8 = DepthPolicy(trained=4, depth=8, layout="private")
    rtr8 = DepthPolicy(trained=4, depth=8, layout="rtr-ro")
    assert priv8.kv_bytes(16_384, 48, 16, 128) == 48 * gib
    assert rtr8.kv_bytes(16_384, 48, 16, 128) == 24 * gib

    # SenseNova-Loop-9B (6 looped + 2 outer attention layers, 4 KV heads, head_dim 256) saves 0.75 GiB.
    sn_priv = DepthPolicy(trained=2, depth=4, layout="private")
    sn_rtr = DepthPolicy(trained=2, depth=4, layout="rtr-ro")
    assert sn_priv.kv_bytes(16_384, 6, 4, 256, layers_out=2) / gib == 1.625
    assert sn_rtr.kv_bytes(16_384, 6, 4, 256, layers_out=2) / gib == 0.875

    # ARLoop-1.2B (24 looped layers, 4 KV heads, head_dim 128) at 2T=6: 4.50 -> 2.25 GiB.
    ar_priv = DepthPolicy(trained=3, depth=6, layout="private")
    ar_rtr = DepthPolicy(trained=3, depth=6, layout="rtr-ro")
    assert ar_priv.kv_bytes(16_384, 24, 4, 128) / gib == 4.5
    assert ar_rtr.kv_bytes(16_384, 24, 4, 128) / gib == 2.25


def test_relax_update_matches_eq1():
    # Minimal tensor-like wrapper with .float() and .to() to test Eq. (1) without torch.
    class _Tensor:
        def __init__(self, arr, dtype=np.float32):
            self.arr = np.asarray(arr, dtype=dtype)
            self.dtype = dtype

        def __sub__(self, other):
            return _Tensor(self.arr - other.arr, self.dtype)

        def __add__(self, other):
            val = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(self.arr + val, self.dtype)

        def __rmul__(self, scalar):
            return _Tensor(scalar * self.arr, self.dtype)

        def float(self):
            return _Tensor(self.arr.astype(np.float32), np.float32)

        def to(self, dtype):
            return _Tensor(self.arr.astype(dtype), dtype)

    prev = _Tensor([1.0, 2.0], np.float16)
    prop = _Tensor([5.0, -2.0], np.float16)
    out = relax_update(prev, prop, 2, 0.5)
    assert out.dtype == np.float16
    assert np.allclose(out.arr, np.array([2.0, 1.0], dtype=np.float16))


@pytest.mark.parametrize(
    ("trained", "depth", "layout", "alpha"),
    [
        (4, 3, "rtr-ro", 0.5),
        (0, 4, "rtr-ro", 0.5),
        (4, 8, "unknown", 0.5),
        (4, 8, "rtr-ro", 0.0),
        (4, 8, "rtr-ro", 1.5),
    ],
)
def test_invalid_depth_policy(trained, depth, layout, alpha):
    with pytest.raises(ValueError):
        DepthPolicy(trained=trained, depth=depth, layout=layout, alpha=alpha)
