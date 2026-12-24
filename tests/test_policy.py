from itertools import product

import pytest

from looped_kv import (
    Policy,
    first_reachable_reader,
    fork_schedule,
    prefix_block_key,
    two_slot_policies,
)


@pytest.mark.parametrize("passes", range(2, 9))
def test_two_slot_classes(passes):
    policies = list(two_slot_policies(passes))
    assert len(set(policies)) == len(policies) == 2**passes - passes - 1
    assert len({p.writer_key for p in policies}) == 2 * passes - 3
    for p in policies:
        assert p.lookahead == 0 and len(p.retained) == 2


def test_same_storage_different_writers():
    a, b, c = map(Policy.parse, ("1131", "1133", "1113"))
    assert a.retained == b.retained == c.retained == (1, 3)
    assert a.writer_key == b.writer_key == (3, 3)
    assert c.writer_key == (3, 1)
    assert a.common_projections(b, 24) == 73
    assert b.common_projections(c, 24) == 49
    assert b.common_projections(b, 24) == 96


def test_table4_reusable_writes_and_lookahead_propagation():
    native = Policy.parse("1234")
    assert Policy.parse("1233").reusable_writes(native, layers=24, tokens=64) == (1, 2, 3)
    assert Policy.parse("1224").reusable_writes(native, layers=24, tokens=64) == (1, 2)
    assert Policy.parse("1134").reusable_writes(native, layers=24, tokens=64) == (1,)

    # Appendix D.6 example: 2341 vs 2342 first disagree on W1 at token 5.
    a, b = Policy.parse("2341"), Policy.parse("2342")
    assert a.reusable_writes(b, layers=24, tokens=4) == (1,)
    assert a.reusable_writes(b, layers=24, tokens=5) == ()


def test_first_reachable_reader_indirect_effect():
    # Section 3.2 / Proposition 6: reader only reads W1, W2, W2 on 24-layer ARLoop.
    w_k1 = ((1, 2, 1), (1, 3, 3))
    w_k2 = ((1, 2, 2), (1, 3, 3))
    assert first_reachable_reader(w_k1, w_k2, (1, 2, 2), layers=24) == 4

    # Closing the pass-2 value path makes the difference unreachable.
    w_closed_1 = ((1, 2, 1), (1, 2, 3))
    w_closed_2 = ((1, 2, 2), (1, 2, 3))
    assert first_reachable_reader(w_closed_1, w_closed_2, (1, 2, 2), layers=24) is None


def test_fork_schedule_and_prefix_block_key():
    # Proposition 8: reader 1333 with stored {1, 3} forks at pass 2.
    writer, fork_pass, online_passes, depth_rounds = fork_schedule((1, 3), Policy.parse("1333"))
    assert writer == (1, 1, 3)
    assert fork_pass == 2
    assert online_passes == 6
    assert depth_rounds == 5

    # No lookahead: reader 1133 shares all writer passes (0 extra passes).
    writer2, fork2, online2, depth2 = fork_schedule((1, 3), Policy.parse("1133"))
    assert writer2 == (1, 1, 3)
    assert fork2 == 4
    assert online2 == 4
    assert depth2 == 4

    # Section 4.2 policy switching: PQPP and PPQP have distinct block keys.
    p, q = Policy.parse("1122"), Policy.parse("1222")
    assert prefix_block_key((p, q, p, p)) != prefix_block_key((p, p, q, p))


@pytest.mark.parametrize("code", ["", "0", "12a", "1235", "1234567891"])
def test_invalid_rule(code):
    with pytest.raises(ValueError):
        Policy.parse(code)


@pytest.mark.parametrize("code", ["1234", "1111", "1333", "2112"])
def test_reject_unsupported_groups(code):
    with pytest.raises(ValueError):
        _ = Policy.parse(code).writer_key


def test_span_matches_longest_path():
    # Independent DP. A previous token can supply a projection as soon as
    # the preceding layer has finished. This includes forward pass references.
    for sources in product(range(1, 5), repeat=4):
        for depth in (1, 2, 5):
            previous = [0] * (4 * depth + 1)
            for tokens in range(1, 8):
                current = [0]
                for source in sources:
                    for layer in range(depth):
                        edge = previous[(source - 1) * depth + layer]
                        current.append(1 + max(current[-1], edge))
                assert Policy(sources).span(tokens, depth) == current[-1]
                previous = current
