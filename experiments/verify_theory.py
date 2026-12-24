"""Verify the paper's exact dependency, sharing, and memory laws on CPU."""

from looped_kv import (
    DepthPolicy,
    Policy,
    first_reachable_reader,
    fork_schedule,
    prefix_block_key,
    two_slot_policies,
)


def main() -> None:
    # Proposition 5: critical path of prefill D [R + (L - 1) a].
    p_1133, p_1333 = Policy.parse("1133"), Policy.parse("1333")
    print("Proposition 5 (L=64, R=4, in units of D):")
    print(f"  1133: {p_1133.span(64, 1)}D  (lookahead a={p_1133.lookahead})")
    print(f"  1333: {p_1333.span(64, 1)}D  (lookahead a={p_1333.lookahead})")

    # Proposition 6: indirect reachability on 3-pass ARLoop (24 layers).
    w_k1 = ((1, 2, 1), (1, 3, 3))
    w_k2 = ((1, 2, 2), (1, 3, 3))
    w_closed_a = ((1, 2, 1), (1, 2, 3))
    w_closed_b = ((1, 2, 2), (1, 2, 3))
    print("\nProposition 6 (reader uses only W1, W2, W2 on 24-layer ARLoop):")
    print(
        f"  values (1,3,3) -> first reachable token: {first_reachable_reader(w_k1, w_k2, (1, 2, 2), 24)}"
    )
    print(
        f"  values (1,2,3) -> first reachable token: "
        f"{first_reachable_reader(w_closed_a, w_closed_b, (1, 2, 2), 24)}"
    )

    # Proposition 7 & Table 4: exact reusable native writes.
    native = Policy.parse("1234")
    print("\nProposition 7 / Table 4 (reusable complete writes from native 1234):")
    for code in ("1233", "1224", "1134"):
        pol = Policy.parse(code)
        print(
            f"  {code}: stored={pol.retained}, reusable={pol.reusable_writes(native, layers=24, tokens=64)}"
        )
    a, b = Policy.parse("2341"), Policy.parse("2342")
    for tokens in (4, 5):
        print(
            f"  2341 vs 2342 at L={tokens}: reusable={a.reusable_writes(b, layers=24, tokens=tokens)}"
        )

    # Section 4.1 & 4.2: two-slot equivalence classes and multi-block policy switching.
    policies = list(two_slot_policies(4))
    groups = sorted({p.writer_key for p in policies})
    print(
        f"\nSection 4.1 (R=4 two-slot parallel policies): {len(policies)} policies -> {len(groups)} groups"
    )
    print(f"  groups (j, s_j): {groups}")
    p, q = Policy.parse("1122"), Policy.parse("1222")
    print(
        f"  block keys PQPP != PPQP: "
        f"{prefix_block_key((p, q, p, p)) != prefix_block_key((p, p, q, p))}"
    )

    # Proposition 8: minimum-work parallel writer fork.
    writer, fork_pass, online_passes, depth_rounds = fork_schedule((1, 3), Policy.parse("1333"))
    print(
        f"\nProposition 8 (reader 1333, stored={{1,3}}): "
        f"writer={writer}, fork_pass={fork_pass}, online_passes={online_passes}, depth={depth_rounds}D"
    )

    # Section 5.1 & 5.3: cross-depth prefix sharing and memory accounting (Proposition 2).
    ro4 = DepthPolicy(trained=4, depth=4, layout="rtr-ro")
    ro12 = DepthPolicy(trained=4, depth=12, layout="rtr-ro")
    priv12 = DepthPolicy(trained=4, depth=12, layout="private")
    gib = 1024**3
    ouro_priv = priv12.kv_bytes(16_384, layers_loop=48, kv_heads=16, head_dim=128) / gib
    ouro_rtr = ro12.kv_bytes(16_384, layers_loop=48, kv_heads=16, head_dim=128) / gib
    sn_priv = (
        DepthPolicy(trained=2, depth=4, layout="private").kv_bytes(
            16_384, layers_loop=6, kv_heads=4, head_dim=256, layers_out=2
        )
        / gib
    )
    sn_rtr = (
        DepthPolicy(trained=2, depth=4, layout="rtr-ro").kv_bytes(
            16_384, layers_loop=6, kv_heads=4, head_dim=256, layers_out=2
        )
        / gib
    )
    print("\nSection 5 (cross-depth RTR-RO sharing & KV accounting at 16,384 tokens, BF16):")
    print(f"  RTR-RO 4-pass & 12-pass share prefix: {ro4.shares_prefix_with(ro12)}")
    print(f"  Ouro-2.6B (R=12): Private={ouro_priv:.2f} GiB -> RTR={ouro_rtr:.2f} GiB")
    print(
        f"  SenseNova-Loop-9B (2T=4, 6 looped + 2 outer attn layers): "
        f"Private={sn_priv:.3f} GiB -> RTR={sn_rtr:.3f} GiB (saves {sn_priv - sn_rtr:.2f} GiB)"
    )


if __name__ == "__main__":
    main()
