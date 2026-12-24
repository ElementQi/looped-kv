"""Fixed KV read schedules and exact dependency laws (Sections 3--4)."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import product


def _positive(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer")


def _update_sources(
    key_sources: Sequence[int],
    value_sources: Sequence[int],
    layers: int,
) -> list[tuple[int, int]]:
    """Expand per-pass (key, value) pass indices into 1-based layer update indices."""
    if len(key_sources) != len(value_sources) or not key_sources:
        raise ValueError("Key and value schedules must have the same nonzero length")
    passes = len(key_sources)
    updates: list[tuple[int, int]] = []
    for k_src, v_src in zip(key_sources, value_sources, strict=True):
        _positive(k_src)
        _positive(v_src)
        if k_src > passes or v_src > passes:
            raise ValueError("A read refers to a pass that never executes")
        for layer in range(1, layers + 1):
            updates.append(((k_src - 1) * layers + layer, (v_src - 1) * layers + layer))
    return updates


@dataclass(frozen=True)
class Policy:
    """Pass r reads sources[r - 1] from earlier tokens at every layer."""

    sources: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.sources, tuple) or not self.sources:
            raise ValueError("Supply a nonempty tuple of one-based pass numbers")
        for source in self.sources:
            _positive(source)
            if source > len(self.sources):
                raise ValueError("A read refers to a pass that never executes")

    @classmethod
    def parse(cls, code: str) -> "Policy":
        """Read the paper's compact notation, e.g. 1133 for (1, 1, 3, 3)."""
        if not code or len(code) > 9 or not code.isascii() or not code.isdigit():
            raise ValueError("Use up to nine digits or supply an explicit tuple")
        return cls(tuple(map(int, code)))

    @property
    def retained(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.sources)))

    @property
    def lookahead(self) -> int:
        """Largest pass offset along a cross-token dependency."""
        return max(s - r for r, s in enumerate(self.sources, start=1))

    def span(self, tokens: int, layers: int) -> int:
        """Critical path in layer updates over a dense causal prefix (Proposition 5)."""
        _positive(tokens)
        _positive(layers)
        return layers * (len(self.sources) + (tokens - 1) * self.lookahead)

    @property
    def writer_key(self) -> tuple[int, int]:
        """Policy component of a prefix key for two-source schedules.

        Assumes fixed weights, positions, routing, token IDs, and self-KV semantics.
        """
        if self.lookahead or len(self.retained) != 2:
            raise ValueError("Writer grouping requires two sources and no lookahead")
        j = self.retained[-1]
        return j, self.sources[j - 1]

    def common_projections(self, other: "Policy", layers: int) -> int:
        """Length of guaranteed common KV projections when lookahead is zero (Proposition 7)."""
        _positive(layers)
        if self.lookahead or other.lookahead:
            raise ValueError("The projection bound requires no lookahead")
        for index, (a, b) in enumerate(zip(self.sources, other.sources, strict=False)):
            if a != b:
                # A layer projects KV before consuming its attention output.
                return index * layers + 1
        return min(len(self.sources), len(other.sources)) * layers

    def reusable_writes(self, other: "Policy", layers: int, tokens: int = 2) -> tuple[int, ...]:
        """Complete passes W_r guaranteed to match ``other`` through ``tokens`` (Proposition 7).

        Works for arbitrary schedules, including positive lookahead.
        """
        _positive(layers)
        if type(tokens) is not int or tokens < 1:
            raise ValueError("tokens must be a positive integer")
        if len(self.sources) != len(other.sources):
            raise ValueError("Policies must have the same number of passes")
        if tokens == 1 or self == other:
            return self.retained
        updates_a = _update_sources(self.sources, self.sources, layers)
        updates_b = _update_sources(other.sources, other.sources, layers)
        diff = next(
            i + 1 for i, (a, b) in enumerate(zip(updates_a, updates_b, strict=True)) if a != b
        )
        # Union of past projection indices read at update i (1-based).
        reads = [set(a) | set(b) for a, b in zip(updates_a, updates_b, strict=True)]
        reusable: list[int] = []
        for r in self.retained:
            bound = r * layers
            for _ in range(tokens - 2):
                earlier = {s for idx in range(bound - 1) for s in reads[idx]}
                if earlier:
                    bound = max(bound, max(earlier))
            if diff >= bound:
                reusable.append(r)
        return tuple(reusable)


def two_slot_policies(passes: int) -> Iterator[Policy]:
    """Enumerate schedules with exactly two distinct sources and no lookahead."""
    _positive(passes)
    for j in range(2, passes + 1):
        for tail in product((1, j), repeat=passes - j + 1):
            if j in tail:
                yield Policy((1,) * (j - 1) + tail)


def first_reachable_reader(
    writer_a: tuple[Sequence[int], Sequence[int]],
    writer_b: tuple[Sequence[int], Sequence[int]],
    reader_passes: Sequence[int],
    layers: int,
) -> int | None:
    """Earliest input token at which a reader can detect a writer difference (Proposition 6).

    Each writer is a ``(key_sources, value_sources)`` pair of per-pass indices.
    ``reader_passes`` lists the writer passes queried by the reader. Returns the
    1-based input index ``h + 3`` (predicting token ``h + 4``), or ``None`` if
    both writers always supply identical inputs to the reader.
    """
    _positive(layers)
    if not reader_passes:
        raise ValueError("reader_passes must be nonempty")
    updates_a = _update_sources(writer_a[0], writer_a[1], layers)
    updates_b = _update_sources(writer_b[0], writer_b[1], layers)
    if len(updates_a) != len(updates_b):
        raise ValueError("Writers must have the same number of passes")
    passes = len(writer_a[0])
    for r in reader_passes:
        _positive(r)
        if r > passes:
            raise ValueError("Reader requests a pass beyond the writer's depth")
    diff = next(
        (i + 1 for i, (a, b) in enumerate(zip(updates_a, updates_b, strict=True)) if a != b),
        None,
    )
    if diff is None:
        return None
    reads = [set(a) | set(b) for a, b in zip(updates_a, updates_b, strict=True)]
    bound = max(reader_passes) * layers
    hops = 0
    while True:
        if diff < bound:
            return hops + 3
        earlier = {s for idx in range(bound - 1) for s in reads[idx]}
        next_bound = max(earlier, default=bound)
        next_bound = max(bound, next_bound)
        if next_bound == bound:
            return None
        bound = next_bound
        hops += 1


def fork_schedule(
    retained: Sequence[int], reader: Policy
) -> tuple[tuple[int, ...], int, int, int]:
    """Minimum-work non-lookahead parallel writer for a fixed reader (Proposition 8).

    Returns ``(writer_sources, fork_pass, online_passes, depth_rounds)`` where:
    - ``writer_sources`` has length ``J = max(retained)`` with ``w_r <= r``,
    - ``fork_pass`` is the first pass ``k <= J`` where ``reader`` looks ahead (or ``J + 1``),
    - ``online_passes = R + J - k + 1`` is the minimum passes per new token with prefix sharing,
    - ``depth_rounds = R + max_r(c_r - r)`` is the reader's dependency length in units of ``D``.
    """
    if not retained or 1 not in retained:
        raise ValueError("retained must include pass 1")
    stored = sorted(set(retained))
    total_passes = len(reader.sources)
    if stored[-1] > total_passes:
        raise ValueError("retained passes cannot exceed reader depth")
    if not set(reader.retained).issubset(stored):
        raise ValueError("reader uses a pass not in retained")
    last_write = stored[-1]
    fork_pass = next(
        (r for r in range(1, last_write + 1) if reader.sources[r - 1] > r),
        last_write + 1,
    )
    writer_sources: list[int] = []
    for r in range(1, last_write + 1):
        if r < fork_pass:
            writer_sources.append(reader.sources[r - 1])
        else:
            writer_sources.append(max(j for j in stored if j <= r))
    online_passes = total_passes + last_write - fork_pass + 1
    depth_rounds = total_passes + max(s - r for r, s in enumerate(reader.sources, start=1))
    return tuple(writer_sources), fork_pass, online_passes, depth_rounds


def prefix_block_key(block_policies: Sequence[Policy]) -> tuple[tuple[int, int], ...]:
    """Sequence of writer-group keys across prefix blocks (Section 4.2 policy switching)."""
    return tuple(policy.writer_key for policy in block_policies)
