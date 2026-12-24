"""Cross-depth cache policies and damped residual updates (Section 5)."""

from dataclasses import dataclass
from typing import Literal

Layout = Literal["private", "rtr-ro", "rtr-ow"]


def _positive(value: int, name: str = "value") -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"Expected a positive integer for {name}")


@dataclass(frozen=True)
class DepthPolicy:
    """KV layout and step schedule for running R >= T passes per token.

    - ``private`` allocates R slots and writes every pass.
    - ``rtr-ro`` (Relaxed Terminal Reuse, Read-Only) allocates T slots and leaves
      W_T untouched on extra passes, enabling exact prefix sharing across depths.
    - ``rtr-ow`` (Relaxed Terminal Reuse, Overwrite) allocates T slots and
      overwrites slot T on every extra pass.
    """

    trained: int
    depth: int
    layout: Layout = "rtr-ro"
    alpha: float = 0.5

    def __post_init__(self) -> None:
        _positive(self.trained, "trained")
        _positive(self.depth, "depth")
        if self.depth < self.trained:
            raise ValueError("Requested depth must be at least trained depth")
        if self.layout not in ("private", "rtr-ro", "rtr-ow"):
            raise ValueError("layout must be 'private', 'rtr-ro', or 'rtr-ow'")
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("alpha must lie in (0, 1]")

    @property
    def slots(self) -> int:
        """Number of KV slots stored per token in each looped attention layer."""
        return self.depth if self.layout == "private" else self.trained

    @property
    def extra_passes(self) -> int:
        return self.depth - self.trained

    def slot(self, pass_index: int) -> int:
        """One-based physical KV slot accessed by one-based ``pass_index``."""
        _positive(pass_index, "pass_index")
        if pass_index > self.depth:
            raise ValueError("pass_index exceeds policy depth")
        return pass_index if self.layout == "private" else min(pass_index, self.trained)

    def writes(self, pass_index: int) -> bool:
        """Whether one-based ``pass_index`` writes KV into its slot."""
        _positive(pass_index, "pass_index")
        if pass_index > self.depth:
            raise ValueError("pass_index exceeds policy depth")
        if self.layout == "rtr-ro":
            return pass_index <= self.trained
        return True

    def step_size(self, pass_index: int) -> float:
        """Relaxation weight gamma_k = alpha^k for pass T + k (1.0 on native passes)."""
        _positive(pass_index, "pass_index")
        if pass_index > self.depth:
            raise ValueError("pass_index exceeds policy depth")
        if pass_index <= self.trained:
            return 1.0
        return self.alpha ** (pass_index - self.trained)

    def kv_fraction(self) -> float:
        """Ratio of looped-layer KV slots retained relative to Private."""
        return self.slots / self.depth

    def shares_prefix_with(self, other: "DepthPolicy") -> bool:
        """Exact-arithmetic prefix-sharing condition across depths (Proposition 4)."""
        if self.trained != other.trained:
            return False
        if self.layout == "rtr-ro" and other.layout == "rtr-ro":
            return True
        return self == other

    def kv_bytes(
        self,
        tokens: int,
        layers_loop: int,
        kv_heads: int,
        head_dim: int,
        *,
        layers_out: int = 0,
        dtype_bytes: int = 2,
        batch: int = 1,
    ) -> int:
        """Exact KV cache payload in bytes (Proposition 2): 2 b B C H d (P_out + S P_loop)."""
        for val, label in (
            (tokens, "tokens"),
            (layers_loop, "layers_loop"),
            (kv_heads, "kv_heads"),
            (head_dim, "head_dim"),
            (dtype_bytes, "dtype_bytes"),
            (batch, "batch"),
        ):
            _positive(val, label)
        if type(layers_out) is not int or layers_out < 0:
            raise ValueError("layers_out must be a nonnegative integer")
        return (
            2
            * dtype_bytes
            * batch
            * tokens
            * kv_heads
            * head_dim
            * (layers_out + self.slots * layers_loop)
        )


def relax_update(previous, proposal, extra_step: int, alpha: float = 0.5):
    """Apply Eq. (1) in FP32 and cast back: h_{T+k} = h_{T+k-1} + alpha^k (F_k - h_{T+k-1})."""
    _positive(extra_step, "extra_step")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    gamma = alpha**extra_step
    delta = (proposal - previous).float()
    return (previous.float() + gamma * delta).to(proposal.dtype)
