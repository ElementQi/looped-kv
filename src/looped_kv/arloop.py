"""Independent key and value sources for ARLoop's three passes."""

import torch
from torch.nn.functional import cross_entropy

from looped_kv import Policy

# Each pair gives the key schedule followed by the value schedule.
_NATIVE = (Policy.parse("123"), Policy.parse("123"))
_V1 = (Policy.parse("113"), Policy.parse("113"))
_V3 = (Policy.parse("113"), Policy.parse("133"))


class _History:
    def __init__(self, schedule, capacity, donor=None):
        self.schedule = schedule
        self.capacity = capacity
        self.donor = donor
        self.position = 0
        self.data = {}

    def get_seq_length(self, *args):
        return self.position

    def update(self, key, value, layer_idx):
        step, layer = divmod(layer_idx, 24)
        pair = []
        for i, x in enumerate((key, value)):
            policy = self.schedule[i]
            slot = (step + 1, layer, i)
            if self.donor is None and step + 1 in policy.retained:
                if slot not in self.data:
                    self.data[slot] = x.new_empty(
                        x.size(0), x.size(1), self.capacity, x.size(3)
                    )
                self.data[slot][:, :, self.position : self.position + 1].copy_(x)
            if self.position:
                # A crossed reader consumes only the donor's strict past.
                history = self if self.donor is None else self.donor
                past = history.data[policy.sources[step], layer, i][:, :, : self.position]
                x = torch.cat((past, x), dim=2)
            pair.append(x)
        return tuple(pair)


@torch.inference_mode()
def crossed_losses(model, tokens: torch.Tensor, targets: int = 16) -> torch.Tensor:
    """Return [batch, writer, reader] NLL. Writers are native, V1, V3. Readers are V1, V3."""
    if model.config.physical_layers != 24 or model.config.loop_count != 3:
        raise ValueError("Expected ARLoop-1.2B with 24 layers and three passes")
    if tokens.ndim != 2 or not 1 <= targets < tokens.shape[1]:
        raise ValueError("Each row must include context and all targets")

    def step(history, position):
        history.position = position
        return (
            model(
                input_ids=tokens[:, position : position + 1],
                past_key_values=history,
                use_cache=True,
            )
            .logits[:, 0]
            .float()
        )

    length = tokens.shape[1] - 1
    rows = []
    for writer in (_NATIVE, _V1, _V3):
        bank = _History(writer, length)
        for i in range(length):
            step(bank, i)
        row = []
        for reader in (_V1, _V3):
            probe = _History(reader, length, donor=bank)
            losses = [
                cross_entropy(step(probe, i), tokens[:, i + 1], reduction="none")
                for i in range(length - targets, length)
            ]
            row.append(torch.stack(losses, dim=1).double().mean(dim=1))
        rows.append(torch.stack(row, dim=1))
        del probe, bank
    return torch.stack(rows, dim=1)
