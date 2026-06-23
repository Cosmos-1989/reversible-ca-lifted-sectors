from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ClockSchedule:
    """Synchronized duty-cycle schedule for optional clocked updates.

    All sites are assumed to carry the same local phase register, which is an
    exact invariant submanifold of the full synchronized clock dynamics.
    """

    period: int
    gradient_phi: tuple[int, ...] = (0,)
    gradient_chi: tuple[int, ...] = (0,)
    mass_phi: tuple[int, ...] = (0,)
    mass_chi: tuple[int, ...] = (0,)
    eta: tuple[int, ...] = (0,)
    lambda_phi: tuple[int, ...] = (0,)
    lambda_chi: tuple[int, ...] = (0,)
    g: tuple[int, ...] = (0,)

    @classmethod
    def from_mapping(cls, data: dict | None) -> "ClockSchedule | None":
        if data is None:
            return None
        period = int(data["period"])
        return cls(
            period=period,
            gradient_phi=_as_tuple(data.get("gradient_phi", range(period))),
            gradient_chi=_as_tuple(data.get("gradient_chi", range(period))),
            mass_phi=_as_tuple(data.get("mass_phi", range(period))),
            mass_chi=_as_tuple(data.get("mass_chi", range(period))),
            eta=_as_tuple(data.get("eta", range(period))),
            lambda_phi=_as_tuple(data.get("lambda_phi", range(period))),
            lambda_chi=_as_tuple(data.get("lambda_chi", range(period))),
            g=_as_tuple(data.get("g", range(period))),
        )

    def is_active(self, channel: str, phase: int) -> int:
        active = getattr(self, channel)
        return 1 if (phase % self.period) in active else 0


def _as_tuple(values: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in values)
