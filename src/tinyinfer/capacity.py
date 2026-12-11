"""Capacity: how much VRAM and host memory THIS run may use.

The engine must not decide that. What a checkpoint needs is an architecture fact; what a
machine can give is a deployment decision -- a person may deliberately cap a 24GB card at
6GB, or over-subscribe a 8GB card on purpose to see what the planner does. Neither number
can be read off the hardware, because the hardware does not know the intent.

So capacity is an INPUT:

  * the caller may state it explicitly (Engine(capacity=...)),
  * otherwise the adapter states it (ModelAdapter.capacity()),
  * and an adapter that wants "whatever the machine has" says so, once, in its own code.

Nothing here reads a device. The values are trusted as given; an over-large claim fails
at allocation time with the driver's own error, which is the honest failure.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable

GB = 1 << 30
MB = 1 << 20


@dataclasses.dataclass(frozen=True)
class DeviceCapacity:
    """One device this run may use, and how much of it."""

    index: int
    name: str
    vram_bytes: int

    @property
    def vram_gb(self) -> float:
        return self.vram_bytes / GB


@dataclasses.dataclass(frozen=True)
class Capacity:
    """What one engine run may spend. Every field is a decision, not a measurement."""

    vram_bytes: int
    ram_bytes: int
    #: bytes the runtime itself needs on top of the plan (allocator slack, workspaces).
    #: Stated by whoever states the plan; the engine measures the real value and stores it
    #: back through calibrate, so this default only applies to synthetic plans.
    devices: tuple[DeviceCapacity, ...] = ()
    #: bandwidths. None means "whoever built this capacity did not state them"; the engine
    #: falls back to measuring, which is the only honest source when nobody decided.
    h2d_bps: float | None = None
    disk_bps: float | None = None
    ram_bps: float | None = None

    def __post_init__(self) -> None:
        if self.vram_bytes < 0:
            raise ValueError("capacity: vram_bytes cannot be negative")
        if self.ram_bytes < 0:
            raise ValueError("capacity: ram_bytes cannot be negative")
        if self.devices:
            total = sum(d.vram_bytes for d in self.devices)
            if total > self.vram_bytes:
                raise ValueError(
                    f"capacity: devices claim {total} bytes but the run may only use "
                    f"{self.vram_bytes}; the device split cannot exceed the budget")

    # -- construction ------------------------------------------------------
    @classmethod
    def uniform(cls, *, vram_bytes: int, ram_bytes: int, device_count: int = 1,
                device_name: str = "cuda", **kwargs) -> "Capacity":
        """Split one budget evenly over N identical devices (no probing involved)."""
        if device_count <= 0:
            raise ValueError("capacity: device_count must be positive")
        per = vram_bytes // device_count
        devices = tuple(DeviceCapacity(index=i, name=device_name, vram_bytes=per)
                        for i in range(device_count))
        return cls(vram_bytes=vram_bytes, ram_bytes=ram_bytes, devices=devices, **kwargs)

    @classmethod
    def from_spec(cls, spec: Any) -> "Capacity":
        """Build from user-facing numbers (GB by default).

        Accepts a Capacity, a dict, or a string like "vram=6,ram=32" -- so a caller can
        express the intent without writing engine code.
        """
        if isinstance(spec, cls):
            return spec
        if isinstance(spec, str):
            spec = _parse_spec(spec)
        if not isinstance(spec, dict):
            raise TypeError(f"cannot read a capacity from {type(spec).__name__}")
        vram = spec.get("vram_bytes")
        if vram is None:
            vram = float(spec.get("vram_gb", spec.get("vram", 0))) * GB
        ram = spec.get("ram_bytes")
        if ram is None:
            ram = float(spec.get("ram_gb", spec.get("ram", 0))) * GB
        count = int(spec.get("devices", spec.get("device_count", 0)) or 0)
        devices = spec.get("device_capacities")
        if devices is None:
            if count > 0:
                return cls.uniform(vram_bytes=int(vram), ram_bytes=int(ram), device_count=count,
                                   device_name=str(spec.get("device_name", "cuda")),
                                   h2d_bps=spec.get("h2d_bps"), disk_bps=spec.get("disk_bps"),
                                   ram_bps=spec.get("ram_bps"))
            return cls(vram_bytes=int(vram), ram_bytes=int(ram),
                       h2d_bps=spec.get("h2d_bps"), disk_bps=spec.get("disk_bps"),
                       ram_bps=spec.get("ram_bps"))
        return cls(
            vram_bytes=int(vram), ram_bytes=int(ram),
            devices=tuple(DeviceCapacity(int(d["index"]), str(d.get("name", "cuda")),
                                         int(float(d.get("vram_gb", 0)) * GB)) for d in devices),
            h2d_bps=spec.get("h2d_bps"), disk_bps=spec.get("disk_bps"),
            ram_bps=spec.get("ram_bps"))

    # -- partitioning ------------------------------------------------------
    def split(self, weights: Iterable[float]) -> list[int]:
        """Divide vram_bytes over devices proportional to *weights* (bytes, free space...).

        Proportional split without a knob: the caller passes whatever it wants the split
        to follow, and this returns byte budgets that sum to exactly vram_bytes.
        """
        values = [float(w) for w in weights]
        if not values or any(v < 0 for v in values) or sum(values) <= 0:
            raise ValueError("capacity.split needs positive weights")
        total = sum(values)
        out = [int(self.vram_bytes * v / total) for v in values]
        out[-1] += self.vram_bytes - sum(out)
        return out

def _parse_spec(text: str) -> dict:
    """Parse "vram=6,ram=32,h2d=7.1e9" into a dict. GB for vram/ram, raw for *_bps."""
    out: dict[str, float] = {}
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"capacity spec entry {part!r} is not key=value")
        key, _, value = part.partition("=")
        out[key.strip()] = float(value)
    return out
