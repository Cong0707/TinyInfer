"""GGUF container access for tinyinfer.

This module is deliberately format-only. It does not decide how a model computes. A
GGUFAdapter consumes its tensor names and quantized payloads while the engine keeps owning
streaming, slots and memory budgets.
"""
from __future__ import annotations

import dataclasses
import mmap
import os
import re
import struct
import threading
from pathlib import Path
from typing import Any

import torch

from .loading import TensorRegion


_DENSE = {
    0: ("F32", torch.float32), 1: ("F16", torch.float16), 30: ("BF16", torch.bfloat16),
    24: ("I8", torch.int8), 25: ("I16", torch.int16), 26: ("I32", torch.int32),
    27: ("I64", torch.int64),
}
_QBLOCK = {
    2: (32, 18, "Q4_0"), 3: (32, 20, "Q4_1"), 6: (32, 22, "Q5_0"),
    7: (32, 24, "Q5_1"), 8: (32, 34, "Q8_0"), 10: (256, 84, "Q2_K"),
    11: (256, 110, "Q3_K"), 12: (256, 144, "Q4_K"), 13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"), 15: (256, 292, "Q8_K"),
    16: (256, 66, "IQ2_XXS"), 17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"), 19: (256, 50, "IQ1_S"),
    20: (32, 18, "IQ4_NL"), 21: (256, 110, "IQ3_S"),
    22: (256, 82, "IQ2_S"), 23: (256, 136, "IQ4_XS"),
    29: (256, 56, "IQ1_M"), 9: (32, 36, "Q8_1"), 39: (32, 17, "MXFP4"), 40: (64, 36, "NVFP4"),
}


@dataclasses.dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    shape: tuple[int, ...]
    qtype: str
    ggml_type: int
    nbytes: int
    shard: str
    file_offset: int
    physical_shape: tuple[int, ...]

    @property
    def dtype(self) -> torch.dtype:
        dense = _DENSE.get(self.ggml_type)
        return dense[1] if dense is not None else torch.uint8

    @property
    def storage_dtype(self) -> str:
        return self.qtype if self.ggml_type in _DENSE else "U8"


def _read_string(f) -> str:
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("truncated GGUF string length")
    n = struct.unpack("<Q", raw)[0]
    if n > (1 << 31):
        raise ValueError(f"implausible GGUF string length {n}")
    data = f.read(n)
    if len(data) != n:
        raise ValueError("truncated GGUF string")
    return data.decode("utf-8", "strict")


def _read_value(f, kind: int):
    if kind == 0: return struct.unpack("<B", f.read(1))[0]
    if kind == 1: return struct.unpack("<b", f.read(1))[0]
    if kind == 2: return struct.unpack("<H", f.read(2))[0]
    if kind == 3: return struct.unpack("<h", f.read(2))[0]
    if kind == 4: return struct.unpack("<I", f.read(4))[0]
    if kind == 5: return struct.unpack("<i", f.read(4))[0]
    if kind == 6: return struct.unpack("<f", f.read(4))[0]
    if kind == 7: return bool(struct.unpack("<B", f.read(1))[0])
    if kind == 8: return _read_string(f)
    if kind == 9:
        elem_kind, count = struct.unpack("<IQ", f.read(12))
        if count > (1 << 27):
            raise ValueError(f"implausible GGUF array length {count}")
        return [_read_value(f, elem_kind) for _ in range(count)]
    if kind == 10: return struct.unpack("<Q", f.read(8))[0]
    if kind == 11: return struct.unpack("<q", f.read(8))[0]
    if kind == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"unsupported GGUF metadata type {kind}")


def _product(shape: tuple[int, ...]) -> int:
    out = 1
    for n in shape:
        out *= int(n)
    return out


class GGUFStore:
    """Read-only, bounded-memory access to one GGUF file or a GGUF shard set."""

    def __init__(self, source, *, max_mmaps: int = 8):
        paths = self._paths(source)
        if not paths:
            raise FileNotFoundError(f"no GGUF files under {source!r}")
        self.model_dirs = [p.parent for p in paths]
        self.model_dir = paths[0].parent
        self._paths_by_name = {p.name: p for p in paths}
        self._headers: dict[str, tuple[dict[str, Any], int]] = {}
        self._infos: dict[str, GGUFTensorInfo] = {}
        self._maps: dict[str, mmap.mmap] = {}
        self._map_lock = threading.Lock()
        self._max_mmaps = int(max_mmaps)
        self._shard_metadata: dict[str, dict[str, Any]] = {}
        self.metadata: dict[str, Any] = {}
        self.weight_map: dict[str, str] = {}
        self._packed_expert_specs: list[dict] = []
        self._packed_expert_blobs: dict[tuple[int, int], Any] = {}
        self.index = self
        self._parse_all(paths)
        self._validate_splits()

    @staticmethod
    def _paths(source) -> list[Path]:
        raw = [source] if isinstance(source, (str, Path)) else list(source)
        paths: list[Path] = []
        for item in raw:
            p = Path(item)
            if p.is_dir():
                paths.extend(sorted(p.glob("*.gguf")))
            elif p.is_file() and p.suffix.lower() == ".gguf":
                split = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", p.name)
                if split is None:
                    paths.append(p)
                    continue
                stem, _, count = split.groups()
                paths.extend(p.parent / f"{stem}-{i:05d}-of-{count}.gguf"
                             for i in range(1, int(count) + 1))
        return list(dict.fromkeys(paths))

    @staticmethod
    def _data_start(f) -> tuple[dict[str, Any], int, list[tuple[str, tuple[int, ...], int, int]]]:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        head = f.read(20)
        if len(head) != 20:
            raise ValueError("truncated GGUF header")
        version, n_tensors, n_meta = struct.unpack("<IQQ", head)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        if n_tensors > 10_000_000 or n_meta > 1_000_000:
            raise ValueError("implausible GGUF counts")
        metadata: dict[str, Any] = {}
        for _ in range(n_meta):
            key = _read_string(f)
            kind_raw = f.read(4)
            if len(kind_raw) != 4:
                raise ValueError("truncated GGUF metadata type")
            metadata[key] = _read_value(f, struct.unpack("<I", kind_raw)[0])
        rows = []
        for _ in range(n_tensors):
            name = _read_string(f)
            raw = f.read(4)
            if len(raw) != 4:
                raise ValueError("truncated GGUF tensor rank")
            ndim = struct.unpack("<I", raw)[0]
            if ndim > 8:
                raise ValueError(f"implausible GGUF tensor rank {ndim}")
            dims_raw = f.read(8 * ndim)
            if len(dims_raw) != 8 * ndim:
                raise ValueError("truncated GGUF tensor shape")
            dims = struct.unpack("<" + "Q" * ndim, dims_raw)
            raw = f.read(12)
            if len(raw) != 12:
                raise ValueError("truncated GGUF tensor info")
            qtype, offset = struct.unpack("<IQ", raw)
            rows.append((name, tuple(reversed(tuple(int(x) for x in dims))), int(qtype), int(offset)))
        align = int(metadata.get("general.alignment", 32) or 32)
        if align <= 0 or align & (align - 1):
            raise ValueError(f"invalid GGUF alignment {align}")
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
        return metadata, data_start, rows

    def _parse_all(self, paths: list[Path]) -> None:
        for path in paths:
            with path.open("rb") as f:
                try:
                    metadata, data_start, rows = self._data_start(f)
                except (ValueError, struct.error) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                name = path.name
                self._shard_metadata[name] = metadata
                entries = {}
                self._headers[name] = (entries, data_start)
                if not self.metadata:
                    self.metadata = dict(metadata)
                else:
                    for k, v in metadata.items():
                        if k not in self.metadata:
                            self.metadata[k] = v
                file_size = path.stat().st_size
                for tensor_name, shape, ggml_type, offset in rows:
                    if tensor_name in self._infos:
                        raise ValueError(f"duplicate GGUF tensor {tensor_name}")
                    q = _DENSE.get(ggml_type)
                    if q is not None:
                        nbytes = _product(shape) * torch.tensor([], dtype=q[1]).element_size()
                        physical = shape
                        qname = q[0]
                    else:
                        q = _QBLOCK.get(ggml_type)
                        if q is None:
                            raise ValueError(f"unsupported GGML tensor type {ggml_type} for {tensor_name}")
                        block, block_bytes, qname = q
                        elements = _product(shape)
                        if elements % block or not shape or int(shape[-1]) % block:
                            raise ValueError(f"{tensor_name}: GGML row width {shape[-1] if shape else 0} must be divisible by {block}")
                        nbytes = elements // block * block_bytes
                        row_bytes = (int(shape[-1]) // block) * block_bytes
                        physical = tuple(shape[:-1]) + (row_bytes,)
                    start = data_start + offset
                    if start < data_start or start + nbytes > file_size:
                        raise ValueError(f"{tensor_name}: tensor data is outside GGUF file")
                    info = GGUFTensorInfo(tensor_name, shape, qname, ggml_type, int(nbytes),
                                          name, start, physical)
                    self._infos[tensor_name] = info
                    self.weight_map[tensor_name] = name
                    entries[tensor_name] = {
                        "shape": physical,
                        "dtype": info.storage_dtype,
                        "data_offsets": [int(offset), int(offset + nbytes)],
                    }

    def _validate_splits(self):
        count = int(self.metadata.get("split.count", 0))
        if not count:
            return
        parts = sorted(int(md.get("split.no", -1)) for md in self._shard_metadata.values())
        if parts != list(range(count)) or any(int(md.get("split.count", 0)) != count
                                               for md in self._shard_metadata.values()):
            raise ValueError(f"{self.model_dir}: incomplete GGUF shard set ({parts}, expected {count})")
        total = self.metadata.get("split.tensors.count")
        if total is not None and len(self.weight_map) != int(total):
            raise ValueError(f"{self.model_dir}: GGUF shard set contains {len(self.weight_map)} of {total} tensors")

    def _header(self, shard: str):
        return self._headers[shard]

    def shard_files(self) -> list[str]:
        return sorted(self._paths_by_name)

    def configure_packed_experts(self, specs: list[dict]) -> None:
        self._packed_expert_specs = [dict(s) for s in specs]
        self._packed_expert_blobs.clear()
        self._expert_slot_bytes = 0
        if not specs:
            return
        template = specs[0]["name"]
        prefix, suffix = template.split("{layer}")
        layers = [int(part) for name in self.weight_map if name.startswith(prefix)
                  and name.endswith(suffix)
                  and (part := name[len(prefix):len(name) - len(suffix)]).isdigit()]
        layer_count = specs[0].get("layer_count")
        if layer_count is not None:
            layers = range(int(layer_count))
        self._expert_slot_bytes = max(self.expert_blob(layer, 0).total_bytes for layer in layers)

    def expert_slot_bytes(self) -> int:
        return self._expert_slot_bytes

    def expert_blob(self, layer: int, expert: int):
        from .loading import ExpertBlob, ReadSegment, TensorSlot
        key = (int(layer), int(expert))
        if key in self._packed_expert_blobs:
            return self._packed_expert_blobs[key]
        if not self._packed_expert_specs:
            raise RuntimeError("packed expert layout has not been configured")
        tensors = {}
        segments = []
        dest = 0
        for spec in self._packed_expert_specs:
            name = spec["name"].format(layer=layer)
            info = self.tensor_info(name)
            count = int(spec["count"])
            if not 0 <= expert < count or info.nbytes % count:
                raise ValueError(f"invalid expert {expert} for packed tensor {name}")
            per = info.nbytes // count
            if info.shape[0] != count or info.physical_shape[0] != count:
                raise ValueError(f"packed tensor {name} axis 0 does not match expert count {count}")
            if info.ggml_type in _DENSE:
                alignment = torch.empty((), dtype=_DENSE[info.ggml_type][1]).element_size()
                dest = (dest + alignment - 1) // alignment * alignment
            segments.append(ReadSegment(info.shard, info.file_offset + per * expert, per, dest))
            tensors[str(spec["short"])] = TensorSlot(
                name=str(spec["short"]), dest_offset=dest, nbytes=per,
                shape=tuple(info.physical_shape[1:]), dtype=info.storage_dtype)
            dest += per
        # The slot arena can start the next blob at any slot boundary.
        dest = (dest + 3) // 4 * 4
        blob = ExpertBlob(layer=int(layer), expert=int(expert), total_bytes=dest,
                          segments=tuple(segments), tensors=tensors)
        self._packed_expert_blobs[key] = blob
        return blob

    def expert_blob_bytes(self, layer: int = 0, expert: int = 0) -> int:
        return self.expert_blob(layer, expert).total_bytes

    def shard_path(self, shard: str) -> Path:
        return self._paths_by_name[shard]

    def shard_of(self, name: str) -> str:
        return self._infos[name].shard

    def shard_files_list(self) -> list[str]:
        return sorted(self._paths_by_name)

    def has(self, name: str) -> bool:
        return name in self._infos

    def missing(self, names) -> list[str]:
        return [n for n in names if n not in self._infos]

    def tensor_info(self, name: str) -> GGUFTensorInfo:
        try:
            return self._infos[name]
        except KeyError as exc:
            raise KeyError(f"tensor {name} not found in GGUF") from exc

    def tensor_nbytes(self, name: str) -> int:
        return self.tensor_info(name).nbytes

    def get_slice_info(self, name: str) -> tuple[tuple[int, ...], str]:
        info = self.tensor_info(name)
        return info.physical_shape, info.storage_dtype

    def region(self, name: str) -> TensorRegion:
        info = self.tensor_info(name)
        return TensorRegion(name=name, shard=info.shard, file_offset=info.file_offset,
                            nbytes=info.nbytes, shape=info.physical_shape,
                            dtype=info.storage_dtype)

    def _map_shard(self, shard: str) -> mmap.mmap:
        with self._map_lock:
            mapped = self._maps.pop(shard, None)
            if mapped is None:
                with self.shard_path(shard).open("rb") as f:
                    mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if self._max_mmaps > 0:
                if len(self._maps) >= self._max_mmaps:
                    # An in-flight read retains its own reference to the mapping.
                    del self._maps[next(iter(self._maps))]
                self._maps[shard] = mapped
            return mapped

    def _read(self, info: GGUFTensorInfo, destination=None):
        n = info.nbytes
        if destination is None:
            destination = torch.empty(n, dtype=torch.uint8, pin_memory=False)
        if destination.dtype != torch.uint8 or destination.numel() < n or destination.device.type != "cpu":
            raise ValueError("GGUF destination must be a CPU uint8 buffer of sufficient size")
        mapped = self._map_shard(info.shard)
        if info.file_offset < 0 or info.file_offset + n > len(mapped):
            raise ValueError(f"truncated GGUF tensor {info.name}")
        view = memoryview(destination.numpy()).cast("B")[:n]
        with memoryview(mapped) as source:
            view[:] = source[info.file_offset:info.file_offset + n]
        return destination[:n]

    def get(self, name: str) -> torch.Tensor:
        info = self.tensor_info(name)
        raw = self._read(info)
        return raw.view(info.dtype).view(info.physical_shape)

    def tensor_view(self, name: str, raw: torch.Tensor) -> torch.Tensor:
        info = self.tensor_info(name)
        return raw.view(info.dtype).view(info.physical_shape)

    def get_rows(self, name: str, first: int, count: int, destination=None) -> torch.Tensor:
        info = self.tensor_info(name)
        if len(info.shape) != 2 or first < 0 or count < 0 or first + count > info.shape[0]:
            raise ValueError(f"{name}: row range {first}+{count} is outside {info.shape}")
        stride = info.nbytes // info.shape[0]
        shape = (count, info.physical_shape[1])
        part = dataclasses.replace(info, nbytes=count * stride,
                                   file_offset=info.file_offset + first * stride)
        raw = self._read(part, destination)
        return raw.view(info.dtype).view(shape)

    def read_into(self, name: str, destination: torch.Tensor):
        return self._read(self.tensor_info(name), destination)

    def close(self):
        with self._map_lock:
            self._maps.clear()
        self._headers.clear()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
