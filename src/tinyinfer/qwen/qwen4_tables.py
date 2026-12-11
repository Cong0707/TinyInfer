"""Qwen4 as an engine model.

The engine owns everything that is expensive and architecture-blind: streaming weights
from disk, the weight ring, expert slots, KV ownership, layer residency. This module
owns only what is Qwen4-specific:

  * which tensors belong to a layer and what the checkpoint calls them,
  * the meta-device skeleton, so a 113GB checkpoint can exist without its bytes,
  * the router-to-slot bridge (the reference module keeps every expert in one packed
    tensor; here the bytes come from the engine expert supply per token),
  * the PLE n-gram table, which is 38GB of row lookups and is never materialised,
  * position embeddings / attention masks / the hyper-connection collapse.

The layer arithmetic itself is the reference implementation of the same architecture,
called with the same arguments. That is the only way a checkpoint change stays correct
without re-deriving the maths here.
"""
from __future__ import annotations

import json
import threading
from typing import Any

import torch


class RowTableEmbedding(torch.nn.Module):
    """An embedding whose rows are read from the checkpoint on demand.

    The PLE n-gram tables are 38GB across 128 shards. A token needs 16 rows of 128 bf16
    values (4KB). Materialising the table to use 4KB of it per token is what the old
    layout forced; reading rows keeps the table on disk and costs one 4KB pread.
    """

    def __init__(self, store, name_template: str, shard_count: int, rows_per_shard: int,
                 dim: int, dtype: torch.dtype):
        super().__init__()
        self.store = store
        self.name_template = name_template
        self.shard_count = int(shard_count)
        self.rows_per_shard = int(rows_per_shard)
        self.embedding_dim = int(dim)
        self.dtype = dtype
        self.num_embeddings = self.shard_count * self.rows_per_shard
        # Registered so callers that ask for .weight.device (the reference does) get an
        # answer without the table existing.
        self.weight = torch.nn.Parameter(torch.empty(0, dim, dtype=dtype), requires_grad=False)
        self._handles: dict[int, Any] = {}
        self._lock = threading.Lock()

    def _shard_file(self, shard: int):
        handle = self._handles.get(shard)
        if handle is None:
            name = self.name_template.format(i=shard)
            path = self.store.shard_path(self.store.weight_map[name])
            handle = open(path, "rb")
            self._handles[shard] = handle
        return handle

    def _shard_layout(self, shard: int):
        name = self.name_template.format(i=shard)
        parsed = self.store._header(self.store.weight_map[name])
        header, data_start = parsed if isinstance(parsed, tuple) else (parsed, 0)
        entry = header[name]
        return data_start + int(entry["data_offsets"][0])

    def _read_rows(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).tolist()
        out = torch.empty((len(flat), self.embedding_dim), dtype=self.dtype)
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for pos, row in enumerate(flat):
            row = int(row)
            shard, local = divmod(row, self.rows_per_shard)
            by_shard.setdefault(shard, []).append((pos, local))
        row_bytes = self.embedding_dim * 2
        with self._lock:
            for shard, wanted in by_shard.items():
                base = self._shard_layout(shard)
                handle = self._shard_file(shard)
                for pos, local in wanted:
                    handle.seek(base + local * row_bytes)
                    raw = handle.read(row_bytes)
                    if len(raw) != row_bytes:
                        raise ValueError(f"PLE row {local} of shard {shard} is truncated")
                    out[pos] = torch.frombuffer(bytearray(raw), dtype=self.dtype)
        return out.view(*ids.shape, self.embedding_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        moved = ids.to("cpu") if ids.device.type != "cpu" else ids
        rows = self._read_rows(moved)
        return rows.to(ids.device) if rows.device != ids.device else rows

    def close(self) -> None:
        with self._lock:
            for handle in self._handles.values():
                try:
                    handle.close()
                except Exception:
                    pass
            self._handles.clear()
