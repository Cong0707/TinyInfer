"""Qwen4 routed-expert arithmetic, driven by the engine expert supply.

The checkpoint packs all experts of a layer into two tensors; the engine supplies one
expert's bytes per slot. This module is the arithmetic half.

The loop shape matters as much as the maths. The reference implementation finds the
tokens for each expert with torch.where, which forces one device synchronisation per
expert per layer (measured: 360 nonzero + 386 where calls per decode step, 100ms+ of CPU
time). Routing is 8 integers per token, so it is cheaper to bring THOSE to the host once
and group them there; the kernels then see plain index_select / index_add.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class PackedExpertRunner(torch.nn.Module):
    """Runs one layer routed experts from the engine expert supply."""

    def __init__(self, layer_id: int, tier, *, act_fn, num_experts: int,
                 hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.layer_id = int(layer_id)
        self.tier = tier
        self.act_fn = act_fn
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.last_ids: list[int] = []
        self._tok_buf: dict[tuple, torch.Tensor] = {}

    def _index_buffer(self, key: tuple, values: list[int], device) -> torch.Tensor:
        """A reusable int64 index tensor for this (length) on this device."""
        buf = self._tok_buf.get(key)
        if buf is None or buf.device != device or buf.numel() != len(values):
            buf = torch.empty(len(values), dtype=torch.long, device=device)
            self._tok_buf[key] = buf
        buf.copy_(torch.tensor(values, dtype=torch.long))
        return buf

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(hidden_states)
        # One host read of the routing, then grouping on the host. The tensors are tiny
        # (tokens x top-k), so this is one sync where the reference loop needs one per
        # expert.
        rows = top_k_index.detach().to("cpu", non_blocking=False).tolist()
        weights = top_k_weights.detach().to("cpu", non_blocking=False).tolist()
        groups: dict[int, list[tuple[int, int]]] = {}
        for token, chosen in enumerate(rows):
            per_token = weights[token]
            for slot, expert in enumerate(chosen):
                expert = int(expert)
                if expert >= self.num_experts:
                    continue
                groups.setdefault(expert, []).append((token, slot, per_token[slot]))
        if not groups:
            return final
        experts = sorted(groups)
        self.last_ids = experts
        mgr = self.tier
        if mgr is None:
            raise RuntimeError("qwen4 routed experts require an expert tier manager")
        mgr.need(self.layer_id, experts)
        mgr.commit(self.layer_id)
        lease = mgr.ready(self.layer_id, experts)
        try:
            views = mgr.views(self.layer_id, experts)
            device = hidden_states.device
            dtype = hidden_states.dtype
            for expert in experts:
                entries = groups[expert]
                tokens = self._index_buffer((expert, len(entries)),
                                            [t for t, _s, _w in entries], device)
                hs = hidden_states.index_select(0, tokens)
                pair = views[expert]
                gate, up = F.linear(hs, pair["gate_up"]).chunk(2, dim=-1)
                current = self.act_fn(gate) * up
                current = F.linear(current, pair["down"])
                scale = torch.tensor([w for _t, _s, w in entries],
                                     dtype=dtype, device=device)
                current = current * scale.unsqueeze(-1)
                final.index_add_(0, tokens, current.to(dtype))
        finally:
            mgr.release(self.layer_id, lease)
        return final
