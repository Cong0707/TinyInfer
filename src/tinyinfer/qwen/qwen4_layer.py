"""Qwen4 as an engine model: layer wrapper + per-layer lifecycle.

The engine moves layers between CPU and GPU and asks each for its weight paths. This
file provides exactly that contract for Qwen4, and nothing else: every arithmetic detail
stays in the reference implementation (transformers.models.qwen4_moe), and every storage
detail stays in the engine (streaming ring, expert slots, KV ownership).
"""
from __future__ import annotations

import threading
from typing import Any

import torch


class Qwen4Layer:
    """One Qwen4 decoder layer behind the engine streaming contract."""

    def __init__(self, module, store, layer_id: int, prefix: str, kind: str = "", expert_runner=None):
        self.module = module
        self.store = store
        self.layer_id = int(layer_id)
        self.prefix = prefix
        # "linear_attention" (GatedDeltaNet) or "indexed_attention" (compressed full
        # attention). Which mask and which submodule apply is decided by this alone.
        self.kind = kind
        self.expert_runner = expert_runner
        self.device = "cpu"
        self._cpu_refs = None
        self._stream_flat = None
        self._flat_offsets = None
        self._loaded = False
        self._last_ids: list[int] = []
        self._graph_lo = 0

    # -- engine contract ---------------------------------------------------
    def _weight_paths(self):
        """(owner, attr, tensor) for every tensor the engine must stream.

        The routed experts and the PLE tables are excluded on purpose: they are supplied
        per token by the engine (slots) and per row (n-gram rows), not streamed as layer
        weights. Streaming them here would move 60GB and 38GB per token.
        """
        out = []
        for short, full in self._short_names().items():
            parent_name, _, leaf = short.rpartition(".")
            try:
                parent = self.module.get_submodule(parent_name) if parent_name else self.module
            except AttributeError:
                continue
            target = getattr(parent, leaf, None)
            if isinstance(target, torch.Tensor):
                out.append((parent, leaf, target))
        return out

    def _short_names(self) -> dict[str, str]:
        names = {}
        for name in self.store.weight_map:
            if not name.startswith(self.prefix):
                continue
            if "mlp.experts." in name:
                continue                      # served by the slot pool
            if "ngram_embedding" in name:
                continue                      # served by RowTableEmbedding
            names[name[len(self.prefix):]] = name
        return names

    def last_routing(self) -> list[int] | None:
        """The experts this layer routed to on its last step, or None."""
        runner = getattr(self, "expert_runner", None)
        return getattr(runner, "last_ids", None) if runner is not None else None

    def weight_bytes(self) -> list[int]:
        """Checkpoint byte size of each streamed tensor, in _short_names() order."""
        return [self.store.tensor_nbytes(full) for full in self._short_names().values()]

    def materialize(self, device: str = "cpu") -> None:
        """Read this layer tensors out of the checkpoint, onto the given device.

        A layer that may be streamed keeps its host tensors: the engine packs them into the
        weight ring and copies them to the card per turn. A layer that is always resident
        reads straight to the card and keeps no host copy, because on this class of machine
        a spare 88MB per layer is the difference between the host pool fitting or not.
        """
        if self._loaded and device == self.device:
            return
        # NOTE: self.device starts as "cpu" while the skeleton is still on the META
        # device, so "same device" alone is not "ready": _loaded is the real gate.
        import torch.nn as nn

        own = dict(self.module.named_parameters())
        own.update(self.module.named_buffers())
        # Slices this layer took out of the planned host pool. They must be returned when
        # the layer is packed into the streaming slab; the offset lives on the tensor the
        # reader returned, which is why it is recorded HERE and not looked up later (the
        # attribute does not survive being re-registered as a Parameter).
        self._pool_slices = []
        pool = getattr(self.store, "build_pool", None)
        # The planned host pool is for weights that must LIVE on the host. A tensor on its
        # way to the card is a transient, so it does not take pool room.
        if device != "cpu":
            self.store.build_pool = None
        try:
            for short, full in self._short_names().items():
                target = own.get(short)
                if target is None:
                    continue
                tensor = self.store.get(full)
                _off = getattr(tensor, "_tiny_pool_off", -1)
                if _off is not None and _off >= 0:
                    self._pool_slices.append((int(_off), int(tensor._tiny_pool_len)))
                # Load at the checkpoint dtype (fp32 for norms/A_log/dt_bias/conv1d, bf16
                # for projections). Casting to the skeleton dtype turned the reference
                # layers' .float() calls into real conversions every step.
                if device != "cpu":
                    # Load straight onto the card: the tensor is a transient, and a host
                    # copy per layer is 88MB the host pool cannot spare.
                    tensor = tensor.to(device, non_blocking=True)
                parent_name, _, leaf = short.rpartition(".")
                parent = self.module.get_submodule(parent_name) if parent_name else self.module
                cur = getattr(parent, leaf, None)
                if isinstance(cur, nn.Parameter):
                    # The skeleton lives on the meta device, so cur.data = tensor is
                    # rejected (meta and cuda are different tensor types). Registering a
                    # NEW parameter is what replaces it.
                    setattr(parent, leaf, nn.Parameter(tensor, requires_grad=False))
                else:
                    setattr(parent, leaf, tensor)
        finally:
            self.store.build_pool = pool
        self._loaded = True
        self.device = device

    def to(self, device: str):
        """Move between host and card without re-reading the checkpoint when possible."""
        if device == self.device and self._loaded:
            return self
        if device == "cpu" and self._cpu_refs is not None:
            for owner, name, _t in self._weight_paths():
                ref = self._cpu_refs.get((id(owner), name))
                if ref is not None:
                    from ..deepseek.model import set_weight

                    set_weight(owner, name, ref)
            self.device = "cpu"
            return self
        if self._cpu_refs is None and self._loaded and device != "cpu":
            # Move what is already in host memory; keep the host copy so a streamed layer
            # can go back without another disk read.
            refs = {}
            for owner, name, tensor in self._weight_paths():
                refs[(id(owner), name)] = tensor
            self._cpu_refs = refs
            from ..deepseek.model import set_weight

            for owner, name, tensor in self._weight_paths():
                set_weight(owner, name, tensor.to(device, non_blocking=True))
            self.device = device
            return self
        self.materialize(device)
        return self

    def materialize_into(self, slab, offsets) -> None:
        """Read this layer straight into the streaming slab.

        Reading into a temporary and then copying into the slab holds two copies of the
        layer at once; on a machine whose host pool is sized to the planned bytes that
        transient is what runs the pool out mid-stream. One tensor of transient memory is
        enough instead.
        """
        import torch.nn as nn

        from ..deepseek.model import set_weight

        own = dict(self.module.named_parameters())
        own.update(self.module.named_buffers())
        names = self._short_names()
        pool = getattr(self.store, "build_pool", None)
        self.store.build_pool = None
        refs = {}
        try:
            for (owner_short, full), (offset, size) in zip(names.items(), offsets):
                short = owner_short
                target = own.get(short)
                if target is None:
                    continue
                tensor = self.store.get(full)
                # Keep the checkpoint dtype: norms/A_log/dt_bias/conv1d are fp32 there,
                # and the reference layers call .float() on them. Casting to the bf16
                # skeleton dtype turned every one of those calls into a real conversion.
                if int(tensor.numel()) * tensor.element_size() != int(size):
                    raise RuntimeError(
                        f"layer {self.layer_id}: {short} is {tensor.numel() * tensor.element_size()} "
                        f"bytes but the ring reserved {size}")
                view = slab[offset:offset + size].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor)
                parent_name, _, leaf = short.rpartition(".")
                parent = self.module.get_submodule(parent_name) if parent_name else self.module
                if isinstance(getattr(parent, leaf, None), nn.Parameter):
                    # A new Parameter replaces the meta one; set_weight would try to give
                    # the meta parameter .data, which the driver refuses across devices.
                    setattr(parent, leaf, nn.Parameter(view, requires_grad=False))
                else:
                    setattr(parent, leaf, view)
                refs[(id(parent), leaf)] = view
        finally:
            self.store.build_pool = pool
        self._cpu_refs = refs
        self._loaded = True
        self.device = "cpu"

    def bind_experts(self, store, topk: int = 0) -> None:
        """Route this layer's MoE through the engine expert supply.

        The reference module keeps every expert in one packed parameter and indexes it. The
        engine's slots hold exactly one expert's bytes, so the module's expert submodule is
        replaced by the runner of the same arithmetic. Everything else about the layer
        (router, shared expert, shared-expert gate) stays the reference implementation.
        """
        if store is None:
            raise RuntimeError("qwen4 experts need the engine expert store")
        manager = getattr(store, "_tier_mgr", None)
        if manager is None:
            raise RuntimeError("qwen4 experts need the engine tier manager")
        from .qwen4_experts import PackedExpertRunner

        mlp = getattr(self.module, "mlp", None)
        experts = getattr(mlp, "experts", None)
        if mlp is None or experts is None:
            raise RuntimeError(f"layer {self.layer_id}: reference module has no mlp.experts")
        self.expert_runner = PackedExpertRunner(
            self.layer_id, manager,
            act_fn=experts.act_fn,
            num_experts=int(experts.num_experts),
            hidden_dim=int(experts.hidden_dim),
            intermediate_dim=int(experts.intermediate_dim))
        self.module.mlp.experts = self.expert_runner
        # The packed parameters are now unreachable: their bytes come from the slots.
        object.__setattr__(experts, "gate_up_proj",
                           torch.nn.Parameter(torch.empty(0), requires_grad=False))
        object.__setattr__(experts, "down_proj",
                           torch.nn.Parameter(torch.empty(0), requires_grad=False))

    def engine_step(self, x: torch.Tensor, start_pos: int, pre_mix: torch.Tensor,
                    positions=None, context=None):
        """One layer, driven by the engine loop.

        The engine carries hidden state as [b, s, hc, dim]; Qwen4 reference carries it as
        [b, s, hc*dim]. The two are the same bytes with a different view, so the conversion
        is a reshape and nothing else.
        """
        if not self._loaded:
            self.materialize()
        b, s = x.shape[0], x.shape[1]
        flat = x.reshape(b, s, -1) if x.dim() == 4 else x
        ctx = context or {}
        kind = self.kind
        mask = ctx["mask_for"](self.layer_id, flat) if "mask_for" in ctx else None
        out = self.module(
            hidden_states=flat,
            position_embeddings=ctx.get("position_embeddings"),
            attention_mask=mask if kind == "indexed_attention" else None,
            conv_mask=mask if kind != "indexed_attention" else None,
            cache=ctx.get("cache"),
            ple_input_ids=ctx.get("ple_input_ids"),
        )
        return out.view(b, s, -1), pre_mix
