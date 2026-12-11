"""Qwen4 model and layer adapters for GGUF-backed weights."""
from __future__ import annotations

import json

import torch

from .gguf_quant import QUANT_FORMATS, lookup, linear as quant_linear
from .gguf_store import GGUFStore
from .qwen.qwen4_layer import Qwen4Layer
from .qwen.qwen4_model import Qwen4Model


class GGUFLinear(torch.nn.Module):
    def __init__(self, source: torch.nn.Linear, qtype: str | None, nbytes: int,
                 dtype: torch.dtype = torch.uint8, *, before=None, after=None):
        super().__init__()
        self.in_features = int(source.in_features)
        self.out_features = int(source.out_features)
        self.qtype = qtype
        self.weight = None
        self.before, self.after = before, after
        width = int(nbytes) // (self.out_features * torch.empty((), dtype=dtype).element_size())
        self.register_buffer("packed_weight", torch.empty(
            (self.out_features, width), dtype=dtype, device="meta"))
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = source.bias

    def forward(self, x):
        if self.before is not None:
            x = self.before(x)
        if self.qtype is None:
            out = torch.nn.functional.linear(x.to(self.packed_weight.dtype), self.packed_weight, self.bias).to(x.dtype)
        else:
            out = quant_linear(x, self.packed_weight, self.qtype,
                               n_values=self.in_features, bias=self.bias)
        return self.after(out) if self.after is not None else out


class GGUFQwen4Layer(Qwen4Layer):
    def __init__(self, module, store, layer_id, prefix, kind, entries=None):
        super().__init__(module, store, layer_id, prefix, kind)
        self._gguf_entries = self._make_entries() if entries is None else entries

    def _make_entries(self):
        entries = []
        for full in self.store.weight_map:
            if not full.startswith(self.prefix) or "mlp.experts." in full or "ngram_embedding" in full:
                continue
            short = full[len(self.prefix):]
            parent_name, _, leaf = short.rpartition(".")
            try:
                owner = self.module.get_submodule(parent_name) if parent_name else self.module
            except AttributeError:
                continue
            target_name = leaf
            if leaf == "weight" and isinstance(owner, GGUFLinear):
                target_name = "packed_weight"
            tensor = getattr(owner, target_name, None)
            if isinstance(tensor, torch.Tensor):
                entries.append((full, owner, target_name, None, None, tensor.shape))
        return entries

    def _weight_paths(self):
        return [(owner, attr, getattr(owner, attr)) for _, owner, attr, *_ in self._gguf_entries]

    def _entry_bytes(self, name, rows):
        nbytes = self.store.tensor_nbytes(name)
        return nbytes if rows is None else nbytes // self.store.tensor_info(name).shape[0] * rows[1]

    def weight_bytes(self):
        return [self._entry_bytes(name, rows) for name, _, _, rows, _, _ in self._gguf_entries]

    @staticmethod
    def _assign(owner, name, value):
        import torch.nn as nn
        cur = getattr(owner, name, None)
        if isinstance(cur, nn.Parameter):
            setattr(owner, name, nn.Parameter(value, requires_grad=False))
        else:
            setattr(owner, name, value)

    def materialize(self, device: str = "cpu") -> None:
        if self._loaded and device == self.device:
            return
        for full, owner, attr, rows, transform, shape in self._gguf_entries:
            tensor = self.store.get(full) if rows is None else self.store.get_rows(full, *rows)
            if transform is not None:
                tensor = transform(tensor)
            tensor = tensor.view(shape if rows is not None or transform is not None else tensor.shape)
            if device != "cpu":
                tensor = tensor.to(device, non_blocking=True)
            self._assign(owner, attr, tensor)
        self._loaded = True
        self.device = device

    def to(self, device: str):
        super().to(device)
        self._sync_auxiliary_buffers(device)
        return self

    def _sync_auxiliary_buffers(self, device):
        # PLE's hash constants are small metadata buffers, outside the packed layer slab.
        ple = getattr(self.module, "ple", None)
        if ple is not None:
            embedding = ple.ple_embedding
            for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                value = getattr(embedding, name)
                if value.device.type != "meta":
                    setattr(embedding, name, value.to(device))

    def engine_step(self, x, *args, **kwargs):
        self._sync_auxiliary_buffers(x.device)
        return super().engine_step(x, *args, **kwargs)

    def _read_into(self, name, raw):
        self.store.read_into(name, raw)
        return self.store.tensor_view(name, raw)

    def materialize_into(self, slab, offsets) -> None:
        if len(offsets) != len(self._gguf_entries):
            raise RuntimeError(f"layer {self.layer_id}: GGUF ring layout mismatch")
        refs = {}
        for (full, owner, attr, rows, transform, shape), (offset, size) in zip(self._gguf_entries, offsets):
            if self._entry_bytes(full, rows) != size:
                raise RuntimeError(f"layer {self.layer_id}: {full} ring size mismatch")
            raw = slab[offset:offset + size]
            view = self._read_into(full, raw) if rows is None else self.store.get_rows(full, *rows, destination=raw)
            if transform is not None:
                view.copy_(transform(view).view_as(view))
            view = view.view(shape if rows is not None or transform is not None else view.shape)
            self._assign(owner, attr, view)
            refs[(id(owner), attr)] = view
        self._cpu_refs = refs
        self._loaded = True
        self.device = "cpu"


class GGUFQwen4Model(Qwen4Model):
    @classmethod
    def open(cls, source, *, store=None):
        store = store or GGUFStore(source)
        raw = store.metadata.get("tinyinfer.hf_config")
        if raw is None:
            raise ValueError("Qwen4 GGUF requires tinyinfer.hf_config metadata")
        cfg = json.loads(raw) if isinstance(raw, str) else raw
        model = cls(store, cfg.get("text_config", cfg))
        model.raw_config = cfg
        return model

    def load_config(self):
        from .config import TinyConfig
        return TinyConfig._from_hf_qwen4(self.raw_config, self.raw_config.get("text_config", self.raw_config))

    def _load_hf_config(self):
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
        return Qwen4MoeConfig.from_dict(self.raw_config)

    def runtime_state_bytes(self):
        prefix = "model.language_model.hyper_connection_mixer."
        return sum(self.store.tensor_nbytes(name) for name in self.store.weight_map
                   if name.startswith(prefix))

    def load_tokenizer(self):
        from transformers import AutoTokenizer

        directory = self.store.model_dir
        compat = directory / "tokenizer-compat"
        if compat.is_dir():
            return AutoTokenizer.from_pretrained(compat, local_files_only=True)
        if "tokenizer.ggml.tokens" in self.store.metadata:
            from .gguf_tokenizer import from_metadata
            return from_metadata(self.store.metadata)
        return AutoTokenizer.from_pretrained(directory, trust_remote_code=True, local_files_only=True)

    def validate_formats(self, names):
        out = []
        for name in names:
            if name is None:
                out.append(None)
                continue
            info = self.store.tensor_info(name)
            if info.qtype in QUANT_FORMATS:
                out.append(info.qtype)
            elif info.qtype in ("F16", "F32", "BF16"):
                out.append(None)
            else:
                raise NotImplementedError(f"{name}: unsupported GGUF projection type {info.qtype}")
        return out

    def embedding(self, weight, ids):
        qtype = self.store.tensor_info(self.embed_key).qtype
        if weight.dtype != torch.uint8:
            return weight[ids]
        return lookup(weight, qtype, self.cfg["hidden_size"], ids, torch.bfloat16)

    def project_head(self, weight, hidden):
        key = self.head_key or self.embed_key
        if weight.dtype != torch.uint8:
            return None
        info = self.store.tensor_info(key)
        return quant_linear(hidden.float(), weight, info.qtype, n_values=info.shape[-1])

    def build_layer(self, layer_id: int):
        layer = self._layers.get(layer_id)
        if layer is not None:
            return layer
        module = self._skeleton().model.language_model.layers[layer_id]
        prefix = f"model.language_model.layers.{layer_id}."
        kind = str(getattr(module, "layer_type", ""))
        if not kind:
            raise RuntimeError(f"layer {layer_id}: reference module has no layer_type")
        from torch import nn
        for full in list(self.store.weight_map):
            if not full.startswith(prefix) or not full.endswith(".weight"):
                continue
            if "mlp.experts." in full or "ngram_embedding" in full:
                continue
            info = self.store.tensor_info(full)
            if self.validate_formats((full,))[0] is None:
                continue
            short = full[len(prefix):]
            parent_name, _, leaf = short.rpartition(".")
            if leaf != "weight":
                continue
            linear = module.get_submodule(parent_name) if parent_name else module
            if leaf != "weight" or not isinstance(linear, nn.Linear):
                raise TypeError(f"quantized GGUF tensor {full} is not an nn.Linear weight")
            owner_path, _, child = parent_name.rpartition(".")
            owner = module.get_submodule(owner_path) if owner_path else module
            setattr(owner, child, GGUFLinear(linear, info.qtype, info.nbytes))
        layer = GGUFQwen4Layer(module, self.store, layer_id, prefix, kind)
        self._install_row_tables(module, layer_id)
        self._layers[layer_id] = layer
        if layer_id in self._order:
            self._order.remove(layer_id)
        self._order.append(layer_id)
        return layer


class GGUFQwen4ExpertRunner(torch.nn.Module):
    def __init__(self, layer_id, manager, store, num_experts, hidden_dim, intermediate_dim, act_fn, qtypes):
        super().__init__()
        self.layer_id = int(layer_id)
        self.tier = manager
        self.store = store
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        self.last_ids = []
        self.qtypes = qtypes
        self._packed_silu = all(qtypes.values()) and act_fn.__class__.__name__ in ("SiLU", "SiLUActivation")
        self._layout = store.expert_blob(self.layer_id, 0).tensors

    def _decode(self, hidden, indices, weights):
        experts = indices[0].tolist()
        if len(set(experts)) != len(experts) or any(not 0 <= e < self.num_experts for e in experts):
            return None
        from .gguf_triton import expert_decode
        manager = self.tier
        self.last_ids = sorted(experts)
        manager.need(self.layer_id, experts)
        manager.commit(self.layer_id)
        lease = manager.ready(self.layer_id, experts)
        try:
            view = manager.leased_arena(self.layer_id, experts)
            if view is None:
                return None
            arena, positions = view
            if arena.device != hidden.device or arena.dtype != torch.uint8:
                return None
            slot_ids = torch.tensor(positions, dtype=torch.int32, device=hidden.device)
            return expert_decode(hidden.contiguous(), arena, slot_ids, weights,
                                 self._layout, self.qtypes, self.intermediate_dim)
        finally:
            manager.release(self.layer_id, lease)

    def _project(self, x, pair, name):
        weight, qtype = pair[name], self.qtypes[name]
        if qtype is not None:
            width = self.intermediate_dim if name == "down" else self.hidden_dim
            return quant_linear(x, weight, qtype, n_values=width)
        return torch.nn.functional.linear(x.to(weight.dtype), weight).to(x.dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        indices = top_k_index.detach().cpu()
        if self._packed_silu and hidden_states.device.type == "cuda" and hidden_states.shape[0] == 1:
            packed = self._decode(hidden_states, indices, top_k_weights)
            if packed is not None:
                return packed
        rows = indices.tolist()
        groups = {}
        for token, chosen in enumerate(rows):
            for slot, expert in enumerate(chosen):
                if 0 <= expert < self.num_experts:
                    groups.setdefault(expert, []).append((token, slot))
        if not groups:
            return torch.zeros_like(hidden_states)
        experts = sorted(groups)
        self.last_ids = experts
        mgr = self.tier
        mgr.need(self.layer_id, experts)
        mgr.commit(self.layer_id)
        lease = mgr.ready(self.layer_id, experts)
        out = torch.zeros_like(hidden_states)
        try:
            views = mgr.views(self.layer_id, experts)
            for expert in experts:
                entries = groups[expert]
                tokens, routes = zip(*entries)
                ids = torch.tensor(tokens, dtype=torch.long, device=hidden_states.device)
                routes = torch.tensor(routes, dtype=torch.long, device=hidden_states.device)
                hs = hidden_states.index_select(0, ids)
                pair = views[expert]
                if "gate_up" in pair:
                    gate, up = self._project(hs, pair, "gate_up").chunk(2, dim=-1)
                else:
                    gate = self._project(hs, pair, "gate")
                    up = self._project(hs, pair, "up")
                down = self._project(self.act_fn(gate) * up, pair, "down")
                scales = top_k_weights[ids, routes].to(down.dtype)
                out.index_add_(0, ids, down * scales.unsqueeze(-1))
        finally:
            mgr.release(self.layer_id, lease)
        return out
