"""Qwen4 as an engine model: skeleton, per-layer lifecycle, step plumbing.

The engine owns streaming, residency, the weight ring, expert slots and KV ownership.
This module owns only what is Qwen4-specific: what the checkpoint calls its tensors, the
meta skeleton that lets 113GB exist without bytes, the router-to-slot bridge, the PLE
row tables, and the step arguments (position embeddings, masks).
"""
from __future__ import annotations

import json
import threading

import torch

from .qwen4_layer import Qwen4Layer
from .qwen4_tables import RowTableEmbedding


class Qwen4Model:
    """A Qwen4 checkpoint behind the engine model contract."""

    family = "qwen4_moe"
    embed_key = "model.language_model.embed_tokens.weight"
    norm_key = "model.language_model.embed_tokens.weight"   # no final norm in Qwen4
    head_key = "lm_head.weight"

    def __init__(self, store, cfg: dict):
        self.store = store
        self.cfg = cfg
        self.kinds = list(cfg.get("layer_types") or [])
        self._layers: dict[int, Qwen4Layer] = {}
        self._built = None
        self._cache = None
        self._lock = threading.Lock()
        self._resident_layers = 0
        self._order: list[int] = []
        self._ple_tables: dict[int, RowTableEmbedding] = {}

    @classmethod
    def open(cls, model_dir) -> "Qwen4Model":
        from ..weights import ShardStore

        store = ShardStore(model_dir)
        raw = json.loads((store.model_dir / "config.json").read_text(encoding="utf-8"))
        return cls(store, raw.get("text_config", raw))

    def load_config(self):
        from ..config import TinyConfig

        return TinyConfig.from_hf(self.store.model_dir)

    @property
    def n_layers(self) -> int:
        return int(self.cfg["num_hidden_layers"])

    def capacity(self):
        """State the capacity of this deployment: the whole machine, asked once."""
        from ..capacity import Capacity, DeviceCapacity
        from ..resources import detect

        hw = detect()
        # FREE capacity, not the physical total: the desktop and the CUDA context already
        # own the difference, and a plan that ignores them fails at the first allocation.
        devices = tuple(DeviceCapacity(index=c.index, name=c.name,
                                       vram_bytes=int(c.free_gb * (1 << 30)))
                        for c in (hw.cards or ()))
        # The budget is the physical size of those cards: "this adapter accepts the whole
        # machine" means the whole machine, not whatever is free at this instant.
        total = sum(d.vram_bytes for d in devices) if devices else int(hw.vram_gb * (1 << 30))
        return Capacity(vram_bytes=total,
                        ram_bytes=int(hw.ram_avail_gb * (1 << 30)),
                        devices=devices)

    def expert_tensor_specs(self) -> list[dict]:
        """Qwen4 packs every expert of a layer into two tensors indexed by the first axis."""
        base = "model.language_model.layers.{layer}.mlp.experts."
        return [
            {"name": base + "gate_up_proj", "count": int(self.cfg["num_experts"]),
             "short": "gate_up"},
            {"name": base + "down_proj", "count": int(self.cfg["num_experts"]),
             "short": "down"},
        ]

    # -- skeleton ----------------------------------------------------------
    def _load_hf_config(self):
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(str(self.store.model_dir), trust_remote_code=True)

    def _skeleton(self):
        if self._built is not None:
            return self._built
        with self._lock:
            if self._built is not None:
                return self._built
            from transformers import Qwen4MoeForConditionalGeneration

            cfg = self._load_hf_config()
            # Keep each parameter at the dtype the skeleton gave it (fp32 on the meta
            # device) instead of forcing the checkpoint dtype onto everything. The
            # checkpoint is MIXED precision: norms, A_log, dt_bias and conv1d are fp32
            # while the projections are bf16, and the reference layers call .float() on
            # the fp32 ones. Forcing bf16 here made every one of those .float() calls a
            # real conversion -- measured 789 dtype conversions per decode step -- and it
            # also changed the arithmetic, because those tensors are fp32 in the
            # checkpoint itself. The real dtype is applied when a tensor is loaded.
            with torch.device("meta"):
                model = Qwen4MoeForConditionalGeneration._from_config(cfg)
            model.eval()
            self._built = model
            return model

    # -- per-layer lifecycle ------------------------------------------------
    def build_layer(self, layer_id: int) -> Qwen4Layer:
        layer = self._layers.get(layer_id)
        if layer is None:
            module = self._skeleton().model.language_model.layers[layer_id]
            prefix = f"model.language_model.layers.{layer_id}."
            # The reference module owns the classification: config.json says
            # "full_attention" while the module normalises it to "indexed_attention",
            # and guessing here silently sent a None mask into the indexer.
            kind = str(getattr(module, "layer_type", ""))
            if not kind:
                raise RuntimeError(f"layer {layer_id}: reference module has no layer_type")
            layer = Qwen4Layer(module, self.store, layer_id, prefix, kind)
            self._install_row_tables(module, layer_id)
            self._layers[layer_id] = layer
        if layer_id in self._order:
            self._order.remove(layer_id)
        self._order.append(layer_id)
        return layer

    def _install_row_tables(self, module, layer_id: int) -> None:
        """Replace the PLE n-gram embedding with a row reader (38GB stays on disk)."""
        ple = getattr(module, "ple", None)
        if ple is None:
            return
        embedding = getattr(getattr(ple, "ple_embedding", None), "ngram_embedding", None)
        if embedding is None or not hasattr(embedding, "num_embeddings"):
            return
        shards = [n for n in self.store.weight_map
                  if f"layers.{layer_id}.ple.ple_embedding.ngram_embedding.shard_" in n]
        if not shards:
            return
        name = f"model.language_model.layers.{layer_id}.ple.ple_embedding.ngram_embedding.shard_{{i}}.weight"
        parsed = self.store._header(self.store.weight_map[name.format(i=0)])
        header = parsed[0] if isinstance(parsed, tuple) else parsed
        entry = header[name.format(i=0)]
        rows_per_shard = int(entry["shape"][0])
        dim = int(entry["shape"][1])
        table = RowTableEmbedding(self.store, name, len(shards), rows_per_shard, dim,
                                  torch.bfloat16)
        ple.ple_embedding.ngram_embedding = table
        self._ple_tables[layer_id] = table

    def set_ram_budget(self, gb: float, per_layer_gb: float) -> None:
        if per_layer_gb <= 0:
            self._resident_layers = 0
            return
        self._resident_layers = max(1, int(gb / per_layer_gb))

    def per_layer_bytes(self) -> int:
        total = 0
        headers = {}
        for name in self.store.weight_map:
            parts = name.split(".")
            if "layers" not in parts:
                continue
            if "ngram_embedding" in name or "mlp.experts." in name:
                continue
            shard = self.store.weight_map[name]
            h = headers.get(shard)
            if h is None:
                parsed = self.store._header(shard)
                h = headers[shard] = parsed[0] if isinstance(parsed, tuple) else parsed
            entry = h.get(name)
            if entry is not None:
                total += entry["data_offsets"][1] - entry["data_offsets"][0]
        return total // max(1, self.n_layers)

    # -- step plumbing ------------------------------------------------------
    def make_kv(self, capacity: int):
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=self._load_hf_config().get_text_config(decoder=True))

    def position_embeddings(self, hidden, position):
        rotary = self._skeleton().model.language_model.rotary_emb
        if getattr(rotary, "inv_freq", None) is None or rotary.inv_freq.device.type == "meta":
            self._materialise_rope(rotary)
        flat = position.view(1, -1) if position.dim() != 3 else position[0].view(1, -1)
        axes = flat.expand(3, -1, -1)
        return rotary(hidden, axes)

    @staticmethod
    def text_positions(position):
        return position[0] if position.dim() == 3 else position.view(1, -1)

    def attention_mask(self, hidden, position, cache=None, layer_id: int = 0):
        from transformers.masking_utils import (create_compression_mask,
                                                create_recurrent_attention_mask)

        model = self._skeleton().model.language_model
        cfg = model.config
        kind = self._layer_kind(layer_id)
        if kind == "indexed_attention":
            return create_compression_mask(config=cfg, inputs_embeds=hidden,
                                           attention_mask=None, cache=cache,
                                           position_ids=position)
        return create_recurrent_attention_mask(config=cfg, inputs_embeds=hidden,
                                               attention_mask=None, cache=cache,
                                               position_ids=position)

    def _materialise_rope(self, rotary) -> None:
        import torch.nn as nn

        cfg = self._load_hf_config().get_text_config()
        inv_freq, scaling = rotary.compute_default_rope_parameters(cfg)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rotary.inv_freq = nn.Buffer(inv_freq.to(device=device, dtype=torch.float32),
                                    persistent=False)
        rotary.original_inv_freq = nn.Buffer(inv_freq.clone().to(device), persistent=False)
        rotary.attention_scaling = float(scaling)

    def step_context(self, *, ids, start_pos: int, hidden, cache=None, layer_seq=None):
        """Everything a step needs besides the hidden state.

        Qwen4 uses m-RoPE (three axes), a compression mask for indexed attention and a
        recurrent mask for the GDN layers, plus the PLE input ids. Every one of them is
        built by the reference code, so an architecture change is picked up by upgrading
        transformers instead of by editing this engine.

        The masks are built per LAYER, not per step: which mask applies is a property of
        the layer kind, and the compression mask needs the layer index to size itself
        against that layer cache.
        """
        if cache is None:
            cache = self._cache
            if cache is None:
                cache = self._cache = self.make_kv(0)
        b, s = hidden.shape[0], hidden.shape[1]
        position = torch.arange(start_pos, start_pos + s, device=hidden.device).view(1, -1)
        position = position.expand(b, -1)
        pe = self.position_embeddings(hidden, position)
        ple_ids = ids if ids.shape[-1] == s else ids[:, -s:]

        def mask_for(layer_id: int, hidden_states):
            return self.attention_mask(hidden_states, position, cache=cache,
                                       layer_id=layer_id)

        return {
            "position_embeddings": pe,
            "position": position,
            "cache": cache,
            "ple_input_ids": ple_ids,
            "mask_for": mask_for,
        }
    def _layer_kind(self, layer_id: int) -> str:
        module = self._skeleton().model.language_model.layers[layer_id]
        kind = str(getattr(module, "layer_type", ""))
        if not kind:
            raise RuntimeError(f"layer {layer_id}: reference module has no layer_type")
        return kind

    def _first_recurrent_layer(self) -> int:
        for i, kind in enumerate(self.kinds):
            if kind != "indexed_attention":
                return i
        raise RuntimeError("qwen4: no recurrent layer type in layer_types")

    def collapse_hidden(self, hidden):
        """Adapter hook: the model-level collapse, without the engine's HC pre-mix."""
        b, s = hidden.shape[0], hidden.shape[1]
        return self.collapse(hidden.reshape(b, s, -1))

    def collapse(self, hidden):
        """Qwen4 collapse: the model-level hyper-connection mixer."""
        mixer = self._skeleton().model.language_model.hyper_connection_mixer
        if not hasattr(mixer, "_tiny_materialised"):
            for name in ("hc_norm.weight", "input_mix_weight_down.weight",
                         "input_mix_weight_up.weight"):
                full = f"model.language_model.hyper_connection_mixer.{name}"
                tensor = self.store.get(full)
                parent_name, _, leaf = name.rpartition(".")
                parent = mixer.get_submodule(parent_name) if parent_name else mixer
                if isinstance(getattr(parent, leaf, None), torch.nn.Parameter):
                    setattr(parent, leaf, torch.nn.Parameter(tensor, requires_grad=False))
                else:
                    setattr(parent, leaf, tensor)
            mixer._tiny_materialised = True
        dev = hidden.device
        weight_dev = next(mixer.parameters()).device
        if weight_dev != dev:
            mixer.to(dev)
        return mixer(hidden)
