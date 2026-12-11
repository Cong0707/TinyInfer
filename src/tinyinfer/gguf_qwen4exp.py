"""Qwen4-Exp GGUF tensor layout mapped onto the Qwen4 engine adapter."""
from __future__ import annotations

from functools import partial

import torch
from torch import nn

from .gguf_model import GGUFLinear, GGUFQwen4Layer, GGUFQwen4Model
from .gguf_quant import decode_rows


_COMMON = {
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
    "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
}
_ATTENTION = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.indexer.q_layernorm.weight": "indexer.q_norm.weight",
    "self_attn.indexer.k_layernorm.weight": "indexer.k_norm.weight",
}
_PLE = {
    "ple.key_proj.weight": "ple_key.weight",
    "ple.value_proj.weight": "ple_value.weight",
    "ple.norm_key.weight": "ple_norm_key.weight",
    "ple.norm_query.weight": "ple_norm_query.weight",
    "ple.norm_conv.weight": "ple_norm_conv.weight",
    "ple.conv1d.weight": "ple_conv1d.weight",
}


def _hf_config(store):
    md = store.metadata
    def value(name):
        return md["qwen4exp." + name]

    n_layers = int(value("block_count")) - int(md.get("qwen4exp.nextn_predict_layers", 0))
    hidden = int(value("embedding_length"))
    head_dim = int(value("attention.key_length"))
    ratios = {int(r) for r in value("attention.compress_ratios")[:n_layers] if r}
    if len(ratios) != 1:
        raise ValueError(f"Qwen4-Exp expects one positive indexer compression ratio, got {ratios}")
    text = {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": n_layers,
        "layer_types": ["linear_attention" if r else "indexed_attention"
                        for r in value("attention.recurrent_layers")[:n_layers]],
        "hidden_size": hidden,
        "vocab_size": store.tensor_info("token_embd.weight").shape[0],
        "num_attention_heads": value("attention.head_count"),
        "num_key_value_heads": value("attention.head_count_kv"),
        "head_dim": head_dim,
        "max_position_embeddings": value("context_length"),
        "rms_norm_eps": value("attention.layer_norm_rms_epsilon"),
        "num_experts": value("expert_count"),
        "num_experts_per_tok": value("expert_used_count"),
        "moe_intermediate_size": value("expert_feed_forward_length"),
        "shared_expert_intermediate_size": value("expert_shared_feed_forward_length"),
        "linear_conv_kernel_dim": value("ssm.conv_kernel"),
        "linear_key_head_dim": value("ssm.state_size"),
        "linear_num_value_heads": value("ssm.time_step_rank"),
        "linear_num_key_heads": value("ssm.group_count"),
        "linear_value_head_dim": value("ssm.inner_size") // value("ssm.time_step_rank"),
        "hc_count": value("hyper_connection.count"),
        "hc_lowrank": value("hyper_connection.low_rank"),
        "indexer_n_heads": value("attention.indexer.head_count"),
        "indexer_kv_heads": 1,
        "indexer_head_dim": value("attention.indexer.key_length"),
        "indexer_budget": value("attention.indexer.top_k"),
        "indexer_compress_ratio": ratios.pop(),
        "rope_parameters": {
            "rope_type": "default", "mrope_interleaved": True,
            "rope_theta": value("rope.freq_base"),
            "mrope_section": list(value("rope.dimension_sections")[:3]),
            "partial_rotary_factor": value("rope.dimension_count") / head_dim,
        },
        "hidden_act": "silu", "output_gate_type": "sigmoid", "norm_topk_prob": True,
        "dtype": "bfloat16", "tie_word_embeddings": not store.has("output.weight"),
        "eos_token_id": md.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": md.get("tokenizer.ggml.bos_token_id"),
    }
    if len(text["layer_types"]) != n_layers:
        raise ValueError("Qwen4-Exp recurrent layer metadata is incomplete")
    ple_layers = md.get("qwen4exp.ple.layers", [])
    if ple_layers:
        if len(ple_layers) != 1:
            raise ValueError("Qwen4-Exp GGUF stores one set of PLE hash constants")
        vocab_sizes = value("ple.head_vocab_sizes")
        ngram, heads = value("ple.ngram_size"), value("ple.heads_per_ngram")
        text.update(ple_layer_ids=[ple_layers[0] + 1], ngram_size=ngram,
                    heads_per_ngram=heads, ple_conv_kernel_size=value("ple.conv_kernel"),
                    ple_embed_dim=value("embedding_length_per_layer_input") * (ngram - 1) * heads,
                    ngram_vocab_size_base=min(vocab_sizes), split_ngram_parts=1)
    return {"model_type": "qwen4_moe", "text_config": text,
            "tie_word_embeddings": text["tie_word_embeddings"]}


def _centered(weight):
    return weight - 1


def _registered_router_forward(router, x):
    x = x.reshape(-1, router.hidden_dim)
    logits = torch.nn.functional.linear(x.to(router.weight.dtype), router.weight)
    values, indices = torch.topk(logits.softmax(dim=-1, dtype=torch.float32), router.top_k, dim=-1)
    if router.norm_topk_prob:
        values = values / values.sum(dim=-1, keepdim=True)
    return logits, values.to(x.dtype), indices


class _RowTable(nn.Module):
    def __init__(self, store, name, qtype, width):
        super().__init__()
        self.store, self.name, self.qtype, self.width = store, name, qtype, width
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device="meta"), persistent=False)

    def forward(self, ids):
        flat = ids.cpu().reshape(-1)
        unique, reverse = flat.unique(return_inverse=True)
        rows = []
        for row in unique.tolist():
            raw = self.store.get_rows(self.name, row, 1)
            rows.append(decode_rows(raw, self.qtype, self.width) if self.qtype else raw.to(torch.bfloat16))
        if not rows:
            return torch.empty((*ids.shape, self.width), dtype=torch.bfloat16, device=ids.device)
        return torch.cat(rows).index_select(0, reverse).view(*ids.shape, self.width).to(ids.device)


class GGUFQwen4ExpModel(GGUFQwen4Model):
    embed_key = "token_embd.weight"
    norm_key = "output_hc_norm.weight"

    @classmethod
    def open(cls, source, *, store):
        cfg = _hf_config(store)
        model = cls(store, cfg["text_config"])
        model.raw_config = cfg
        model.head_key = "output.weight" if store.has("output.weight") else None
        return model

    def runtime_state_bytes(self):
        return sum(self.store.tensor_nbytes(name) for name in
                   (self.norm_key, "output_hc_down.weight", "output_hc_up.weight"))

    def expert_tensor_specs(self):
        names = {"down": "ffn_down_exps.weight"}
        if self.store.has("blk.0.ffn_gate_up_exps.weight"):
            names["gate_up"] = "ffn_gate_up_exps.weight"
        else:
            names.update(gate="ffn_gate_exps.weight", up="ffn_up_exps.weight")
        return [{"name": "blk.{layer}." + name, "short": short,
                 "count": self.cfg["num_experts"], "layer_count": self.n_layers}
                for short, name in names.items()]

    def _bind(self, module, target, source, *, rows=None, transform=None, before=None, after=None):
        owner_name, _, leaf = target.rpartition(".")
        owner = module.get_submodule(owner_name) if owner_name else module
        info = self.store.tensor_info(source)
        source_shape = info.shape if rows is None else (rows[1], info.shape[1])
        target_shape = tuple(getattr(owner, leaf).shape)
        if torch.Size(source_shape).numel() != torch.Size(target_shape).numel():
            raise ValueError(f"{source} {source_shape} cannot bind {target} {target_shape}")
        if leaf == "weight" and isinstance(owner, nn.Linear):
            if len(source_shape) == 2 and source_shape != target_shape:
                raise ValueError(f"{source} {source_shape} cannot project {target} {target_shape}")
            qtype, = self.validate_formats((source,))
            nbytes = info.nbytes if rows is None else info.nbytes // info.shape[0] * rows[1]
            proj = GGUFLinear(owner, qtype, nbytes, info.dtype, before=before, after=after)
            parent, _, child = owner_name.rpartition(".")
            setattr(module.get_submodule(parent) if parent else module, child, proj)
            return source, proj, "packed_weight", rows, transform, proj.packed_weight.shape
        if info.dtype == torch.uint8:
            raise ValueError(f"{source}: packed weight cannot bind parameter {target}")
        return source, owner, leaf, rows, transform, target_shape

    def _reorder(self, x, head_dim, prefix=0, *, to_tiled=False, axis=-1):
        keys, values = self.cfg["linear_num_key_heads"], self.cfg["linear_num_value_heads"]
        groups = values // keys
        if groups == 1:
            return x
        x = x.movedim(axis, -1)
        first, tail = x[..., :prefix], x[..., prefix:]
        heads = (keys, groups) if to_tiled else (groups, keys)
        tail = tail.unflatten(-1, (*heads, head_dim)).transpose(-3, -2).flatten(-3)
        return (torch.cat((first, tail), dim=-1) if prefix else tail).movedim(-1, axis)

    def build_layer(self, layer_id):
        if layer_id in self._layers:
            return self._layers[layer_id]
        module = self._skeleton().model.language_model.layers[layer_id]
        prefix = f"blk.{layer_id}."
        entries = []

        def bind(target, name, **kwargs):
            entries.append(self._bind(module, target, prefix + name, **kwargs))

        for target, name in _COMMON.items():
            bind(target, name)
        router = module.mlp.gate
        router.forward = partial(_registered_router_forward, router)
        for hf, gguf in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            bind(hf + ".hc_norm.weight", gguf + "_norm.weight", transform=_centered)
            bind(hf + ".input_mix_weight_up.weight", gguf + "_up.weight")
            fused = gguf + "_down_inject.weight"
            if self.store.has(prefix + fused):
                rank, hc = self.cfg["hc_lowrank"], self.cfg["hc_count"]
                bind(hf + ".input_mix_weight_down.weight", fused, rows=(0, rank))
                bind(hf + ".block_inject_weight.weight", fused, rows=(rank, hc))
            else:
                bind(hf + ".input_mix_weight_down.weight", gguf + "_down.weight")
                bind(hf + ".block_inject_weight.weight", gguf + "_inject.weight")

        if module.layer_type == "linear_attention":
            self._bind_recurrent(prefix, bind)
        else:
            for target, name in _ATTENTION.items():
                bind(target, name, transform=_centered if "norm" in name else None)
            indexer = module.self_attn.indexer
            source = indexer.index_qk_proj
            q_width = self.store.tensor_info(prefix + "indexer.q_proj.weight").shape[0]
            indexer.index_q_proj = nn.Linear(source.in_features, q_width, bias=False, device="meta")
            indexer.index_k_proj = nn.Linear(source.in_features, source.out_features - q_width,
                                             bias=False, device="meta")
            indexer.index_qk_proj = _SplitProjection(indexer, "index_q_proj", "index_k_proj")
            bind("self_attn.indexer.index_q_proj.weight", "indexer.q_proj.weight")
            bind("self_attn.indexer.index_k_proj.weight", "indexer.k_proj.weight")

        if module.ple is not None:
            for target, name in _PLE.items():
                transform = _centered if "norm" in name else lambda w: w.reshape(-1, 1, w.shape[-1]) if w.ndim == 2 else w
                bind(target, name, transform=transform if "norm" in name or "conv1d" in name else None)
            self._install_ple(module.ple.ple_embedding)
        layer = GGUFQwen4Layer(module, self.store, layer_id, prefix, module.layer_type, entries)
        self._layers[layer_id] = layer
        self._order.append(layer_id)
        return layer

    def _bind_recurrent(self, prefix, bind):
        value_dim = self.cfg["linear_value_head_dim"]
        n_values = self.cfg["linear_num_value_heads"]
        qk = 2 * self.cfg["linear_num_key_heads"] * self.cfg["linear_key_head_dim"]
        qkv_rows = qk + value_dim * n_values
        row_reorder = partial(self._reorder, head_dim=value_dim, prefix=qk)
        value_reorder = partial(self._reorder, head_dim=value_dim)
        scalar_reorder = partial(self._reorder, head_dim=1)
        if self.store.has(prefix + "attn_qkv_gate.weight"):
            bind("linear_attn.in_proj_qkv.weight", "attn_qkv_gate.weight", rows=(0, qkv_rows), after=row_reorder)
            bind("linear_attn.in_proj_z.weight", "attn_qkv_gate.weight", rows=(qkv_rows, value_dim * n_values), after=value_reorder)
        else:
            bind("linear_attn.in_proj_qkv.weight", "attn_qkv.weight", after=row_reorder)
            bind("linear_attn.in_proj_z.weight", "attn_gate.weight", after=value_reorder)
        if self.store.has(prefix + "ssm_beta_alpha.weight"):
            bind("linear_attn.in_proj_b.weight", "ssm_beta_alpha.weight", rows=(0, n_values), after=scalar_reorder)
            bind("linear_attn.in_proj_a.weight", "ssm_beta_alpha.weight", rows=(n_values, n_values), after=scalar_reorder)
        else:
            bind("linear_attn.in_proj_b.weight", "ssm_beta.weight", after=scalar_reorder)
            bind("linear_attn.in_proj_a.weight", "ssm_alpha.weight", after=scalar_reorder)
        bind("linear_attn.out_proj.weight", "ssm_out.weight",
             before=partial(self._reorder, head_dim=value_dim, to_tiled=True))
        bind("linear_attn.A_log", "ssm_a", transform=lambda w: scalar_reorder(-w).log())
        bind("linear_attn.dt_bias", "ssm_dt.bias", transform=scalar_reorder)
        bind("linear_attn.norm.weight", "ssm_norm.weight")
        bind("linear_attn.conv1d.weight", "ssm_conv1d.weight",
             transform=lambda w: self._reorder(w.flatten(1), value_dim, qk, axis=0).unsqueeze(1))

    def _install_ple(self, embedding):
        name = "per_layer_token_embd.weight"
        qtype, = self.validate_formats((name,))
        rows, width = self.store.tensor_info(name).shape
        metadata = self.store.metadata
        offsets = metadata["qwen4exp.ple.head_offsets"]
        vocab_sizes = metadata["qwen4exp.ple.head_vocab_sizes"]
        multipliers = metadata["qwen4exp.ple.layer_multipliers"]
        if (len(offsets) != embedding.ngram_heads or len(vocab_sizes) != embedding.ngram_heads
                or len(multipliers) != embedding.ngram_size
                or any(start < 0 or count < 1 or start + count > rows
                       for start, count in zip(offsets, vocab_sizes))
                or width * embedding.ngram_heads != self.cfg["ple_embed_dim"]):
            raise ValueError("Qwen4-Exp PLE row table does not match its hash metadata")
        embedding.eos_token_id = int(metadata["qwen4exp.ple.eos_token_id"])
        embedding.ngram_embedding = _RowTable(self.store, name, qtype, width)
        for attr, key in (("layer_multipliers", "layer_multipliers"),
                          ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
                          ("ngram_heads_offsets", "head_offsets")):
            setattr(embedding, attr, torch.tensor(self.store.metadata["qwen4exp.ple." + key], dtype=torch.long))

    def collapse(self, hidden):
        mixer = self._skeleton().model.language_model.hyper_connection_mixer
        if not hasattr(mixer, "_tiny_materialised"):
            for target, name in (("hc_norm.weight", self.norm_key),
                                 ("input_mix_weight_down.weight", "output_hc_down.weight"),
                                 ("input_mix_weight_up.weight", "output_hc_up.weight")):
                transform = _centered if target == "hc_norm.weight" else None
                full, owner, attr, rows, entry_transform, shape = self._bind(
                    mixer, target, name, transform=transform)
                tensor = self.store.get(full) if rows is None else self.store.get_rows(full, *rows)
                if entry_transform is not None:
                    tensor = entry_transform(tensor)
                GGUFQwen4Layer._assign(owner, attr, tensor.view(shape).to(hidden.device))
            mixer._tiny_materialised = True
        return mixer(hidden)


class _SplitProjection(nn.Module):
    def __init__(self, owner, left, right):
        super().__init__()
        import weakref
        self._owner = weakref.ref(owner)
        self.left, self.right = left, right

    def forward(self, x):
        owner = self._owner()
        return torch.cat((getattr(owner, self.left)(x), getattr(owner, self.right)(x)), dim=-1)
