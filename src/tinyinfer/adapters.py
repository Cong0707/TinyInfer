"""Model adapters: one contract, one implementation per architecture family.

The engine never asks what a model is called. It calls the methods in
tinyinfer.protocol and nothing else. Adding a model means writing a class here that
implements that contract -- not editing engine.py.

Three rules keep that true:

  * everything architecture-specific (tensor names, expert slicing, layer arithmetic,
    collapse, final norm, per-step arguments) lives in an adapter or in the model it
    wraps;
  * capacity is stated, never guessed: an adapter that accepts the whole machine says so
    in one place, and a caller may override it;
  * an adapter states what it CANNOT do with NotImplementedError at build time, so the
    gap surfaces before a request instead of at layer 23.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from .config import TinyConfig
from .protocol import ModelAdapter as ModelAdapterProtocol
from .weights import ShardStore


#: Backwards-compatible name for the contract type (the definition lives in protocol.py).
ModelAdapter = ModelAdapterProtocol


def _machine_capacity():
    """What this machine can give RIGHT NOW: free VRAM and available RAM.

    Free, not total: the desktop and the CUDA context already hold the difference, and a
    plan built on the physical total dies at the first real allocation (measured: slot
    arena OOM at 941 slots on a card whose total said 7.9GB while 5.8GB were usable).
    A caller that wants a different budget passes capacity= to Engine and this is unused.
    """
    from .capacity import Capacity, DeviceCapacity
    from .resources import detect

    hw = detect()
    devices = tuple(DeviceCapacity(index=c.index, name=c.name,
                                   vram_bytes=int(c.free_gb * (1 << 30)))
                    for c in (hw.cards or ()))
    total = sum(d.vram_bytes for d in devices) if devices else int(hw.vram_gb * (1 << 30))
    return Capacity(vram_bytes=total, ram_bytes=int(hw.ram_avail_gb * (1 << 30)),
                    devices=devices)


def _collapse_by_pre_mix(hidden, pre_mix):
    """Hyper-connection collapse: weight the streams by the pre-mix coefficients."""
    return (pre_mix.unsqueeze(-1) * hidden.float()).sum(dim=2).to(hidden.dtype)


class HFDeepSeekV41Adapter:
    """HF safetensors layout for deepseek_v41 (the first architecture supported)."""

    name = "deepseek_v41_hf"
    family = "deepseek_v41"
    embed_key = "embed.weight"
    norm_key = "norm.weight"
    head_key = "head.weight"

    def __init__(self, model_dir):
        # model_dir may be a list / ';'-separated set of directories holding shards of
        # the SAME checkpoint spread over several disks (ShardStore validates it)
        self.store = ShardStore(model_dir)
        self.model_dir = self.store.model_dir
        self.cfg = TinyConfig.from_hf(self.model_dir)

    def load_config(self) -> TinyConfig:
        return self.cfg

    def has_tensor(self, name: str) -> bool:
        return self.store.has(name)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self.store.get(name)

    @property
    def n_layers(self) -> int:
        return int(self.cfg.n_layers)

    # -- checkpoint layout -------------------------------------------------
    def capacity(self):
        return _machine_capacity()

    def expert_tensor_specs(self) -> list[dict]:
        """DeepSeek stores each expert as its own tensor set, so no packed axis applies."""
        return []

    def runtime_state_bytes(self) -> int:
        """Two full rope tables (yarn and original), complex64 per element."""
        seqlen = int(getattr(self.cfg, "max_position_embeddings", 0) or 0)
        rotary = int(getattr(self.cfg, "qk_rope_head_dim", 0)
                     or getattr(self.cfg, "rotary_dim", 0) or 0)
        if seqlen <= 0 or rotary <= 0:
            raise RuntimeError(
                "rope table size unknown: max_position_embeddings="
                f"{seqlen}, rotary_dim={rotary}")
        return 2 * seqlen * (rotary // 2) * 8

    def row_read_markers(self) -> tuple[str, ...]:
        return ("engram",)

    # -- layers ------------------------------------------------------------
    def build_layer(self, layer_id: int, cfg: TinyConfig | None = None, *,
                    options: dict | None = None):
        """Build one DeepSeek block from the engine's construction options.

        Everything a block needs from the engine -- the expert store, quantisation flags,
        tensor-parallel state, the tier's MoE knobs -- arrives in `options`. That keeps the
        engine from having to know DeepSeek's constructor.
        """
        from .deepseek.model import Block

        o = options or {}
        block = Block(
            self.store, layer_id, cfg or self.cfg,
            expert_store=o.get("expert_store"),
            quant=bool(o.get("quant")),
            hashes=o.get("hashes"),
            cache_wo_a=bool(o.get("cache_wo_a")),
            cache_shared_bf16=bool(o.get("cache_shared_bf16")),
            expert_topk=int(o.get("expert_topk") or 0),
            kv_quant=o.get("kv_quant"),
            rt=o.get("rt"),
            tp=o.get("tp"),
            plan_fn=o.get("plan_fn"),
        )
        block.hc_post_on_cpu = bool(o.get("small_ops_on_cpu"))
        moe = getattr(block, "ffn", None)
        if moe is not None:
            route = o.get("ep_route")
            if route is not None:
                moe.ep_world = route.world
                # The rank follows the device the block lives on; a block on the host or
                # on a card outside the route is rank 0 (a one-card machine has world=1,
                # where the value is never used).
                layer_device = str(o.get("layer_device") or getattr(block, "device", "cpu"))
                moe.ep_rank = (route.devices.index(layer_device)
                               if layer_device in route.devices else 0)
                moe._ep_route = route
            tier = o.get("tier")
            moe._official_gemv = getattr(tier, "official_gemv", None)
            # DEFAULT OFF: the background fetch races the main-thread reads and made the
            # same MoE layer produce different values for different sequence lengths
            # (T=8 vs T=11 differed 4% on identical inputs), which showed up as garbage
            # tokens in the answer. Opt in with TI_ASYNC_FETCH=1.
            moe._async_fetch = (bool(getattr(tier, "async_expert_fetch", False))
                                and os.environ.get("TI_ASYNC_FETCH") == "1")
            moe._batched_scatter = bool(getattr(tier, "batched_scatter", False))
            tp = o.get("tp")
            if tp is not None and tp.world > 1:
                moe.ep_world = tp.world
                moe.ep_rank = tp.rank
        return block

    # kept for callers that still say build_block; the contract says build_layer
    def build_block(self, layer_id: int, cfg: TinyConfig | None = None):
        return self.build_layer(layer_id, cfg)

    def bind_experts(self, layer, expert_store) -> None:
        """DeepSeek blocks take the store at construction; nothing to do here."""

    def plan_applied(self, plan) -> None:
        """DeepSeek keeps its host-side layout entirely inside the plan."""

    def make_kv(self, capacity: int):
        """None: DeepSeek state (compressed latent + window) is owned by the engine."""
        return None

    def prepare_capture(self, layer) -> None:
        """DeepSeek's compressor/indexer read their own layer index during capture."""
        layer_id = getattr(layer, "layer_id", None)
        if layer_id is None:
            return
        for module in (getattr(layer, "attn", None), getattr(layer, "ffn", None)):
            if module is None:
                continue
            if hasattr(module, "_active_layer"):
                module._active_layer = int(layer_id)
            for nested in (getattr(module, "compressor", None),
                           getattr(module, "indexer", None)):
                if nested is not None and hasattr(nested, "_active_layer"):
                    nested._active_layer = int(layer_id)

    def route_counts(self, layer) -> dict | None:
        """DeepSeek's MoE keeps the counts the pinning pass ranks experts by."""
        moe = getattr(layer, "ffn", None)
        return getattr(moe, "_route_counts", None) if moe is not None else None

    def staticize_layer(self, layer, expert_store) -> bool:
        """Freeze the routed experts this layer used last step, for graph capture.

        The experts are pre-created and pre-placed here because capture forbids new
        allocations on the way in: these experts are in their slots in steady state, so
        this only moves the first-touch allocation to before capture.
        """
        moe = getattr(layer, "ffn", None)
        ids = getattr(moe, "_last_ids", None) if moe is not None else None
        if not ids:
            return False
        moe._static_active = list(ids)
        moe._static_decode = True
        if expert_store is not None:
            try:
                recs = expert_store.fetch(int(layer.layer_id), list(ids), cache=True)
                for expert, rec in zip(list(ids), recs):
                    if moe._expert_cache.get(expert) is None:
                        moe._expert_cache[expert] = moe._make_expert(rec)
            except Exception:
                pass
        return True

    # -- one step ----------------------------------------------------------
    def step_context(self, **kwargs) -> dict:
        return {}

    def collapse_hidden(self, hidden, pre_mix):
        return _collapse_by_pre_mix(hidden, pre_mix)

    def final_norm(self, hidden, norm_weight, eps: float):
        from .nn import rms_norm

        return rms_norm(hidden, norm_weight, eps)


class HFQwen35Adapter:
    """HF safetensors layout for qwen3_5 (hybrid linear/full attention)."""

    name = "qwen3_5_hf"
    family = "qwen3_5"
    embed_key = "model.language_model.embed_tokens.weight"
    norm_key = "model.language_model.norm.weight"
    head_key = None                       # tied to the embedding

    def __init__(self, model_dir):
        from .qwen.qwen_model import QwenModel

        self.model = QwenModel.open(model_dir)
        self.store = self.model.store
        self.model_dir = self.store.model_dir
        self.cfg = self.model.load_config()

    def load_config(self) -> TinyConfig:
        return self.cfg

    def has_tensor(self, name: str) -> bool:
        return self.store.has(name)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self.store.get(name)

    @property
    def n_layers(self) -> int:
        return int(self.model.n_layers)

    # -- checkpoint layout -------------------------------------------------
    def capacity(self):
        return _machine_capacity()

    def expert_tensor_specs(self) -> list[dict]:
        """Qwen3.5 is dense: no routed experts, so no expert blob layout."""
        return []

    def runtime_state_bytes(self) -> int:
        """Rotaries are computed per call by the reference model; no table is held."""
        return 0

    def row_read_markers(self) -> tuple[str, ...]:
        return ("engram",)

    # -- layers ------------------------------------------------------------
    def build_layer(self, layer_id: int, cfg: TinyConfig | None = None, *,
                    options: dict | None = None):
        return self.model.build_layer(layer_id)

    def build_block(self, layer_id: int, cfg: TinyConfig | None = None):
        return self.build_layer(layer_id, cfg)

    def bind_experts(self, layer, expert_store) -> None:
        """Dense model: no expert supply to bind."""

    def plan_applied(self, plan) -> None:
        """Tell the model how many materialised layers the host budget allows."""
        model = getattr(self, "model", None)
        if model is None or not hasattr(model, "set_ram_budget"):
            return
        try:
            per_layer = float(model.per_layer_bytes()) / (1 << 30)
        except Exception:
            return
        if per_layer <= 0:
            return
        budget = float(getattr(plan, "cache_bytes", 0) or 0) / (1 << 30)
        if budget > 0:
            model.set_ram_budget(budget, per_layer)

    def make_kv(self, capacity: int):
        return self.model.make_kv(capacity)

    def prepare_capture(self, layer) -> None:
        return None

    def route_counts(self, layer) -> dict | None:
        """Dense model: no routed experts."""
        return None

    def staticize_layer(self, layer, expert_store) -> bool:
        return False

    # -- one step ----------------------------------------------------------
    def step_context(self, *, ids, start_pos: int, hidden, cache=None, layer_seq=None):
        """Position embeddings and masks, built by the reference implementation."""
        model = self.model
        if cache is None:
            cache = model.make_kv(0)
        b, s = hidden.shape[0], hidden.shape[1]
        position = torch.arange(start_pos, start_pos + s, device=hidden.device).view(1, -1)
        position = position.expand(b, -1)
        flat = hidden.reshape(b, s, -1) if hidden.dim() == 4 else hidden
        pe = model.position_embeddings(flat, position)
        mask = model.attention_mask(flat, position, cache=cache, layer_id=0)
        return {"cache": cache, "position": position, "position_embeddings": pe,
                "attention_mask": mask}

    def collapse_hidden(self, hidden, pre_mix):
        return _collapse_by_pre_mix(hidden, pre_mix)

    def final_norm(self, hidden, norm_weight, eps: float):
        """Qwen scales by (1 + w), not w (transformers PR 29402)."""
        h = hidden.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + float(eps))
        return (h * (1.0 + norm_weight.float())).to(hidden.dtype)


class HFQwen4Adapter:
    """HF safetensors layout for qwen4_moe (hybrid linear/indexed attention + MoE + PLE).

    The model object owns the arithmetic; this class only knows where tensors live, what
    the checkpoint calls its embedding/head, and how the packed experts are sliced.
    """

    name = "qwen4_moe_hf"
    family = "qwen4_moe"
    embed_key = "model.language_model.embed_tokens.weight"
    # Qwen4 has no final norm (the hyper-connection mixer is the collapse). norm_key still
    # has to name a tensor the engine can load; final_norm ignores it.
    norm_key = "model.language_model.embed_tokens.weight"
    head_key = "lm_head.weight"

    def __init__(self, model_dir):
        from .qwen.qwen4_model import Qwen4Model

        self.model = Qwen4Model.open(model_dir)
        self.store = self.model.store
        self.model_dir = self.store.model_dir
        self.cfg = self.model.load_config()

    def load_config(self) -> TinyConfig:
        return self.cfg

    def has_tensor(self, name: str) -> bool:
        return self.store.has(name)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self.store.get(name)

    @property
    def n_layers(self) -> int:
        return int(self.model.n_layers)

    # -- checkpoint layout -------------------------------------------------
    def capacity(self):
        return _machine_capacity()

    def expert_tensor_specs(self) -> list[dict]:
        """Every expert of a layer packed into two tensors, indexed on the first axis."""
        return self.model.expert_tensor_specs()

    def runtime_state_bytes(self) -> int:
        """m-RoPE is computed from inv_freq per step; the model holds no rope table."""
        return 0

    def row_read_markers(self) -> tuple[str, ...]:
        # PLE n-gram tables: 38GB of row lookups, never a layer buffer.
        return ("ngram_embedding", "engram")

    # -- layers ------------------------------------------------------------
    def build_layer(self, layer_id: int, cfg: TinyConfig | None = None, *,
                    options: dict | None = None):
        return self.model.build_layer(layer_id)

    def build_block(self, layer_id: int, cfg: TinyConfig | None = None):
        return self.build_layer(layer_id, cfg)

    def bind_experts(self, layer, expert_store) -> None:
        """Give the layer the engine expert supply (its own arithmetic stays)."""
        layer.bind_experts(expert_store)

    def plan_applied(self, plan) -> None:
        """Bound how many materialised layers the host keeps."""
        model = getattr(self, "model", None)
        if model is None or not hasattr(model, "set_ram_budget"):
            return
        try:
            per_layer = float(model.per_layer_bytes()) / (1 << 30)
        except Exception:
            return
        if per_layer <= 0:
            return
        budget = float(getattr(plan, "cache_bytes", 0) or 0) / (1 << 30)
        if budget > 0:
            model.set_ram_budget(budget, per_layer)

    def make_kv(self, capacity: int):
        return self.model.make_kv(capacity)

    def prepare_capture(self, layer) -> None:
        """Nothing to prepare: a Qwen4 layer reads its state from the step context."""
        return None

    def route_counts(self, layer) -> dict | None:
        """Per-expert counts, when the layer's runner records them."""
        runner = getattr(layer, "expert_runner", None)
        return getattr(runner, "_route_counts", None) if runner is not None else None

    def staticize_layer(self, layer, expert_store) -> bool:
        """Routing is frozen by pinning the slot set; a Qwen4 layer is not captured yet."""
        return False

    # -- one step ----------------------------------------------------------
    def step_context(self, **kwargs) -> dict:
        return self.model.step_context(**kwargs)

    def collapse_hidden(self, hidden, pre_mix):
        b, s = hidden.shape[0], hidden.shape[1]
        return self.model.collapse(hidden.reshape(b, s, -1))

    def final_norm(self, hidden, norm_weight, eps: float):
        """Qwen4 has no final norm: the mixer already produced the final hidden state."""
        return hidden


def resolve_hf_snapshot(source: str | Path) -> Path:
    """Resolve a HF repo id / hub cache dir to a usable snapshot directory.

    Accepts (a) a flat downloaded checkpoint dir, (b) a HF hub snapshot dir, or
    (c) a repo id such as "deepseek-ai/DeepSeek-V4.1-Flash-1017" -- for (c) the
    already-downloaded snapshot is located with huggingface_hub (local only, no
    network access unless the caller asks for it).
    """
    p = Path(source)
    if (p / "model.safetensors.index.json").exists():
        return p
    if not p.exists():
        from huggingface_hub import snapshot_download

        try:
            snap = snapshot_download(str(source), local_files_only=True)
            return Path(snap)
        except Exception as exc:
            # hub cache may be present without the refs bookkeeping that
            # snapshot_download insists on; fall back to the raw snapshots dir.
            hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
            repo_dir = hub / f"models--{str(source).replace('/', '--')}"
            snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").exists() else []
            for cand in snaps:
                if (cand / "model.safetensors.index.json").exists():
                    return cand
            raise FileNotFoundError(
                f"could not resolve HF repo {source!r}: not found in local cache (HF_HOME={hub})"
            ) from exc
    raise FileNotFoundError(f"unrecognized checkpoint layout under {p}")


def _split_sources(model_dir) -> list[Path]:
    # model_dir may be one path, a list, or a ';'/',' separated set of directories. They
    # together hold ONE checkpoint striped across disks; ShardStore enforces that.
    raw = ([model_dir] if isinstance(model_dir, (str, Path))
           else [p for chunk in model_dir for p in str(chunk).split(";")])
    out: list[Path] = []
    for entry in raw:
        for part in str(entry).split(","):
            part = part.strip().strip('"')
            if part and Path(part).exists() and Path(part) not in out:
                out.append(Path(part))
    return out


#: architecture family -> adapter class. The ONE place a model name appears at wiring
#: time; everything downstream goes through the protocol.


class GGUFQwen4Adapter(HFQwen4Adapter):
    """Qwen4 architecture using GGUF compressed weights and engine storage."""

    name = "qwen4_moe_gguf"
    # Routed experts are supplied by TinyInfer's streamed expert store.
    allows_balanced_streaming = False
    supports_cuda_graph = False

    def __init__(self, model_dir, *, store=None):
        from .gguf_model import GGUFQwen4Model
        model_cls = GGUFQwen4Model
        if store is not None and store.metadata.get("general.architecture") == "qwen4exp":
            from .gguf_qwen4exp import GGUFQwen4ExpModel
            model_cls = GGUFQwen4ExpModel
        self.model = model_cls.open(model_dir, store=store)
        self.store = self.model.store
        self.model_dir = self.store.model_dir
        self.cfg = self.model.load_config()
        self.embed_key = self.model.embed_key
        self.head_key = self.model.head_key
        self.norm_key = self.model.norm_key
        self.model.validate_formats((self.embed_key, self.head_key))

    def row_read_markers(self):
        return (*super().row_read_markers(), "per_layer_token_embd.")

    def runtime_state_bytes(self):
        return self.model.runtime_state_bytes()

    def load_tokenizer(self):
        return self.model.load_tokenizer()

    def embed_tokens(self, weight, ids):
        return self.model.embedding(weight, ids)

    def head_logits(self, weight, hidden):
        return self.model.project_head(weight, hidden)

    def bind_experts(self, layer, expert_store) -> None:
        if expert_store is None or expert_store._tier_mgr is None:
            raise RuntimeError("Qwen4 GGUF needs the engine expert tier manager")
        specs = self.expert_tensor_specs()
        qtypes = self.model.validate_formats(spec["name"].format(layer=layer.layer_id) for spec in specs)
        from .gguf_model import GGUFQwen4ExpertRunner
        experts = layer.module.mlp.experts
        runner = GGUFQwen4ExpertRunner(
            layer.layer_id, expert_store._tier_mgr, self.store,
            int(experts.num_experts), int(experts.hidden_dim),
            int(experts.intermediate_dim), experts.act_fn,
            dict(zip((spec["short"] for spec in specs), qtypes)))
        layer.expert_runner = runner
        layer.module.mlp.experts = runner
        object.__setattr__(experts, "gate_up_proj", torch.nn.Parameter(
            torch.empty(0), requires_grad=False))
        object.__setattr__(experts, "down_proj", torch.nn.Parameter(
            torch.empty(0), requires_grad=False))


FAMILIES = {
    "deepseek_v41": HFDeepSeekV41Adapter,
    "qwen3_5": HFQwen35Adapter,
    "qwen4_moe": HFQwen4Adapter,
}


def open_adapter(model_dir) -> ModelAdapterProtocol:
    """Open a checkpoint with the adapter for its architecture family."""
    sources = _split_sources(model_dir)
    if not sources:
        raise FileNotFoundError(f"no model directory exists among {model_dir!r}")
    p = sources[0]
    if p.is_file() and p.suffix.lower() == ".gguf":
        p = p.parent
    if any(p.glob("*.gguf")):
        from .gguf_store import GGUFStore
        store = GGUFStore(sources)
        arch = str(store.metadata.get("general.architecture", ""))
        if arch == "qwen4exp":
            return GGUFQwen4Adapter(sources, store=store)
        if arch == "qwen4_moe":
            if store.metadata.get("tinyinfer.tensor_layout") != "hf":
                raise NotImplementedError(
                    "qwen4_moe GGUF needs tinyinfer.tensor_layout=hf; canonical llama.cpp "
                    "tensor names are not mapped by this adapter yet")
            return GGUFQwen4Adapter(sources, store=store)
        raise NotImplementedError(
            f"GGUF architecture {arch!r} has no adapter yet; supported: qwen4_moe, qwen4exp")
    p = resolve_hf_snapshot(p)
    if (p / "model.safetensors.index.json").exists():
        family = TinyConfig.from_hf(p).arch_family()
        cls = FAMILIES.get(family)
        if cls is None:
            known = ", ".join(sorted(FAMILIES))
            raise NotImplementedError(
                f"no adapter for architecture family {family!r} (known: {known}). "
                "An adapter implements tinyinfer.protocol.ModelAdapter; see "
                "docs/适配器契约.md.")
        return cls(sources)
    raise FileNotFoundError(f"unrecognized checkpoint layout under {p}")
