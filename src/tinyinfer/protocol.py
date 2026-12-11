"""The contract between the engine and a model.

The engine owns what depends on the machine and on being an engine at all: streaming
weights from disk, the weight ring, expert slots, residency, KV ownership, the decode
loop. A model owns what depends on the architecture: where its tensors live, what one
layer computes, how it collapses to a hidden state, how much hardware this run may use.

Everything in this file is a CONTRACT, not a suggestion. The engine calls these methods
and nothing else -- it must never branch on a model name. Adding a model means
implementing this protocol; it must not mean editing engine.py.

Both directions matter:

  * the engine may not read model internals (no `block.ffn`, no `adapter.model`)
  * a model may not reimplement engine machinery (no own streaming, own slot pool)

`check_adapter()` runs once at start-up and names every missing piece, so a half-wired
model fails at the door instead of at layer 23. See docs/适配器契约.md.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LayerLike(Protocol):
    """One transformer layer, as far as the engine is concerned.

    The engine moves layers between host and device, asks for their weight paths so it
    can pack and stream them, and calls `engine_step` once per step. Nothing else about
    a layer is visible to it.
    """

    def _weight_paths(self) -> list[tuple[Any, str, Any]]:
        """(owner, attr, tensor) for every weight this layer streams.

        Routed experts and row-read tables must NOT appear here: those have their own
        supply (slot pool / row reader) and would be streamed whole.
        """

    def weight_bytes(self) -> list[int]:
        """Checkpoint byte size of each entry of `_weight_paths`, in the same order.

        This is a method and not `numel * element_size` because a layer skeleton may hold
        an fp32 placeholder for a bf16 payload; sizing a ring from the placeholder
        reserves twice the bytes it needs.
        """

    def to(self, device: str) -> "LayerLike":
        """Move this layer to `device` ("cpu" or a cuda device string)."""

    @property
    def device(self) -> str:
        """Where this layer's weights currently are: "cpu" or a cuda device string."""

    def engine_step(self, hidden: Any, start_pos: int, pre_mix: Any, *,
                    positions: Any, context: dict) -> tuple[Any, Any]:
        """One layer step: returns (hidden, pre_mix).

        `hidden` is the engine activation; a model whose hidden layout differs converts it
        here. `context` is whatever `ModelAdapter.step_context` produced for this step.
        """

    def last_routing(self) -> list[int] | None:
        """The experts this layer routed to on its last step, or None.

        The engine uses it for prefetching and for its own reuse statistics. It asks the
        LAYER rather than reaching into `block.ffn._last_ids`, which is model internals.
        """


@runtime_checkable
class ModelAdapter(Protocol):
    """Everything the engine needs from a checkpoint, and nothing more."""

    name: str
    n_layers: int
    #: checkpoint tensor names of the tables the engine loads itself
    embed_key: str
    norm_key: str
    head_key: str | None

    # -- checkpoint -------------------------------------------------------
    def load_config(self) -> Any:
        """The runtime config (tinyinfer.config.TinyConfig)."""

    def capacity(self) -> Any:
        """How much VRAM/RAM this run may use (tinyinfer.capacity.Capacity).

        A statement, not a probe: the caller may override it. The adapter is the only
        object allowed to consult a device for this, and it must report what is USABLE,
        not the physical total.
        """

    def expert_tensor_specs(self) -> list[dict]:
        """How one expert is sliced out of the checkpoint.

        Empty for a per-expert layout; a packed checkpoint names its packed tensors. The
        engine turns this into one blob per (layer, expert) without knowing the layout.
        """

    def row_read_markers(self) -> tuple[str, ...]:
        """Tensor-name markers for tables read per ROW (never mapped into a buffer)."""

    def runtime_state_bytes(self) -> int:
        """Fixed VRAM this model allocates once, independent of layers and experts.

        Rope tables are the typical case: DeepSeek materialises two full tables of
        max_position x rotary_dim, Qwen4 computes m-RoPE from inv_freq and allocates none.
        The planner has to budget the real number, so the model states it.
        """

    # -- layers -----------------------------------------------------------
    def build_layer(self, layer_id: int, cfg: Any, *, options: dict | None = None) -> LayerLike:
        """Construct (or return) one layer. Called for every layer at start-up.

        `options` carries the ENGINE-side construction knobs a model may need -- the
        expert store, quantisation flags, the tier, the device list, tensor-parallel
        state. A model that needs none ignores it; the engine must not pass them through
        model-specific constructor keywords itself.
        """

    def bind_experts(self, layer: LayerLike, expert_store: Any) -> None:
        """Connect a layer to the engine expert supply.

        Called for every layer after construction. A model without routed experts makes
        this a no-op; a model with them replaces its own expert arithmetic with the
        engine-supplied views here. It must not build its own fetch path.
        """

    def plan_applied(self, plan: Any) -> None:
        """The layout is solved; adjust host-side budgets from it (optional work)."""

    # -- one step ---------------------------------------------------------
    def make_kv(self, capacity: int) -> Any:
        """This model state container, or None when the engine owns the state."""

    def prepare_capture(self, layer: Any) -> None:
        """Tell a layer it is about to run under CUDA graph capture.

        Capture forbids per-step host work that the model may otherwise rely on (setting
        its own layer index, for one). A model with no such work makes this a no-op.
        """

    def route_counts(self, layer: Any) -> dict | None:
        """Per-expert selection counts from the last steps, or None.

        The engine uses them to decide which experts are worth pinning. A model without
        routed experts returns None.
        """

    def staticize_layer(self, layer: Any, expert_store: Any) -> bool:
        """Freeze this layer's routing for graph capture; True when it did.

        A model that cannot yet run under capture returns False, and the engine leaves the
        layer on the dynamic path instead of guessing.
        """

    def step_context(self, **kwargs) -> dict:
        """Per-step arguments a layer needs (position embeddings, masks, caches).

        Return {} when a layer needs nothing beyond the engine activation. The engine
        calls this once per step and passes the dict to every layer.
        """

    def collapse_hidden(self, hidden: Any, pre_mix: Any) -> Any:
        """Collapse the layer output to one hidden vector per token, before the head.

        DeepSeek collapses by the hyper-connection pre-mix weights; Qwen4 by its
        hyper-connection mixer. This is architecture, so the model decides.
        """

    def final_norm(self, hidden: Any, norm_weight: Any, eps: float) -> Any:
        """The model-level norm before the head, or identity when the model has none.

        `norm_weight` is what the engine loaded from the adapter's `norm_key`; a model
        that scales differently (Qwen uses 1+w) applies its own rule here.
        """


#: Every method a model must provide, with what it is for. Used by check_adapter().
ADAPTER_CONTRACT = {
    "load_config": "the runtime config",
    "capacity": "how much VRAM/RAM this run may use",
    "expert_tensor_specs": "how one expert is sliced (empty when per-expert)",
    "row_read_markers": "tables read per row, never mapped",
    "runtime_state_bytes": "fixed VRAM allocated once (rope tables etc)",
    "build_layer": "construct one layer",
    "bind_experts": "connect a layer to the expert supply",
    "plan_applied": "react to the solved layout",
    "prepare_capture": "per-capture layer preparation",
    "route_counts": "per-expert selection counts (or None)",
    "staticize_layer": "freeze routing for graph capture",
    "make_kv": "model state container, or None",
    "step_context": "per-step layer arguments",
    "collapse_hidden": "collapse to one vector per token",
    "final_norm": "norm before the head (identity when none)",
}

LAYER_CONTRACT = {
    "_weight_paths": "the weights this layer streams",
    "weight_bytes": "checkpoint bytes of those weights",
    "last_routing": "the experts last routed to (or None)",
    "to": "move to host or device",
    "device": "where the layer's weights currently are",
    "engine_step": "one layer step",
}


def check_adapter(adapter: Any) -> None:
    """Fail loudly and early, naming every piece of the contract that is missing.

    A model that is 90% wired used to fail at layer 23 with an AttributeError deep inside
    a step. Naming the gap at construction is the difference between an engine and a pile
    of patches.
    """
    missing = [f"{name} ({why})" for name, why in ADAPTER_CONTRACT.items()
               if not callable(getattr(adapter, name, None))]
    missing += [f"attribute {attr}" for attr in ("name", "n_layers", "embed_key",
                                                 "norm_key", "head_key")
                if not hasattr(adapter, attr)]
    if missing:
        raise TypeError(
            f"{type(adapter).__name__} does not implement the adapter contract; missing: "
            + ", ".join(missing)
            + ". See docs/适配器契约.md and tinyinfer/protocol.py.")


def check_layer(layer: Any, where: str) -> None:
    """Same for a layer object, called on the first one built.

    "device" is an attribute, not a method: a few checks below would otherwise demand a
    callable where the contract promises a value.
    """
    missing = [f"{name} ({why})" for name, why in LAYER_CONTRACT.items()
               if name != "device" and not callable(getattr(layer, name, None))]
    if not hasattr(layer, "device"):
        missing.append("device (where the layer's weights currently are)")
    if missing:
        raise TypeError(f"{where}: layer does not implement the layer contract; missing: "
                        + ", ".join(missing) + ". See docs/适配器契约.md.")
