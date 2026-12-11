"""Four optimization tiers (integer values are zero-based).

The user's intended ordering is:
  0 CONSERVATIVE -- simplest faithful/reference execution, without speed shortcuts.
  1 BALANCED     -- mainstream full-resident baseline (vLLM/llama.cpp/DeepInfer/
                    DSpark class); no TinyInfer out-of-core layer/expert streaming.
  2 AGGRESSIVE   -- TinyInfer's standard benchmark tier: streaming, expert caches,
                    hardware-adaptive planning and other engine-owned mechanisms.
  3 EXTREME      -- experimental/approximate features only; never the baseline.

A BALANCED run that cannot keep the complete checkpoint resident must fail clearly;
it must not quietly fall through to TinyInfer streaming. Actual mainstream baselines
are run with their own engines rather than claimed as a TinyInfer implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class OptLevel(IntEnum):
    CONSERVATIVE = 0
    BALANCED = 1
    AGGRESSIVE = 2
    EXTREME = 3


@dataclass
class TierConfig:
    level: OptLevel
    use_fp8_gemm: bool
    use_fp4_gemm: bool
    keep_weights_quantized: bool
    expert_cache_gb: float
    kv_bits: int
    prefetch: bool
    prefetch_k: int
    mtp: bool
    head_on_cpu: bool
    expert_topk: int = 0  # 0 = checkpoint top-k (6); lower values trade quality for IO
    # Engine-owned mechanisms. These are off for the two resident/reference tiers.
    cuda_graph: bool = False
    graph_catalog: tuple = ()
    mtp_feedback_window: bool = False
    async_expert_fetch: bool = False
    batched_scatter: bool = False
    slot_arena: bool = False
    prefix_checkpoint: bool = False
    resume_sampling: bool = False
    official_gemv: bool = False
    tp_ranks: int = 1
    approximations: dict = field(default_factory=dict)
    notes: str = ""


def plan(level: OptLevel = OptLevel.AGGRESSIVE, vram_gb: float = 8.0,
         ram_gb: float = 47.0) -> TierConfig:
    """Build a tier configuration; only AGGRESSIVE+ owns streaming/cache budget."""
    cache = max(2.0, min(28.0, ram_gb - 24.0)) if level >= OptLevel.AGGRESSIVE else 0.0
    if level == OptLevel.CONSERVATIVE:
        return TierConfig(
            level=level, use_fp8_gemm=False, use_fp4_gemm=False,
            keep_weights_quantized=False, expert_cache_gb=0.0, kv_bits=16,
            prefetch=False, prefetch_k=0, mtp=False, head_on_cpu=False,
            approximations={}, notes="simplest faithful reference path; no engine shortcuts")
    if level == OptLevel.BALANCED:
        # This is the mainstream, full-resident comparison profile, not a streaming mode.
        # TinyInfer deliberately does not claim to implement vLLM/llama.cpp/DeepInfer/DSpark.
        return TierConfig(
            level=level, use_fp8_gemm=False, use_fp4_gemm=False,
            keep_weights_quantized=False, expert_cache_gb=0.0, kv_bits=16,
            prefetch=False, prefetch_k=0, mtp=False, head_on_cpu=False,
            approximations={},
            notes="mainstream full-resident baseline profile; no TinyInfer layer/expert streaming")
    if level == OptLevel.AGGRESSIVE:
        # The reproducible TinyInfer baseline: all standard engine mechanisms, faithful
        # checkpoint expert count and no lossy runtime FP4 GEMM approximation.
        return TierConfig(
            level=level, use_fp8_gemm=True, use_fp4_gemm=False,
            keep_weights_quantized=True, expert_cache_gb=cache, kv_bits=8,
            prefetch=True, prefetch_k=2, mtp=True, head_on_cpu=True,
            cuda_graph=True, graph_catalog=(128, 256, 512, 1024, 2048),
            mtp_feedback_window=True, async_expert_fetch=True, batched_scatter=True,
            slot_arena=True, prefix_checkpoint=True, resume_sampling=True, tp_ranks=1,
            approximations={"allocator_expandable": True},
            notes="TinyInfer standard baseline: streaming, expert caches, prefetch and MTP; "
                  "no lossy expert/GEMM approximation")
    # EXTREME is an experiment harness, not a supported performance baseline. Each
    # approximation must be tested against AGGRESSIVE for speed and quality before use.
    return TierConfig(
        level=level, use_fp8_gemm=True, use_fp4_gemm=True,
        keep_weights_quantized=True, expert_cache_gb=cache, kv_bits=4,
        prefetch=True, prefetch_k=3, mtp=True, head_on_cpu=True,
        expert_topk=4,
        cuda_graph=True, graph_catalog=(128, 256, 512, 1024, 2048),
        mtp_feedback_window=True, async_expert_fetch=True, batched_scatter=True,
        slot_arena=True, prefix_checkpoint=True, resume_sampling=True,
        approximations={
            "allocator_expandable": True,
            "wo_low_rank": 0.75,
            "skip_layer_pattern": "every8",
            "fast_math": ["exp", "silu", "rsqrt", "sin", "cos"],
            "fp4_experts": True,
            "fp4_gemm_kernel": "experimental and potentially lossy; validate against AGGRESSIVE",
        },
        notes="experimental only: top-k reduction, low-rank/skip/fast-math/KV4/fp4 options")
