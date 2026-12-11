"""Repeatable AGGRESSIVE-tier decode benchmark for a release GGUF."""
import argparse
import os
import statistics
import time
from pathlib import Path

import torch

from tinyinfer.adapters import open_adapter
from tinyinfer.engine import Engine
from tinyinfer.loading import _async_h2d_stats
from tinyinfer.tiers import OptLevel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="GGUF text-model shard or quantization directory")
    parser.add_argument("--prompt", default="test")
    parser.add_argument("--steps", type=int, default=32,
                        help="measured autoregressive decode forwards per run")
    parser.add_argument("--repeat", type=int, default=3,
                        help="measured runs, with model loading excluded")
    parser.add_argument("--tier", choices=[item.name.lower() for item in OptLevel],
                        default="aggressive")
    parser.add_argument("--capacity", help="Engine budget, e.g. vram=6.8,ram=10")
    parser.add_argument("--background-warm", action="store_true",
                        help="allow unsolicited expert RAM warming during measurement")
    args = parser.parse_args()
    if args.steps < 1 or args.repeat < 1:
        parser.error("--steps and --repeat must be positive")
    # A reproducible baseline has no unmeasured background disk reader. The in-request
    # expert cache and AGGRESSIVE prefetch/MTP mechanisms remain enabled.
    os.environ["TI_WARM"] = "1" if args.background_warm else "0"
    adapter = open_adapter(args.model)
    tokenizer = adapter.load_tokenizer()
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt:
        parser.error("prompt must encode to at least one token")
    engine = Engine(adapter, device="cuda", tier=OptLevel[args.tier.upper()],
                    capacity=args.capacity, tokenizer=tokenizer)
    try:
        input_ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
        manager = engine.expert_store._tier_mgr
        reader = engine.expert_store.reader
        results = []

        # Compile both the prompt and token decode paths, then reset model KV/state. The
        # expert store is intentionally retained: measured runs use the same warm-cache
        # condition, which is reported rather than confused with cold-start throughput.
        with torch.inference_mode():
            engine.reset()
            warm_logits = engine.forward(input_ids, start_pos=0)
            warm_token = warm_logits[:, -1].argmax(dim=-1, keepdim=True)
            engine.forward(warm_token, start_pos=len(prompt))
            torch.cuda.synchronize()
            engine.reset()

            for run in range(args.repeat):
                engine.reset()
                torch.cuda.synchronize()
                start = time.perf_counter()
                logits = engine.forward(input_ids, start_pos=0)
                torch.cuda.synchronize()
                prefill_s = time.perf_counter() - start
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError(f"nonfinite prefill logits in run {run + 1}")

                # The prefill argmax is TTFT's first token; decode throughput below counts
                # only the subsequent, measured one-token forward calls.
                token = logits[:, -1].argmax(dim=-1, keepdim=True)
                generated = [int(token.item())]
                pos = len(prompt)
                counts_before = dict(manager.stats)
                read_before = reader.bytes_read
                dma_before = _async_h2d_stats()["ok_bytes"]
                decode_s = 0.0
                for step in range(args.steps):
                    torch.cuda.synchronize()
                    step_start = time.perf_counter()
                    logits = engine.forward(token, start_pos=pos)
                    torch.cuda.synchronize()
                    decode_s += time.perf_counter() - step_start
                    if not bool(torch.isfinite(logits).all()):
                        raise ValueError(f"nonfinite logits at decode step {step + 1}")
                    token = logits[:, -1].argmax(dim=-1, keepdim=True)
                    generated.append(int(token.item()))
                    pos += 1

                counts = {key: value - counts_before[key]
                          for key, value in manager.stats.items()}
                results.append({
                    "prefill_s": prefill_s,
                    "decode_tps": args.steps / decode_s,
                    "decode_ms": 1000.0 * decode_s / args.steps,
                    "reader_bytes": reader.bytes_read - read_before,
                    "expert_h2d_bytes": _async_h2d_stats()["ok_bytes"] - dma_before,
                    "expert_counts": counts,
                    "generated": generated,
                })
                print(f"run={run + 1}/{args.repeat} prompt_tokens={len(prompt)} "
                      f"decode_forwards={args.steps} prefill={prefill_s:.3f}s "
                      f"decode={args.steps / decode_s:.3f} tok/s "
                      f"reader_bytes={results[-1]['reader_bytes']} "
                      f"expert_h2d_bytes={results[-1]['expert_h2d_bytes']} "
                      f"expert_counts={counts}", flush=True)

        rates = [item["decode_tps"] for item in results]
        median = statistics.median(rates)
        print(f"tier={args.tier.upper()} runs={len(results)} "
              f"decode_median={median:.3f} tok/s "
              f"range={min(rates):.3f}-{max(rates):.3f} tok/s "
              f"background_warm={'on' if args.background_warm else 'off'} "
              f"cache_state=one warmup; expert cache retained between runs")
        print(f"last_run_first_token={results[-1]['generated'][0]} "
              f"last_run_generated={len(results[-1]['generated'])} tokens")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
