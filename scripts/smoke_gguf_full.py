"""Check finite logits and measure autoregressive decode on a release GGUF."""
import argparse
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
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--capacity", help="Engine budget, for example vram=6.8,ram=10")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    adapter = open_adapter(args.model)
    tokenizer = adapter.load_tokenizer()
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt:
        parser.error("prompt must encode to at least one token")
    engine = Engine(adapter, device="cuda", tier=OptLevel.BALANCED,
                    capacity=args.capacity, tokenizer=tokenizer)
    try:
        ids = torch.tensor([prompt], device="cuda")
        durations = []
        generated = []
        manager = engine.expert_store._tier_mgr
        reader = engine.expert_store.reader
        with torch.inference_mode():
            pos = 0
            for step in range(args.steps + 1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                logits = engine.forward(ids, start_pos=pos)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if not torch.isfinite(logits).all():
                    raise ValueError(f"nonfinite logits at position {pos}")
                if step:
                    durations.append(elapsed)
                else:
                    print(f"prefill={elapsed:.3f}s logits={tuple(logits.shape)}", flush=True)
                    counts_before = dict(manager.stats)
                    read_before = reader.bytes_read
                    dma_before = _async_h2d_stats()["ok_bytes"]
                pos += ids.shape[1]
                ids = logits[:, -1].argmax(dim=-1, keepdim=True)
                generated.append(ids.item())
        print(f"decode={len(durations) / sum(durations):.3f} tok/s tokens={generated}")
        counts = {key: count - counts_before[key] for key, count in manager.stats.items()}
        copied = _async_h2d_stats()["ok_bytes"] - dma_before
        print(f"decode expert counts={counts} reader_bytes={reader.bytes_read - read_before} "
              f"expert_h2d_bytes={copied}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
