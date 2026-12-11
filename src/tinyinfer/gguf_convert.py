"""Stream Qwen4 Hugging Face safetensors into an engine-compatible GGUF file."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
from pathlib import Path

import torch

from .weights import ShardStore
from .gguf_quant import quantize_q4_k


_ALIGN = 32
_DTYPE = {"F32": (0, 4), "F16": (1, 2), "BF16": (30, 2),
          "I8": (24, 1), "I16": (25, 2), "I32": (26, 4), "I64": (27, 8)}
_Q4K = (12, 144)


def _align(n: int) -> int:
    return (int(n) + _ALIGN - 1) // _ALIGN * _ALIGN


def _string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _metadata(key: str, value: str | int) -> bytes:
    if isinstance(value, int):
        return _string(key) + struct.pack("<II", 4, value)
    return _string(key) + struct.pack("<I", 8) + _string(value)


def _eligible(name: str, shape: tuple[int, ...], dtype: str, qtype: str) -> bool:
    if qtype != "Q4_K" or len(shape) < 2 or shape[-1] % 256 or dtype not in ("BF16", "F16"):
        return False
    if not name.startswith("model.language_model.layers."):
        return False
    if "ngram_embedding" in name or name.startswith("model.language_model.layers.") and ".ple." in name:
        return False
    if name.endswith(".mlp.gate.weight") or name.endswith(".router.weight"):
        return False
    return name.endswith(".weight") or name.endswith("gate_up_proj") or name.endswith("down_proj")


def _make_header(metadata: list[tuple[str, str | int]], tensors: list[dict]) -> bytes:
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata:
        out += _metadata(key, value)
    for t in tensors:
        out += _string(t["name"])
        shape = t["shape"]
        out += struct.pack("<I", len(shape))
        out += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        out += struct.pack("<IQ", t["type"], t["offset"])
    return bytes(out)


def convert(source: str | Path, output: str | Path, *, qtype: str = "Q4_K", rows_per_chunk: int = 128) -> Path:
    """Convert one HF checkpoint. Temporary memory is bounded by one row chunk."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing GGUF: {output}")
    cfg_path = source / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing config.json under {source}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = config.get("text_config", config)
    if str(tc.get("model_type", config.get("model_type", ""))) not in (
            "qwen4_moe", "qwen4", "qwen4_moe_text"):
        raise ValueError("this converter currently targets the Qwen4-MoE HF tensor layout")
    if qtype != "Q4_K":
        raise ValueError("supported output quantizer: Q4_K")
    store = ShardStore(source)
    hf_config = json.dumps(config, ensure_ascii=False, separators=(",", ":"))
    specs = []
    for name in store.weight_map:
        shape, dtype = store.get_slice_info(name)
        if dtype not in _DTYPE:
            raise ValueError(f"GGUF writer has no mapping for safetensors dtype {dtype} ({name})")
        quant = _eligible(name, shape, dtype, qtype)
        if quant:
            row_count = math.prod(shape[:-1])
            row_bytes = shape[-1] // 256 * _Q4K[1]
            nbytes = row_count * row_bytes
            ggml_type = _Q4K[0]
        else:
            nbytes = store.tensor_nbytes(name)
            ggml_type = _DTYPE[dtype][0]
        specs.append({"name": name, "shape": tuple(shape), "dtype": dtype,
                      "quant": quant, "row_count": math.prod(shape[:-1]) if len(shape) > 1 else 1,
                      "row_bytes": shape[-1] // 256 * _Q4K[1] if quant else 0,
                      "nbytes": int(nbytes), "type": int(ggml_type), "offset": 0})
    metadata = [("general.architecture", "qwen4_moe"), ("general.alignment", _ALIGN),
                ("tinyinfer.tensor_layout", "hf"), ("tinyinfer.hf_config", hf_config)]
    stub = _make_header(metadata, specs)
    data_start = _align(len(stub))
    cursor = 0
    for t in specs:
        cursor = _align(cursor)
        t["offset"] = cursor
        cursor += t["nbytes"]
    header = _make_header(metadata, specs)
    if len(header) != len(stub) or _align(len(header)) != data_start:
        raise RuntimeError("GGUF header size changed while assigning tensor offsets")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".partial")
    if tmp.exists():
        raise FileExistsError(f"refusing to reuse partial file: {tmp}")
    try:
        with tmp.open("xb", buffering=0) as dst:
            dst.write(header)
            dst.write(bytes(data_start - len(header)))
            written = 0
            for ti, t in enumerate(specs, 1):
                if dst.tell() != data_start + t["offset"]:
                    dst.write(bytes(data_start + t["offset"] - dst.tell()))
                if t["quant"]:
                    start = 0
                    while start < t["row_count"]:
                        count = min(rows_per_chunk, t["row_count"] - start)
                        rows = store.get_rows(t["name"], start, count)
                        packed = quantize_q4_k(rows)
                        raw = packed.numpy().tobytes()
                        expected = count * t["row_bytes"]
                        if len(raw) != expected:
                            raise RuntimeError(f"{t['name']}: Q4_K produced {len(raw)} bytes, expected {expected}")
                        dst.write(raw)
                        start += count
                else:
                    offset = 0
                    chunk_bytes = 64 << 20
                    while offset < t["nbytes"]:
                        count = min(chunk_bytes, t["nbytes"] - offset)
                        dst.write(store.read_bytes(t["name"], offset, count))
                        offset += count
                written += t["nbytes"]
                if ti % 250 == 0 or ti == len(specs):
                    print(f"[gguf] {ti}/{len(specs)} tensors {written / (1<<30):.1f} GiB", flush=True)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, output)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    store.close()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "generation_config.json", "vocab.json", "merges.txt", "tokenizer.model",
                 "tiktoken.model", "chat_template.jinja",
                 "encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py",
                 "tokenization_qwen4.py", "configuration_qwen4_moe.py", "modeling_qwen4_moe.py"):
        src = source / name
        dst = output.parent / name
        if src.is_file() and src.resolve() != dst.resolve() and not dst.exists():
            shutil.copy2(src, dst)
    compat = source / "tokenizer-compat"
    if compat.is_dir() and not (output.parent / "tokenizer-compat").exists():
        shutil.copytree(compat, output.parent / "tokenizer-compat")
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qtype", choices=("Q4_K",), default="Q4_K")
    parser.add_argument("--rows-per-chunk", type=int, default=128)
    args = parser.parse_args(argv)
    result = convert(args.source, args.output, qtype=args.qtype, rows_per_chunk=args.rows_per_chunk)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
