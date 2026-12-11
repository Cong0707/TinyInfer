"""CPU reference and CUDA dispatch for packed GGML weights."""
from __future__ import annotations

import struct
from functools import partial
from typing import Iterable

import torch

from .gguf_codebooks import codebook
from .gguf_store import _QBLOCK


def _half(buf: bytes, off: int) -> float:
    return float(struct.unpack_from("<e", buf, off)[0])


def _scale_min(scales: bytes, j: int) -> tuple[int, int]:
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)


def _q4k(block: bytes) -> list[float]:
    d, dm = _half(block, 0), _half(block, 2)
    scales = block[4:16]
    qs = block[16:144]
    out: list[float] = []
    iscale = 0
    for off in range(0, 128, 32):
        s1, m1 = _scale_min(scales, iscale)
        s2, m2 = _scale_min(scales, iscale + 1)
        out.extend(d * s1 * (q & 15) - dm * m1 for q in qs[off:off + 32])
        out.extend(d * s2 * (q >> 4) - dm * m2 for q in qs[off:off + 32])
        iscale += 2
    return out


def _q5k(block: bytes) -> list[float]:
    d, dm = _half(block, 0), _half(block, 2)
    scales = block[4:16]
    qh, qs = block[16:48], block[48:176]
    out: list[float] = []
    iscale, mask1, mask2 = 0, 1, 2
    for off in range(0, 128, 32):
        s1, m1 = _scale_min(scales, iscale)
        s2, m2 = _scale_min(scales, iscale + 1)
        out.extend(d * s1 * ((qs[off + i] & 15) + (16 if qh[i] & mask1 else 0)) - dm * m1 for i in range(32))
        out.extend(d * s2 * ((qs[off + i] >> 4) + (16 if qh[i] & mask2 else 0)) - dm * m2 for i in range(32))
        iscale += 2
        mask1 <<= 2
        mask2 <<= 2
    return out


def _q6k(block: bytes) -> list[float]:
    ql, qh, raw_scales, d = block[:128], block[128:192], block[192:208], _half(block, 208)
    scales = [x if x < 128 else x - 256 for x in raw_scales]
    out = [0.0] * 256
    for n in range(0, 256, 128):
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32
            out[n + l] = d * scales[is_ + 0] * q1
            out[n + l + 32] = d * scales[is_ + 2] * q2
            out[n + l + 64] = d * scales[is_ + 4] * q3
            out[n + l + 96] = d * scales[is_ + 6] * q4
        ql, qh, scales = ql[64:], qh[32:], scales[8:]
    return out


def _q2k(block: bytes) -> list[float]:
    d, minimum = struct.unpack_from("<ee", block, 80)
    out = []
    for i in range(256):
        scale = block[i // 16]
        q = (block[16 + (i // 128) * 32 + i % 32] >> (2 * (i // 32 % 4))) & 3
        out.append(d * (scale & 15) * q - minimum * (scale >> 4))
    return out


def _q3k(block: bytes) -> list[float]:
    d = _half(block, 108)
    out = []
    for i in range(256):
        group = i // 16
        low = (block[96 + group % 8] >> (4 * (group // 8))) & 15
        high = (block[104 + group % 4] >> (2 * (group // 4))) & 3
        q = (block[32 + (i // 128) * 32 + i % 32] >> (2 * (i // 32 % 4))) & 3
        if not block[i % 32] & (1 << (i // 32)):
            q -= 4
        out.append(d * ((low | high << 4) - 32) * q)
    return out


def _q8(block: bytes, qtype: str) -> list[float]:
    if qtype == "Q8_K":
        d, = struct.unpack_from("<f", block)
        values = struct.unpack_from("<256b", block, 4)
    else:
        d = _half(block, 0)
        values = struct.unpack_from("<32b", block, 2 if qtype == "Q8_0" else 4)
    return [d * value for value in values]


def _q4q5(block: bytes, *, bits: int, affine: bool) -> list[float]:
    d = _half(block, 0)
    minimum = _half(block, 2) if affine else 0.0
    offset = 4 if affine else 2
    high = 0
    if bits == 5:
        high, = struct.unpack_from("<I", block, offset)
        offset += 4
    zero = 0 if affine else 1 << (bits - 1)
    out = []
    for i in range(32):
        q = (block[offset + i % 16] >> (4 * (i // 16))) & 15
        q |= ((high >> i) & 1) << 4
        out.append(d * (q - zero) + minimum)
    return out


def _iq1(block: bytes, qtype: str) -> list[float]:
    grid = codebook(qtype)
    out = []
    if qtype == "IQ1_M":
        scales = struct.unpack_from("<4H", block, 48)
        bits = sum((word >> 12) << (4 * i) for i, word in enumerate(scales))
        d = _half(bits.to_bytes(2, "little"), 0)
    else:
        d = _half(block, 0)
    for lane in range(32):
        if qtype == "IQ1_M":
            aux = block[32 + lane // 2] >> (4 * (lane % 2))
            scale = (scales[lane // 8] >> (3 * (lane // 2 % 4))) & 7
            code = block[lane] | ((aux & 7) << 8)
            delta = -0.125 if aux & 8 else 0.125
        else:
            aux, = struct.unpack_from("<H", block, 34 + 2 * (lane // 4))
            scale = (aux >> 12) & 7
            code = block[2 + lane] | (((aux >> (3 * (lane % 4))) & 7) << 8)
            delta = -0.125 if aux & 0x8000 else 0.125
        factor = d * (2 * scale + 1)
        out.extend(factor * (grid[8 * code + j] + delta) for j in range(8))
    return out


def _iq2(block: bytes, qtype: str) -> list[float]:
    d = _half(block, 0)
    grid = codebook(qtype)
    out = []
    for group in range(8):
        for lane in range(4):
            index = 4 * group + lane
            if qtype == "IQ2_XXS":
                aux, = struct.unpack_from("<I", block, 6 + 8 * group)
                code = block[2 + 8 * group + lane]
                sign = (aux >> (7 * lane)) & 127
                scale = aux >> 28
            elif qtype == "IQ2_XS":
                word, = struct.unpack_from("<H", block, 2 + 2 * index)
                code, sign = word & 511, word >> 9
                scale = (block[66 + group] >> (4 * (lane // 2))) & 15
            else:
                code = block[2 + index] | (((block[66 + group] >> (2 * lane)) & 3) << 8)
                sign = block[34 + index]
                scale = (block[74 + group] >> (4 * (lane // 2))) & 15
            if qtype != "IQ2_S":
                sign |= (sign.bit_count() & 1) << 7
            factor = d * (scale + 0.5) * 0.25
            out.extend((-factor if sign & (1 << j) else factor) * grid[8 * code + j]
                       for j in range(8))
    return out


def _iq3(block: bytes, qtype: str) -> list[float]:
    d = _half(block, 0)
    grid = codebook(qtype)
    out = []
    for group in range(8):
        if qtype == "IQ3_XXS":
            aux, = struct.unpack_from("<I", block, 66 + 4 * group)
            factor = d * ((aux >> 28) + 0.5) * 0.5
        else:
            scale = (block[106 + group // 2] >> (4 * (group % 2))) & 15
            factor = d * (1 + 2 * scale)
        for lane in range(4):
            if qtype == "IQ3_XXS":
                sign = (aux >> (7 * lane)) & 127
                sign |= (sign.bit_count() & 1) << 7
            else:
                sign = block[74 + 4 * group + lane]
            for j in range(8):
                part = 2 * lane + j // 4
                code = block[2 + 8 * group + part]
                if qtype == "IQ3_S":
                    code |= ((block[66 + group] >> part) & 1) << 8
                out.append((-factor if sign & (1 << j) else factor) * grid[4 * code + j % 4])
    return out


def _iq4(block: bytes, qtype: str) -> list[float]:
    d = _half(block, 0)
    grid = codebook(qtype)
    if qtype == "IQ4_NL":
        return [d * grid[(block[2 + i % 16] >> (4 * (i // 16))) & 15] for i in range(32)]
    high, = struct.unpack_from("<H", block, 2)
    out = []
    for group in range(8):
        low = (block[4 + group // 2] >> (4 * (group % 2))) & 15
        scale = (low | (((high >> (2 * group)) & 3) << 4)) - 32
        out.extend(d * scale * grid[(block[8 + 16 * group + i % 16] >> (4 * (i // 16))) & 15]
                   for i in range(32))
    return out


def _fp4(block: bytes, qtype: str) -> list[float]:
    grid = codebook(qtype)
    if qtype == "MXFP4":
        factor = 2.0 ** (block[0] - 128)
        return [factor * grid[(block[1 + i % 16] >> (4 * (i // 16))) & 15] for i in range(32)]
    out = []
    for group in range(4):
        raw = block[group]
        exp, mantissa = (raw >> 3) & 15, raw & 7
        factor = (1.0 + mantissa / 8.0) * 2.0 ** (exp - 8) if exp else mantissa * 2.0 ** -10
        if raw == 127:
            factor = 0.0
        out.extend(factor * grid[(block[4 + 8 * group + i % 8] >> (4 * (i // 8))) & 15]
                   for i in range(16))
    return out


_DECODERS = {
    "Q4_0": partial(_q4q5, bits=4, affine=False),
    "Q4_1": partial(_q4q5, bits=4, affine=True),
    "Q5_0": partial(_q4q5, bits=5, affine=False),
    "Q5_1": partial(_q4q5, bits=5, affine=True),
    "Q2_K": _q2k, "Q3_K": _q3k, "Q4_K": _q4k, "Q5_K": _q5k, "Q6_K": _q6k,
    **{q: partial(_q8, qtype=q) for q in ("Q8_0", "Q8_1", "Q8_K")},
    **{q: partial(_iq1, qtype=q) for q in ("IQ1_S", "IQ1_M")},
    **{q: partial(_iq2, qtype=q) for q in ("IQ2_XXS", "IQ2_XS", "IQ2_S")},
    **{q: partial(_iq3, qtype=q) for q in ("IQ3_XXS", "IQ3_S")},
    **{q: partial(_iq4, qtype=q) for q in ("IQ4_NL", "IQ4_XS")},
    **{q: partial(_fp4, qtype=q) for q in ("MXFP4", "NVFP4")},
}
QUANT_FORMATS = {name: (qid, width, size) for qid, (width, size, name) in _QBLOCK.items()
                 if name in _DECODERS}


def _decode_row(row: bytes, qtype: str, n_values: int) -> torch.Tensor:
    qtype = qtype.upper()
    expected = quantized_row_bytes(qtype, n_values)
    if len(row) != expected:
        raise ValueError(f"{qtype}: row has {len(row)} bytes, expected {expected}")
    _, _, size = QUANT_FORMATS[qtype]
    fn = _DECODERS[qtype]
    values: list[float] = []
    for off in range(0, len(row), size):
        values.extend(fn(row[off:off + size]))
    return torch.tensor(values, dtype=torch.float32)


def decode_rows(packed: torch.Tensor, qtype: str, n_values: int, rows: Iterable[int] | None = None, *, dtype=torch.bfloat16, device=None) -> torch.Tensor:
    """Decode only selected matrix rows; the packed matrix stays compressed."""
    expected = quantized_row_bytes(qtype, n_values)
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != expected:
        raise ValueError(f"{qtype} expects uint8 weights with {expected} bytes per row")
    packed = packed.detach().cpu() if packed.device.type != "cpu" else packed
    selected = range(packed.shape[0]) if rows is None else list(rows)
    if not len(selected):
        return torch.empty((0, n_values), dtype=dtype, device=device)
    out = torch.stack([_decode_row(packed[int(i)].contiguous().numpy().tobytes(), qtype, n_values)
                       for i in selected])
    return out.to(device=device, dtype=dtype)


def lookup(packed, qtype, n_values, ids, dtype):
    if packed.device.type == "cuda":
        from .gguf_triton import selected_rows, triton
        if triton is None:
            raise RuntimeError("CUDA GGUF row lookup requires Triton")
        return selected_rows(packed, qtype, n_values, ids.to(packed.device), dtype)
    indices = ids.cpu().reshape(-1)
    unique, reverse = indices.unique(return_inverse=True)
    rows = decode_rows(packed, qtype, n_values, unique.tolist(), dtype=dtype)
    return rows.index_select(0, reverse).view(*ids.shape, n_values)


def linear(x: torch.Tensor, packed: torch.Tensor, qtype: str, *, n_values: int, bias=None, row_chunk: int = 64) -> torch.Tensor:
    """Quantized linear without materialising the complete weight matrix.

    The output rows are processed in bounded chunks. This is the portable reference
    backend used on every device; CUDA kernels may replace it when available.
    """
    if x.shape[-1] != n_values:
        raise ValueError(f"input last dimension {x.shape[-1]} != {n_values}")
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError("packed weights must be uint8 [out, row_bytes]")
    if x.device.type == "cuda" and packed.device.type == "cuda":
        from .gguf_triton import linear as triton_linear
        result = triton_linear(x, packed, qtype, n_values, bias)
        if result is None:
            raise RuntimeError("CUDA GGUF linear requires Triton and weights on the input device")
        return result
    if x.device != packed.device:
        raise ValueError("GGUF linear weights and activations must be on the same device")
    step = max(1, int(row_chunk))
    y = x.new_empty((*x.shape[:-1], packed.shape[0]))
    for start in range(0, packed.shape[0], step):
        end = min(start + step, packed.shape[0])
        weights = decode_rows(packed[start:end], qtype, n_values, dtype=x.dtype)
        y[..., start:end] = torch.nn.functional.linear(x, weights)

    if bias is not None:
        y = y + bias
    return y


def quantized_row_bytes(qtype: str, n_values: int) -> int:
    try:
        _, block, size = QUANT_FORMATS[qtype.upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported GGUF quantization {qtype}") from exc
    if n_values % block:
        raise ValueError(f"{qtype}: n_values must be divisible by {block}")
    return n_values // block * size

def quantize_q4_k(weight: torch.Tensor) -> torch.Tensor:
    """Encode a 2D tensor as standard Q4_K blocks, returning uint8 [rows, K/256*144]."""
    if weight.ndim != 2 or weight.shape[1] % 256:
        raise ValueError("Q4_K quantization expects [rows, K] with K divisible by 256")
    x = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    rows, k = x.shape
    blocks = x.view(rows, k // 256, 8, 32)
    mins = torch.minimum(blocks.amin(dim=-1), torch.zeros((), dtype=x.dtype)) * -1
    scales = (blocks.amax(dim=-1) + mins) / 15.0
    max_scale = scales.amax(dim=-1, keepdim=True)
    max_min = mins.amax(dim=-1, keepdim=True)
    d = max_scale / 63.0
    dm = max_min / 63.0
    qs = torch.where(d > 0, torch.round(scales / d.clamp_min(1e-30)), 0).clamp(0, 63).to(torch.uint8)
    qm = torch.where(dm > 0, torch.round(mins / dm.clamp_min(1e-30)), 0).clamp(0, 63).to(torch.uint8)
    actual_scale = d * qs.to(torch.float32)
    actual_min = dm * qm.to(torch.float32)
    denom = actual_scale[..., None].clamp_min(1e-30)
    levels = torch.round((blocks + actual_min[..., None]) / denom).clamp(0, 15).to(torch.uint8)
    levels = torch.where(actual_scale[..., None] > 0, levels, torch.zeros_like(levels))
    low = levels[:, :, 0::2, :]
    high = levels[:, :, 1::2, :]
    quants = (low | (high << 4)).reshape(rows, k // 256, 128)
    s = qs.to(torch.int32); m = qm.to(torch.int32)
    sb = torch.zeros((rows, k // 256, 12), dtype=torch.uint8)
    sb[:, :, 0:4] = s[:, :, 0:4].to(torch.uint8)
    sb[:, :, 4:8] = m[:, :, 0:4].to(torch.uint8)
    for j in range(4, 8):
        sb[:, :, j + 4] = ((s[:, :, j] & 15) | ((m[:, :, j] & 15) << 4)).to(torch.uint8)
        sb[:, :, j - 4] |= ((s[:, :, j] >> 4) << 6).to(torch.uint8)
        sb[:, :, j] |= ((m[:, :, j] >> 4) << 6).to(torch.uint8)
    half_d = d.squeeze(-1).to(torch.float16).contiguous().view(torch.uint8).view(rows, k // 256, 2)
    half_dm = dm.squeeze(-1).to(torch.float16).contiguous().view(torch.uint8).view(rows, k // 256, 2)
    packed = torch.cat((half_d, half_dm, sb, quants), dim=-1)
    return packed.reshape(rows, -1).contiguous()
