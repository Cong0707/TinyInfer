"""Fused GGML block decoding and linear projection on CUDA."""
from __future__ import annotations

import torch

from .gguf_codebooks import device_codebook
from .gguf_quant import QUANT_FORMATS, quantized_row_bytes

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

if triton is not None:
    @triton.jit
    def _uint(bb, offset, mask, SIZE: tl.constexpr):
        value = tl.load(bb + offset, mask, 0).to(tl.int32)
        for j in tl.static_range(1, SIZE):
            value |= tl.load(bb + offset + j, mask, 0).to(tl.int32) << (8 * j)
        return value

    @triton.jit
    def _half(bb, offset, mask):
        return _uint(bb, offset, mask, 2).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)

    @triton.jit
    def _even_signs(signs):
        parity = signs ^ (signs >> 4)
        parity ^= parity >> 2
        parity ^= parity >> 1
        return signs | ((parity & 1) << 7)

    @triton.jit
    def _unpack(wb, k, mask, TABLE, QTYPE: tl.constexpr, WIDTH: tl.constexpr, BYTES: tl.constexpr):
        block = k // WIDTH
        local = k % WIDTH
        bb = wb + block * BYTES
        if QTYPE == 10:
            scales = _uint(bb, local // 16, mask, 1)
            qs = _uint(bb, 16 + (local // 128) * 32 + local % 32, mask, 1)
            q = (qs >> (2 * (local // 32 % 4))) & 3
            w = _half(bb, 80, mask) * (scales & 15) * q - _half(bb, 82, mask) * (scales >> 4)
        elif QTYPE == 11:
            group = local // 16
            low = (_uint(bb, 96 + group % 8, mask, 1) >> (4 * (group // 8))) & 15
            high = (_uint(bb, 104 + group % 4, mask, 1) >> (2 * (group // 4))) & 3
            qs = _uint(bb, 32 + (local // 128) * 32 + local % 32, mask, 1)
            sign = _uint(bb, local % 32, mask, 1)
            q = ((qs >> (2 * (local // 32 % 4))) & 3) - (4 * (1 - ((sign >> (local // 32)) & 1)))
            w = _half(bb, 108, mask) * ((low | (high << 4)) - 32) * q
        elif QTYPE == 12:
            bb = wb + block * 144
            group = local // 32
            a = tl.load(bb + 4 + group + tl.where(group < 4, 0, 4), mask=mask, other=0).to(tl.uint32)
            s_hi = tl.load(bb + 4 + group - 4, mask=mask & (group >= 4), other=0).to(tl.uint32)
            m_hi = tl.load(bb + 4 + group, mask=mask & (group >= 4), other=0).to(tl.uint32)
            sc = tl.where(group < 4, a & 63, (a & 15) | ((s_hi >> 6) << 4))
            mn = tl.where(group < 4, tl.load(bb + 8 + group, mask=mask, other=0).to(tl.uint32) & 63, (a >> 4) | ((m_hi >> 6) << 4))
            d = tl.load(bb.to(tl.pointer_type(tl.float16)), mask=mask, other=0).to(tl.float32)
            dm = tl.load((bb + 2).to(tl.pointer_type(tl.float16)), mask=mask, other=0).to(tl.float32)
            qi = (local // 64) * 32 + local % 32
            q = tl.load(bb + 16 + qi, mask=mask, other=0).to(tl.uint32)
            q = tl.where((group & 1) == 0, q & 15, q >> 4)
            w = d * sc.to(tl.float32) * q.to(tl.float32) - dm * mn.to(tl.float32)
        elif QTYPE == 13:
            bb = wb + block * 176
            group = local // 32
            a = tl.load(bb + 4 + group + tl.where(group < 4, 0, 4), mask=mask, other=0).to(tl.uint32)
            s_hi = tl.load(bb + 4 + group - 4, mask=mask & (group >= 4), other=0).to(tl.uint32)
            m_hi = tl.load(bb + 4 + group, mask=mask & (group >= 4), other=0).to(tl.uint32)
            sc = tl.where(group < 4, a & 63, (a & 15) | ((s_hi >> 6) << 4))
            mn = tl.where(group < 4, tl.load(bb + 8 + group, mask=mask, other=0).to(tl.uint32) & 63, (a >> 4) | ((m_hi >> 6) << 4))
            d = tl.load(bb.to(tl.pointer_type(tl.float16)), mask=mask, other=0).to(tl.float32)
            dm = tl.load((bb + 2).to(tl.pointer_type(tl.float16)), mask=mask, other=0).to(tl.float32)
            qi = (local // 64) * 32 + local % 32
            lo = tl.load(bb + 48 + qi, mask=mask, other=0).to(tl.uint32)
            hi = tl.load(bb + 16 + (local % 32), mask=mask, other=0).to(tl.uint32)
            q4 = tl.where((group & 1) == 0, lo & 15, lo >> 4)
            q5 = q4 + tl.where((hi & (1 << group)) != 0, 16, 0)
            w = d * sc.to(tl.float32) * q5.to(tl.float32) - dm * mn.to(tl.float32)
        elif QTYPE == 14:
            bb = wb + block * 210
            quad = (local % 128) // 32
            j = local % 32
            qli = tl.where((quad & 1) == 0, j, j + 32)
            segment = local // 128
            ql = tl.load(bb + segment * 64 + qli, mask=mask, other=0).to(tl.uint32)
            ql = tl.where(quad < 2, ql & 15, ql >> 4)
            qh = tl.load(bb + 128 + segment * 32 + j, mask=mask, other=0).to(tl.uint32)
            q = ql | (((qh >> (2 * quad)) & 3) << 4)
            sc_u8 = tl.load(bb + 192 + segment * 8 + (j // 16) + 2 * quad, mask=mask, other=0).to(tl.int32)
            sc = tl.where(sc_u8 >= 128, sc_u8 - 256, sc_u8)
            d = tl.load((bb + 208).to(tl.pointer_type(tl.float16)), mask=mask, other=0).to(tl.float32)
            w = d * sc.to(tl.float32) * (q.to(tl.float32) - 32.0)
        elif QTYPE == 2 or QTYPE == 3 or QTYPE == 6 or QTYPE == 7:
            offset: tl.constexpr = 4 if QTYPE == 3 or QTYPE == 7 else 2
            if QTYPE == 6 or QTYPE == 7:
                high = (_uint(bb, offset + local // 8, mask, 1) >> (local % 8)) & 1
                nibble = _uint(bb, offset + 4 + local % 16, mask, 1)
            else:
                high = 0
                nibble = _uint(bb, offset + local % 16, mask, 1)
            q = ((nibble >> (4 * (local // 16))) & 15) | (high << 4)
            if QTYPE == 3 or QTYPE == 7:
                w = _half(bb, 0, mask) * q + _half(bb, 2, mask)
            else:
                zero: tl.constexpr = 32 if QTYPE == 6 else 16
                w = _half(bb, 0, mask) * (q - zero // 2)
        elif QTYPE == 8 or QTYPE == 9 or QTYPE == 15:
            if QTYPE == 15:
                scale = _uint(bb, 0, mask, 4).to(tl.float32, bitcast=True)
            else:
                scale = _half(bb, 0, mask)
            offset: tl.constexpr = 2 if QTYPE == 8 else 4
            q = _uint(bb, offset + local, mask, 1).to(tl.int8).to(tl.float32)
            w = scale * q
        elif QTYPE == 19 or QTYPE == 29:
            lane = local // 8
            if QTYPE == 29:
                bits = 0
                for i in tl.static_range(4):
                    bits |= (_uint(bb, 48 + 2 * i, mask, 2) >> 12) << (4 * i)
                d = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                aux = _uint(bb, 32 + lane // 2, mask, 1) >> (4 * (lane % 2))
                scale = (_uint(bb, 48 + (lane // 8) * 2, mask, 2) >> (3 * (lane // 2 % 4))) & 7
                code = _uint(bb, lane, mask, 1) | ((aux & 7) << 8)
                negative = (aux & 8) != 0
            else:
                d = _half(bb, 0, mask)
                aux = _uint(bb, 34 + 2 * (lane // 4), mask, 2)
                scale = (aux >> 12) & 7
                code = _uint(bb, 2 + lane, mask, 1) | (((aux >> (3 * (lane % 4))) & 7) << 8)
                negative = (aux & 0x8000) != 0
            value = tl.load(TABLE + code * 8 + local % 8, mask, 0).to(tl.float32)
            w = d * (2 * scale + 1) * (value + tl.where(negative, -0.125, 0.125))
        elif QTYPE == 16 or QTYPE == 17 or QTYPE == 22:
            group = local // 32
            lane = local // 8 % 4
            if QTYPE == 16:
                aux = _uint(bb, 6 + 8 * group, mask, 4).to(tl.uint32)
                code = _uint(bb, 2 + 8 * group + lane, mask, 1)
                signs = _even_signs((aux >> (7 * lane)) & 127)
                scale = aux >> 28
            elif QTYPE == 17:
                word = _uint(bb, 2 + 2 * (local // 8), mask, 2)
                code = word & 511
                signs = _even_signs(word >> 9)
                scale = (_uint(bb, 66 + group, mask, 1) >> (4 * (lane // 2))) & 15
            else:
                hi = (_uint(bb, 66 + group, mask, 1) >> (2 * lane)) & 3
                code = _uint(bb, 2 + local // 8, mask, 1) | (hi << 8)
                signs = _uint(bb, 34 + local // 8, mask, 1)
                scale = (_uint(bb, 74 + group, mask, 1) >> (4 * (lane // 2))) & 15
            value = tl.load(TABLE + 8 * code + local % 8, mask, 0).to(tl.float32)
            value = tl.where(((signs >> (local % 8)) & 1) == 0, value, -value)
            w = _half(bb, 0, mask) * (scale + 0.5) * 0.25 * value
        elif QTYPE == 18 or QTYPE == 21:
            group = local // 32
            code = _uint(bb, 2 + local // 4, mask, 1)
            if QTYPE == 18:
                aux = _uint(bb, 66 + 4 * group, mask, 4).to(tl.uint32)
                signs = _even_signs((aux >> (7 * (local // 8 % 4))) & 127)
                factor = ((aux >> 28) + 0.5) * 0.5
            else:
                hi = (_uint(bb, 66 + group, mask, 1) >> (local // 4 % 8)) & 1
                code |= hi << 8
                signs = _uint(bb, 74 + local // 8, mask, 1)
                scale = (_uint(bb, 106 + group // 2, mask, 1) >> (4 * (group % 2))) & 15
                factor = 1 + 2 * scale
            value = tl.load(TABLE + 4 * code + local % 4, mask, 0).to(tl.float32)
            value = tl.where(((signs >> (local % 8)) & 1) == 0, value, -value)
            w = _half(bb, 0, mask) * factor * value
        elif QTYPE == 20 or QTYPE == 23:
            group = local // 32
            if QTYPE == 23:
                low = (_uint(bb, 4 + group // 2, mask, 1) >> (4 * (group % 2))) & 15
                high = (_uint(bb, 2, mask, 2) >> (2 * group)) & 3
                scale = (low | (high << 4)) - 32
                offset = 8 + 16 * group
            else:
                scale = 1
                offset = 2
            q = (_uint(bb, offset + local % 16, mask, 1) >> (4 * (local // 16 % 2))) & 15
            w = _half(bb, 0, mask) * scale * tl.load(TABLE + q, mask, 0).to(tl.float32)
        else:
            if QTYPE == 39:
                exp = _uint(bb, 0, mask, 1)
                bits = tl.where(exp < 2, 0x00200000 << exp, (exp - 1) << 23)
                factor = bits.to(tl.float32, bitcast=True)
                offset = 1 + local % 16
                shift = 4 * (local // 16)
            else:
                raw = _uint(bb, local // 16, mask, 1)
                exp = (raw >> 3) & 15
                man = raw & 7
                factor = tl.where(exp == 0, man * 0.0009765625,
                                  (1.0 + man * 0.125) * tl.exp2(exp - 8.0))
                factor = tl.where(raw == 127, 0.0, factor)
                offset = 4 + (local // 16) * 8 + local % 8
                shift = 4 * (local // 8 % 2)
            q = (_uint(bb, offset, mask, 1) >> shift) & 15
            w = factor * tl.load(TABLE + q, mask, 0).to(tl.float32)
        return w

    @triton.jit
    def _linear_kernel(X, W, Y, BIAS, TABLE, K: tl.constexpr, N: tl.constexpr,
                       WB: tl.constexpr, QTYPE: tl.constexpr, WIDTH: tl.constexpr,
                       BYTES: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                       HAS_BIAS: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        token = tl.program_id(1)
        k = tl.arange(0, BK)
        mask = (rows[:, None] < N) & (k[None, :] < K)
        w = _unpack(W + rows[:, None] * WB, k[None, :], mask,
                    TABLE, QTYPE, WIDTH, BYTES)
        x = tl.load(X + token * K + k, k < K, 0).to(tl.float32)
        acc = tl.sum(x[None, :] * w, 1)
        if HAS_BIAS:
            acc += tl.load(BIAS + rows, rows < N, 0).to(tl.float32)
        tl.store(Y + token * N + rows, acc, rows < N)

    @triton.jit
    def _expert_gate_up(X, ARENA, SLOTS, Y, G_TABLE, U_TABLE,
                        K: tl.constexpr, N: tl.constexpr, CAPACITY: tl.constexpr,
                        GO: tl.constexpr, UO: tl.constexpr, GB: tl.constexpr, UB: tl.constexpr,
                        GT: tl.constexpr, GW: tl.constexpr, GS: tl.constexpr,
                        UT: tl.constexpr, UW: tl.constexpr, US: tl.constexpr, BK: tl.constexpr):
        row, route = tl.program_id(0), tl.program_id(1)
        slot = tl.load(SLOTS + route).to(tl.int64)
        base = ARENA + slot * CAPACITY
        k = tl.arange(0, BK)
        mask = k < K
        x = tl.load(X + k, mask, 0).to(tl.float32)
        g = _unpack(base + GO + row * GB, k, mask, G_TABLE, GT, GW, GS)
        u = _unpack(base + UO + row * UB, k, mask, U_TABLE, UT, UW, US)
        gate = tl.sum(x * g, 0).to(Y.dtype.element_ty).to(tl.float32)
        up = tl.sum(x * u, 0).to(Y.dtype.element_ty).to(tl.float32)
        activated = (gate * tl.sigmoid(gate)).to(Y.dtype.element_ty).to(tl.float32)
        tl.store(Y + route * N + row, activated * up)

    @triton.jit
    def _expert_down(X, ARENA, SLOTS, WEIGHTS, Y, TABLE, K: tl.constexpr, N: tl.constexpr,
                     CAPACITY: tl.constexpr, OFFSET: tl.constexpr, WB: tl.constexpr,
                     QT: tl.constexpr, QW: tl.constexpr, QS: tl.constexpr, BK: tl.constexpr):
        row, route = tl.program_id(0), tl.program_id(1)
        slot = tl.load(SLOTS + route).to(tl.int64)
        k = tl.arange(0, BK)
        mask = k < K
        w = _unpack(ARENA + slot * CAPACITY + OFFSET + row * WB, k, mask, TABLE, QT, QW, QS)
        x = tl.load(X + route * K + k, mask, 0).to(tl.float32)
        out = tl.sum(x * w, 0).to(Y.dtype.element_ty).to(tl.float32)
        tl.store(Y + route * N + row, out * tl.load(WEIGHTS + route).to(tl.float32))

    @triton.jit
    def _rows_kernel(W, IDS, Y, TABLE, N: tl.constexpr, K: tl.constexpr, WB: tl.constexpr,
                     QTYPE: tl.constexpr, WIDTH: tl.constexpr, BYTES: tl.constexpr, BK: tl.constexpr):
        row = tl.program_id(0)
        idx = tl.load(IDS + row).to(tl.int64)
        k = tl.arange(0, BK)
        valid = (idx >= 0) & (idx < N)
        # Device assertion catches bad indices even when captured in a graph.
        tl.device_assert(valid, "GGUF row index out of bounds")
        values = _unpack(W + idx * WB, k, (k < K) & valid, TABLE, QTYPE, WIDTH, BYTES)
        tl.store(Y + row * K + k, values, k < K)


def _geometry(packed, qtype, n_values):
    qtype = qtype.upper()
    size = quantized_row_bytes(qtype, n_values)
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != size or not packed.is_contiguous():
        raise ValueError(f"{qtype} expects contiguous uint8 weights with {size} bytes per row")
    return QUANT_FORMATS[qtype]


def _table(qtype, packed):
    if qtype.upper().startswith("IQ") or qtype.upper() in ("MXFP4", "NVFP4"):
        return device_codebook(qtype.upper(), packed.device)
    return packed


def linear(x: torch.Tensor, packed: torch.Tensor, qtype: str, n_values: int, bias=None):
    if triton is None or x.device.type != "cuda" or x.device != packed.device:
        return None
    qid, width, size = _geometry(packed, qtype, n_values)
    flat = x.reshape(-1, n_values).contiguous()
    rows = packed.shape[0]
    y = torch.empty((flat.shape[0], rows), device=x.device, dtype=x.dtype)
    if y.numel():
        b = bias.contiguous() if bias is not None else y
        bm = 4 if n_values <= 2048 else 2
        _linear_kernel[((rows + bm - 1) // bm, flat.shape[0])](
            flat, packed, y, b, _table(qtype, packed), n_values, rows, packed.shape[1],
            qid, width, size, triton.next_power_of_2(n_values), bm, bias is not None,
            num_warps=4)
    return y.view(*x.shape[:-1], rows)


def expert_decode(x, arena, slot_ids, weights, layout, qtypes, width):
    """Evaluate the selected SiLU experts on one token using their leased arena rows."""
    gate_name = "gate_up" if "gate_up" in layout else "gate"
    up_name = "gate_up" if gate_name == "gate_up" else "up"
    gate, up, down = layout[gate_name], layout[up_name], layout["down"]
    gtype, utype, dtype = qtypes[gate_name], qtypes[up_name], qtypes["down"]
    k = x.shape[-1]
    up_offset = up.dest_offset + (width * up.shape[1] if up_name == "gate_up" else 0)
    weights = weights.contiguous()
    routes = weights.numel()
    work = x.new_empty((routes, width))
    out = x.new_empty((routes, k))
    _expert_gate_up[(width, routes)](
        x, arena, slot_ids, work, _table(gtype, arena), _table(utype, arena), k, width,
        arena.shape[1], gate.dest_offset, up_offset, gate.shape[1], up.shape[1],
        *QUANT_FORMATS[gtype], *QUANT_FORMATS[utype], triton.next_power_of_2(k), num_warps=4)
    _expert_down[(k, routes)](
        work, arena, slot_ids, weights, out, _table(dtype, arena), width, k, arena.shape[1],
        down.dest_offset, down.shape[1], *QUANT_FORMATS[dtype],
        triton.next_power_of_2(width), num_warps=4)
    return out.sum(0, keepdim=True)


def selected_rows(packed, qtype, n_values, ids, dtype):
    qid, width, size = _geometry(packed, qtype, n_values)
    y = torch.empty((*ids.shape, n_values), dtype=dtype, device=packed.device)
    if ids.numel():
        _rows_kernel[(ids.numel(),)](packed, ids.contiguous(), y, _table(qtype, packed),
                                     packed.shape[0], n_values, packed.shape[1], qid, width, size,
                                     triton.next_power_of_2(n_values), num_warps=4)
    return y
