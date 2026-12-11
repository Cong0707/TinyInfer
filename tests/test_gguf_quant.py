import torch
from tinyinfer.gguf_quant import decode_rows, linear, quantize_q4_k, quantized_row_bytes

def test_q4k_zero():
    raw=torch.zeros((2,144),dtype=torch.uint8)
    y=decode_rows(raw,"Q4_K",256,dtype=torch.float32)
    assert y.shape==(2,256) and torch.equal(y,torch.zeros_like(y))

def test_q5_q6_zero():
    for q,n in (("Q5_K",176),("Q6_K",210)):
        y=decode_rows(torch.zeros((1,n),dtype=torch.uint8),q,256,dtype=torch.float32)
        assert y.shape==(1,256) and torch.equal(y,torch.zeros_like(y))

def test_linear_chunked():
    raw=torch.zeros((3,144),dtype=torch.uint8)
    x=torch.randn(2,256,dtype=torch.float32)
    y=linear(x,raw,"Q4_K",n_values=256,row_chunk=1)
    assert y.shape==(2,3) and torch.equal(y,torch.zeros_like(y))

def test_q4k_encode_decode():
    x = torch.randn((3, 512), dtype=torch.float32) * 0.1
    packed = quantize_q4_k(x)
    assert packed.shape == (3, 288)
    decoded = decode_rows(packed, "Q4_K", 512, dtype=torch.float32)
    mse = (decoded - x).square().mean().item()
    assert mse < 0.002, mse


def test_size():
    assert quantized_row_bytes("Q4_K",256)==144


def test_cuda_kquant_matches_reference():
    if not torch.cuda.is_available():
        return
    from tinyinfer.gguf_quant import _decode_row
    for qtype, block_bytes in (("Q4_K", 144), ("Q5_K", 176), ("Q6_K", 210),
                               ("Q2_K", 84), ("IQ2_XS", 74), ("IQ4_XS", 136)):
        raw = torch.randint(0, 256, (2, 2 * block_bytes), dtype=torch.uint8)
        # Keep both half scales finite and non-zero.
        if qtype == "Q6_K":
            raw[:, 208] = 0
            raw[:, 209] = 60
            raw[:, 418] = 0
            raw[:, 419] = 60
        elif qtype == "Q2_K":
            raw.reshape(2, 2, block_bytes)[:, :, 80:84] = torch.tensor([0, 44, 0, 40])
        elif qtype.startswith("IQ"):
            raw.reshape(2, 2, block_bytes)[:, :, :2] = torch.tensor([0, 44])
        else:
            raw[:, 0] = 0
            raw[:, 1] = 60
            raw[:, 2] = 0
            raw[:, 3] = 60
            raw[:, block_bytes] = 0
            raw[:, block_bytes + 1] = 60
            raw[:, block_bytes + 2] = 0
            raw[:, block_bytes + 3] = 60
        x = torch.randn((1, 512), device="cuda", dtype=torch.float32)
        w = raw.cuda()
        got = linear(x, w, qtype, n_values=512)
        ref_w = torch.stack([_decode_row(bytes(row.tolist()), qtype, 512) for row in raw])
        want = x.cpu() @ ref_w.t()
        assert torch.allclose(got.cpu(), want, atol=2e-4, rtol=2e-4), (qtype, got.cpu(), want)


def test_fused_decode_experts_with_mixed_slot_layout():
    if not torch.cuda.is_available():
        return
    from tinyinfer.gguf_triton import expert_decode
    from tinyinfer.loading import TensorSlot, VramSlotCache

    rng = torch.Generator().manual_seed(234)
    gate_up = quantize_q4_k(torch.randn(3 * 512, 256, generator=rng) * 0.05).view(3, 512, -1)
    down = quantize_q4_k(torch.randn(3 * 256, 256, generator=rng) * 0.05).view(3, 256, -1)
    gate_bytes, down_bytes = gate_up[0].numel(), down[0].numel()
    layout = {
        "gate_up": TensorSlot("gate_up", 0, gate_bytes, (512, 144), "U8"),
        "down": TensorSlot("down", gate_bytes, down_bytes, (256, 144), "U8"),
    }
    payloads = {e: bytearray(torch.cat((gate_up[e].flatten(), down[e].flatten())).numpy().tobytes())
                for e in (0, 1, 2)}
    cache = VramSlotCache(4, gate_bytes + down_bytes + 256, device="cuda", slot_arena=True,
                          payload_bytes=lambda layer, expert: len(payloads[expert]))
    experts = [2, 0, 1]
    cache.ensure(0, experts, lambda layer, missing: {e: payloads[e] for e in missing})
    indices = cache.acquire_ready(0, experts)
    cache.wait_ready(indices)
    x = (torch.randn((1, 256), generator=rng) * 0.05).cuda()
    weights = torch.tensor([[0.5, 0.3, 0.2]], device="cuda")
    want = []
    for route, e in enumerate(experts):
        gate, up = linear(x, gate_up[e].cuda(), "Q4_K", n_values=256).chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate) * up
        z = linear(h, down[e].cuda(), "Q4_K", n_values=256)
        want.append(z * weights[0, route])
    got = expert_decode(x, cache._arena[0], torch.tensor(indices, device="cuda"), weights,
                        layout, {"gate_up": "Q4_K", "down": "Q4_K"}, 256)
    torch.testing.assert_close(got, torch.stack(want).sum(0), rtol=1e-4, atol=1e-5)
    cache.release_many(0, experts)
    cache.synchronize()
