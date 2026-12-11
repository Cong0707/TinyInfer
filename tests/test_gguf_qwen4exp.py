from types import SimpleNamespace

import torch
from torch import nn

from tinyinfer.gguf_qwen4exp import GGUFQwen4ExpModel
from tinyinfer.gguf_quant import quantize_q4_k
from tinyinfer.resources import _layer_of


class _Store:
    def __init__(self, tensors):
        self.tensors = tensors

    def tensor_info(self, name):
        return self.tensors[name][0]

    def get(self, name):
        return self.tensors[name][1]

    def get_rows(self, name, first, count):
        return self.tensors[name][1][first:first + count]


class _Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(256, device="meta"))


class _Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.hc_norm = _Norm()
        self.input_mix_weight_down = nn.Linear(256, 256, bias=False, device="meta")
        self.input_mix_weight_up = nn.Linear(256, 256, bias=False, device="meta")

    def forward(self, x):
        return self.input_mix_weight_up(self.input_mix_weight_down(x))


def test_canonical_gguf_block_names_keep_their_layer_numbers():
    assert _layer_of("blk.0.ffn_gate_exps.weight") == 0
    assert _layer_of("blk.39.attn_output.weight") == 39


def test_value_head_reorder_round_trips_grouped_tiled_order():
    model = GGUFQwen4ExpModel.__new__(GGUFQwen4ExpModel)
    model.cfg = {"linear_num_key_heads": 2, "linear_num_value_heads": 6}
    grouped = torch.arange(8).view(1, 8)

    tiled = model._reorder(grouped, 1, prefix=2, to_tiled=True)
    restored = model._reorder(tiled, 1, prefix=2)

    assert tiled.tolist() == [[0, 1, 2, 5, 3, 6, 4, 7]]
    assert torch.equal(restored, grouped)


def test_mxfp4_expert_slot_uses_raw_byte_dtype():
    from tinyinfer.gguf_store import GGUFTensorInfo, GGUFStore

    name = "blk.0.ffn_gate_exps.weight"
    info = GGUFTensorInfo(name, (2, 32), "MXFP4", 39, 34, "model.gguf", 64, (2, 17))
    store = GGUFStore.__new__(GGUFStore)
    store._infos = {name: info}
    store._packed_expert_blobs = {}
    store._packed_expert_specs = [{"name": "blk.{layer}.ffn_gate_exps.weight",
                                   "count": 2, "short": "gate"}]

    blob = store.expert_blob(0, 1)

    assert blob.tensors["gate"].dtype == "U8"
    assert blob.tensors["gate"].nbytes == 17


def test_output_mixer_keeps_compressed_gguf_linear_weights():
    from tinyinfer.gguf_store import GGUFTensorInfo

    generator = torch.Generator().manual_seed(17)
    down = quantize_q4_k(torch.randn(256, 256, generator=generator) * 0.03)
    up = quantize_q4_k(torch.randn(256, 256, generator=generator) * 0.03)
    tensors = {
        "output_hc_norm.weight": (GGUFTensorInfo(
            "output_hc_norm.weight", (256,), "F32", 0, 1024, "model.gguf", 0, (256,)),
            torch.ones(256, dtype=torch.float32)),
        "output_hc_down.weight": (GGUFTensorInfo(
            "output_hc_down.weight", (256, 256), "Q4_K", 12, down.numel(), "model.gguf", 1024,
            tuple(down.shape)), down),
        "output_hc_up.weight": (GGUFTensorInfo(
            "output_hc_up.weight", (256, 256), "Q4_K", 12, up.numel(), "model.gguf", 1024 + down.numel(),
            tuple(up.shape)), up),
    }
    model = GGUFQwen4ExpModel.__new__(GGUFQwen4ExpModel)
    model.store = _Store(tensors)
    mixer = _Mixer()
    model._skeleton = lambda: SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(hyper_connection_mixer=mixer)))

    output = model.collapse(torch.randn(2, 256))

    assert output.shape == (2, 256)
    assert torch.isfinite(output).all()
    assert mixer.input_mix_weight_down.qtype == "Q4_K"
    assert mixer.input_mix_weight_up.qtype == "Q4_K"
