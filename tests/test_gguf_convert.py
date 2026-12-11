import json

import torch
from safetensors.torch import save_file

from tinyinfer.gguf_convert import convert
from tinyinfer.gguf_store import GGUFStore
from tinyinfer.gguf_quant import decode_rows


def test_stream_qwen4_conversion(tmp_path):
    source = tmp_path / "hf"; source.mkdir()
    (source / "config.json").write_text(json.dumps({
        "model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe"}}))
    name = "model.language_model.layers.0.attn.q_proj.weight"
    x = torch.randn((3, 512), dtype=torch.bfloat16) * 0.1
    save_file({name: x, "model.language_model.embed_tokens.weight": torch.randn((4, 256), dtype=torch.bfloat16)},
              str(source / "model.safetensors"))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        name: "model.safetensors", "model.language_model.embed_tokens.weight": "model.safetensors"}}))
    target = tmp_path / "out.gguf"
    convert(source, target, rows_per_chunk=2)
    store = GGUFStore(target)
    assert store.tensor_info(name).qtype == "Q4_K"
    packed = store.get(name)
    assert packed.shape == (3, 288)
    y = decode_rows(packed, "Q4_K", 512, dtype=torch.float32)
    assert (y - x.float()).square().mean() < 0.003
    dense = store.get("model.language_model.embed_tokens.weight")
    assert dense.dtype == torch.bfloat16 and dense.shape == (4, 256)
    assert json.loads(store.metadata["tinyinfer.hf_config"])["model_type"] == "qwen4_moe"
