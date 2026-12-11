import json
import struct

import torch
from torch import nn

from tinyinfer.adapters import open_adapter
from tinyinfer.gguf_model import GGUFLinear, GGUFQwen4Layer
from tinyinfer.gguf_quant import quantize_q4_k


def string(x):
    b=x.encode(); return struct.pack("<Q",len(b))+b

def meta(k,v):
    return string(k)+struct.pack("<I",8)+string(v)

def test_open_qwen4_gguf_adapter(tmp_path):
    cfg={"model_type":"qwen4_moe","vocab_size":32,"hidden_size":256,"num_hidden_layers":2,
         "num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"num_experts":8,
         "num_experts_per_tok":2,"moe_intermediate_size":128,"tie_word_embeddings":False,
         "text_config":{"model_type":"qwen4_moe","vocab_size":32,"hidden_size":256,
         "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,
         "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":128}}
    md=(meta("general.architecture","qwen4_moe")+meta("tinyinfer.tensor_layout","hf")+
        meta("tinyinfer.hf_config",json.dumps(cfg)))
    p=tmp_path/"qwen4.gguf"
    embed="model.language_model.embed_tokens.weight"
    head="lm_head.weight"
    specs=[]
    for name, offset in ((embed,0),(head,32*256*2)):
        specs.append(string(name)+struct.pack("<IQQIQ",2,256,32,30,offset))
    prefix=b"GGUF"+struct.pack("<IQQ",3,2,3)+md+b"".join(specs)
    data_start=(len(prefix)+31)//32*32
    payload=bytes(2*32*256*2)
    p.write_bytes(prefix+bytes(data_start-len(prefix))+payload)
    adapter=open_adapter(p)
    assert adapter.name=="qwen4_moe_gguf"
    assert adapter.family=="qwen4_moe"
    assert adapter.n_layers==2
    assert adapter.load_config().dim==256

class _Store:
    def __init__(self, name, packed):
        self.weight_map = {name: "weights.gguf"}
        self.packed = packed
    def tensor_nbytes(self, name):
        return self.packed.numel()
    def get(self, name):
        return self.packed
    def read_into(self, name, destination):
        destination.copy_(self.packed.flatten())
    def tensor_view(self, name, destination):
        return destination.view_as(self.packed)

def test_gguf_layer_materializes_compressed_weight_for_ring():
    name = "model.language_model.layers.0.proj.weight"
    source = nn.Linear(256, 4, bias=False, device="meta")
    qweight = torch.randn(4, 256, dtype=torch.float32) * 0.1
    packed = quantize_q4_k(qweight)
    store = _Store(name, packed)
    module = nn.Module()
    module.proj = GGUFLinear(source, "Q4_K", packed.numel())
    layer = GGUFQwen4Layer(module, store, 0, "model.language_model.layers.0.", "linear_attention")
    paths = layer._weight_paths()
    assert len(paths) == 1 and paths[0][1] == "packed_weight"
    assert layer.weight_bytes() == [packed.numel()]
    slab = torch.empty(packed.numel(), dtype=torch.uint8)
    layer.materialize_into(slab, [(0, packed.numel())])
    assert torch.equal(module.proj.packed_weight, packed)
    y = module.proj(torch.randn(2, 256))
    assert y.shape == (2, 4)
