import struct
from pathlib import Path

import torch

from tinyinfer.gguf_store import GGUFStore


def s_(x):
    b=x.encode(); return struct.pack("<Q",len(b))+b


def kv(k,v):
    return s_(k)+struct.pack("<I",8)+s_(v)


def make(path: Path):
    # GGUF stores dimensions in ggml order (last logical dimension first).
    name="dense"; shape=(2,256); raw=torch.arange(512,dtype=torch.bfloat16).view(-1).view(torch.uint8).numpy().tobytes()
    info=s_(name)+struct.pack("<I",2)+struct.pack("<QQ",shape[1],shape[0])+struct.pack("<IQ",30,0)
    header=b"GGUF"+struct.pack("<IQQ",3,1,2)+kv("general.architecture","tiny")+kv("general.alignment","32")
    pos=len(header)+len(info); data=b"\0"*((pos+31)//32-pos)+raw
    path.write_bytes(header+info+b"\0"*((32-(len(header)+len(info))%32)%32)+raw)


def test_store(tmp_path):
    p=tmp_path/"x.gguf"; make(p)
    st=GGUFStore(p)
    assert st.metadata["general.architecture"]=="tiny"
    assert st.tensor_info("dense").shape==(2,256)
    assert st.tensor_nbytes("dense")==1024
    x=st.get("dense")
    assert x.shape==(2,256) and x.dtype==torch.bfloat16


def test_store_quant_info(tmp_path):
    # one Q4_K row: 256 values, 144 bytes
    p=tmp_path/"q.gguf"; name="q"; body=bytes(144)
    info=s_(name)+struct.pack("<I",1)+struct.pack("<Q",256)+struct.pack("<IQ",12,0)
    header=b"GGUF"+struct.pack("<IQQ",3,1,1)+kv("general.architecture","tiny")
    p.write_bytes(header+info+b"\0"*((32-(len(header)+len(info))%32)%32)+body)
    st=GGUFStore(p); i=st.tensor_info("q")
    assert i.qtype=="Q4_K" and i.shape==(256,) and i.physical_shape==(144,)
    assert st.get("q").shape==(144,) and st.get("q").dtype==torch.uint8
