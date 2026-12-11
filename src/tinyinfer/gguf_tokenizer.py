"""Build the Qwen4 BPE tokenizer from metadata in the model's first GGUF shard."""

_QWEN4_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def from_metadata(metadata):
    from tokenizers import Regex, pre_tokenizers
    from transformers.integrations.gguf.gguf_tokenizer_mapping import (
        GGUF_TOKENIZER_MAPPING, convert_gguf_tokenizer,
    )
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    def group(name):
        return {target: metadata["tokenizer." + key]
                for key, target in GGUF_TOKENIZER_MAPPING[name].items()
                if "tokenizer." + key in metadata}

    data = group("tokenizer")
    backend, options = convert_gguf_tokenizer(metadata["general.architecture"], data)
    if data.get("pre_tokenizer_type") == "qwen4":
        backend.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(_QWEN4_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    config = group("tokenizer_config")
    for token in ("bos", "eos", "unk", "pad"):
        index = data.get(token + "_token_id")
        if index is not None:
            config[token + "_token"] = data["tokens"][index]
    return TokenizersBackend(tokenizer_object=backend, **(config | options))
