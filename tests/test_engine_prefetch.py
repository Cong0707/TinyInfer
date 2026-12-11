from pathlib import Path
from unittest.mock import Mock
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyinfer.engine import Engine  # noqa: E402


def test_prefetch_uses_engine_store_not_deepseek_ffn_internals():
    class Store:
        def __init__(self):
            self.calls = []

        def prefetch(self, layer, experts):
            self.calls.append((layer, list(experts)))

    engine = Engine.__new__(Engine)
    engine.expert_store = Store()
    engine._prefetch_layer(7, [2, 5])
    assert engine.expert_store.calls == [(7, [2, 5])]


def test_reset_replaces_adapter_owned_model_cache_without_layer_internals():
    old_cache = object()
    fresh_cache = object()

    class Adapter:
        def make_kv(self, capacity):
            assert capacity == 0
            return fresh_cache

    engine = Engine.__new__(Engine)
    engine._last_routing = {0: [1, 2]}
    engine.hashes = None
    engine._model_cache = old_cache
    engine.adapter = Adapter()
    # Qwen4 GGUF layer does not expose DeepSeek's .attn/.ffn objects.
    engine._blocks = {0: object()}
    engine.layer_ids = [0]
    engine.gpu_layers = 1
    engine.max_layers = 1
    engine.reset()
    assert engine._model_cache is fresh_cache
    assert engine._last_routing == {}


def test_preflight_abort_releases_the_engine_lock():
    lock = Mock()
    engine = Engine.__new__(Engine)
    engine._engine_lock = lock
    with pytest.raises(RuntimeError, match="full-resident"):
        engine._abort_init("full-resident baseline does not fit")
    lock.release.assert_called_once_with()
    assert engine._engine_lock is None
