# Copyright 2026 RL-Align
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""load_auto_config falls back to vLLM's config only for the model types it lists."""

import sys
import types

import pytest

from verl.utils import model as model_utils


@pytest.fixture
def vllm_config(monkeypatch):
    calls = []
    module = types.ModuleType("vllm.transformers_utils.config")
    module.get_config = lambda path, **kwargs: calls.append((path, kwargs)) or "vllm-config"
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.config", module)
    return calls


def raise_unknown(model_type):
    def from_pretrained(path, **kwargs):
        try:
            raise KeyError(model_type)
        except KeyError as error:
            raise ValueError(f"unrecognized model type {model_type}") from error

    return from_pretrained


@pytest.mark.parametrize("model_type", model_utils.VLLM_CONFIG_MODEL_TYPES)
def test_listed_types_fall_back(monkeypatch, vllm_config, model_type):
    monkeypatch.setattr(model_utils.AutoConfig, "from_pretrained", raise_unknown(model_type))
    assert model_utils.load_auto_config("/ckpt", trust_remote_code=False) == "vllm-config"
    assert vllm_config == [("/ckpt", {"trust_remote_code": False})]


def test_other_types_raise(monkeypatch, vllm_config):
    monkeypatch.setattr(model_utils.AutoConfig, "from_pretrained", raise_unknown("not_a_model"))
    with pytest.raises(ValueError, match="not_a_model"):
        model_utils.load_auto_config("/ckpt")
    assert vllm_config == []
