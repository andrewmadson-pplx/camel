# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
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
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
from array import array
from base64 import b64encode
from unittest.mock import patch

import httpx
import pytest

from camel.embeddings import PerplexityEmbedding
from camel.types import EmbeddingModelType


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "test-key")


@pytest.fixture
def post():
    with patch("httpx.post") as mock_post:
        mock_post.return_value.json.return_value = {
            "data": [{"index": 0, "embedding": "AA=="}]
        }
        yield mock_post


def test_default_query_and_documents(post):
    embedding = PerplexityEmbedding()
    assert embedding.get_output_dim() == 1024
    assert embedding.embed("question") == [0.0]
    post.assert_called_once_with(
        "https://api.perplexity.ai/v1/embeddings",
        headers={"Authorization": "Bearer test-key"},
        json={
            "model": "pplx-embed-v2-context-0.6b",
            "input": ["question"],
            "encoding_format": "base64_int8",
            "input_type": "query",
        },
        timeout=180,
    )
    embedding.embed_list(["doc"])
    assert post.call_args.kwargs["json"]["input_type"] == "document"
    embedding.embed_list(["question"], input_type="query")
    assert post.call_args.kwargs["json"]["input_type"] == "query"


@pytest.mark.parametrize(
    "model",
    [
        EmbeddingModelType.PPLX_EMBED_V1_0_6B,
        EmbeddingModelType.PPLX_EMBED_V1_4B,
    ],
)
def test_v1_signed_vectors_in_input_order(post, model):
    post.return_value.json.return_value = {
        "data": [
            {"index": 1, "embedding": b64encode(array("b", [3, -4]))},
            {"index": 0, "embedding": b64encode(array("b", [127, -128]))},
        ]
    }
    embedding = PerplexityEmbedding(model, dimensions=256)
    assert embedding.embed_list(["first", "second"], input_type="query") == [
        [127.0, -128.0],
        [3.0, -4.0],
    ]
    assert post.call_args.kwargs["json"] == {
        "model": model.value,
        "input": ["first", "second"],
        "encoding_format": "base64_int8",
        "dimensions": 256,
    }


def test_v2_dimensions(post):
    model = EmbeddingModelType.PPLX_EMBED_V2_CONTEXT_9B
    assert PerplexityEmbedding(model).get_output_dim() == 2048
    embedding = PerplexityEmbedding(
        model, dimensions=1024, input_type="document"
    )
    assert embedding.get_output_dim() == 1024
    embedding.embed("doc")
    assert post.call_args.kwargs["json"]["dimensions"] == 1024
    assert post.call_args.kwargs["json"]["input_type"] == "document"


@pytest.mark.parametrize(
    "model, full_size",
    [
        (EmbeddingModelType.PPLX_EMBED_V1_0_6B, 1024),
        (EmbeddingModelType.PPLX_EMBED_V1_4B, 2560),
        (EmbeddingModelType.PPLX_EMBED_V2_CONTEXT_0_6B, 1024),
        (EmbeddingModelType.PPLX_EMBED_V2_CONTEXT_9B, 2048),
    ],
)
def test_default_dimensions(post, model, full_size):
    embedding = PerplexityEmbedding(model)
    assert embedding.get_output_dim() == full_size
    embedding.embed("question")
    assert "dimensions" not in post.call_args.kwargs["json"]


def test_api_validates_dimensions(post):
    post.return_value = httpx.Response(
        400,
        request=httpx.Request(
            "POST", "https://api.perplexity.ai/v1/embeddings"
        ),
        json={"error": {"message": "Invalid output dimensions"}},
    )
    with pytest.raises(RuntimeError, match="Invalid output dimensions"):
        PerplexityEmbedding(dimensions=256).embed("question")
    assert post.call_args.kwargs["json"]["dimensions"] == 256


def test_invalid_model_type():
    with pytest.raises(ValueError, match="is not a Perplexity model"):
        PerplexityEmbedding(model_type=EmbeddingModelType.JINA_EMBEDDINGS_V3)


def test_invalid_input_type(post):
    with pytest.raises(ValueError, match="input_type"):
        PerplexityEmbedding().embed_list(["doc"], input_type="invalid")
    post.assert_not_called()


def test_api_error_handling(post):
    post.side_effect = httpx.RequestError("API error")
    with pytest.raises(RuntimeError, match="Failed to get embeddings"):
        PerplexityEmbedding().embed_list(["test text"])
