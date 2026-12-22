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
from __future__ import annotations

import base64
import os
from array import array
from typing import Any

import httpx

from camel.embeddings.base import BaseEmbedding
from camel.types import EmbeddingModelType
from camel.utils import api_keys_required

_DEFAULT_MODEL = EmbeddingModelType.PPLX_EMBED_V2_CONTEXT_0_6B


class PerplexityEmbedding(BaseEmbedding[str]):
    r"""Embed independent texts with the Perplexity Embeddings API.

    See https://docs.perplexity.ai/docs/embeddings/contextualized-embeddings.md

    Args:
        model_type (EmbeddingModelType, optional): The embedding model.
            (default: :obj:`PPLX_EMBED_V2_CONTEXT_0_6B`)
        api_key (str, optional): Your key. Defaults to PERPLEXITY_API_KEY.
        dimensions (int, optional): Defaults to the full vector size.
            The guide lists 1024 for v2 0.6B and 1024 or 2048 for v2 9B.
            For v1, use a multiple of 8 from 128 to 1024 (0.6B) or 2560 (4B).
        input_type (str, optional): Override the v2 defaults of query for
            :meth:`embed` and document for :meth:`embed_list`. The client
            omits this field for v1 models. (default: :obj:`None`)
    """

    @api_keys_required([("api_key", "PERPLEXITY_API_KEY")])
    def __init__(
        self,
        model_type: EmbeddingModelType = _DEFAULT_MODEL,
        api_key: str | None = None,
        dimensions: int | None = None,
        input_type: str | None = None,
    ) -> None:
        if not model_type.is_perplexity:
            raise ValueError(f"{model_type} is not a Perplexity model")
        self.model_type = model_type
        self._is_v2 = model_type in {
            EmbeddingModelType.PPLX_EMBED_V2_CONTEXT_0_6B,
            EmbeddingModelType.PPLX_EMBED_V2_CONTEXT_9B,
        }
        if input_type not in (None, "document", "query"):
            raise ValueError("input_type must be document or query")
        self.dimensions = dimensions
        self.input_type = input_type
        self._api_key = api_key or os.environ["PERPLEXITY_API_KEY"]

    def embed(self, obj: str, **kwargs: Any) -> list[float]:
        r"""Embed a search query. Pass input_type="document" to index text."""
        kwargs.setdefault("input_type", self.input_type or "query")
        return self.embed_list([obj], **kwargs)[0]

    def embed_list(
        self,
        objs: list[str],
        **kwargs: Any,
    ) -> list[list[float]]:
        r"""Embed documents in input order.

        Args:
            objs (list[str]): One text per embedding.
            **kwargs (Any): Pass input_type="query" for a batch of queries.

        Returns:
            list[list[float]]: Signed int8 vectors as lists of floats.
        """
        input_type = kwargs.pop("input_type", self.input_type or "document")
        if kwargs:
            raise TypeError(f"Unexpected options: {', '.join(kwargs)}")
        if not objs:
            return []
        data: dict[str, Any] = {
            "model": self.model_type.value,
            "input": objs,
            "encoding_format": "base64_int8",
        }
        if self.dimensions is not None:
            data["dimensions"] = self.dimensions
        if self._is_v2:
            if input_type not in ("query", "document"):
                raise ValueError("input_type must be document or query")
            data["input_type"] = input_type

        try:
            response = httpx.post(
                "https://api.perplexity.ai/v1/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=data,
                timeout=180,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            try:
                message = exc.response.json()["error"]["message"]
            except (KeyError, TypeError, ValueError):
                message = str(exc)
            raise RuntimeError(f"Failed to get embeddings: {message}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Failed to get embeddings: {exc}") from exc

        items = sorted(response.json()["data"], key=lambda item: item["index"])
        return [
            [float(x) for x in array("b", base64.b64decode(item["embedding"]))]
            for item in items
        ]

    def get_output_dim(self) -> int:
        r"""Return the number of values in each vector."""
        if self.dimensions is not None:
            return self.dimensions
        return self.model_type.output_dim
