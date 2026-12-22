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

import json
import runpy
from pathlib import Path
from unittest.mock import patch

import httpx


def test_perplexity_example(monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "test-key")
    example = (
        Path(__file__).resolve().parents[2]
        / "examples/models/openai_compatibility_model_examples/perplexity.py"
    )
    with patch.object(httpx.HTTPTransport, "handle_request") as send:
        send.return_value = httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "perplexity/glm-5.3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Paris"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
        runpy.run_path(str(example), run_name="__main__")

    send.assert_called_once()
    request = send.call_args.args[0]
    assert request.method == "POST"
    assert request.url == (
        "https://api.perplexity.ai/orchestrator/v1/chat/completions"
    )
    assert request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == "perplexity/glm-5.3"
    assert body["reasoning_effort"] == "none"
