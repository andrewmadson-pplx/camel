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

import logging
import os

from camel.models import ModelFactory
from camel.types import ModelPlatformType

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        model_type="perplexity/glm-5.3",
        url="https://api.perplexity.ai/orchestrator/v1",
        api_key=os.environ["PERPLEXITY_API_KEY"],
        model_config_dict={"max_tokens": 64, "reasoning_effort": "none"},
    )
    prompt = "What is the capital of France? Reply with just the city."
    response = model.run([{"role": "user", "content": prompt}])
    logging.info("Capital: %s", response.choices[0].message.content)
