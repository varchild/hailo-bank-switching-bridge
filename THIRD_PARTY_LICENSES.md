# Third-Party Licenses

The Hailo Bridge application source is licensed under MIT.

The tokenizer definitions and model configuration files
distributed in tokenizers/ are third-party materials and
remain subject to their respective licenses.

## Asset provenance

These resources were extracted from the official compiled
Hailo-10H HEF models distributed through Hailo Model Zoo GenAI.

They are distributed for CPU-side token accounting and
chat-template rendering. Model weights are not included.

Hailo Model Zoo GenAI:
https://github.com/hailo-ai/hailo_model_zoo_genai

Official model catalog:
https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst

## Qwen

Publisher: Qwen Team, Alibaba Cloud.
License: Apache License 2.0.

Models:

- https://huggingface.co/Qwen/Qwen2-1.5B-Instruct
- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct
- https://huggingface.co/Qwen/Qwen3-1.7B
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507

License copies are included in the corresponding
tokenizer directories.

## DeepSeek

Publisher: DeepSeek.

Model:
https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B

License: MIT.

The model is derived from Qwen2.5-1.5B, originally
distributed under Apache License 2.0.

Both license documents are included in
tokenizers/deepseek-r1-1.5b/.

## Gemma 4

Publisher: Google DeepMind.
License: Apache License 2.0.

Model source identified by Hailo:
https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers

Official licensing documentation:
https://ai.google.dev/gemma/docs/gemma_4_license

License copy:
tokenizers/gemma4-e2b/LICENSE

## Llama 3.2

Built with Llama

Publisher: Meta Platforms, Inc.
License: Llama 3.2 Community License.

Model:
https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct

The license agreement, attribution notice and acceptable
use policy are included in tokenizers/llama3.2-1b/.

## Modifications and extraction

The Bridge redistributes selected JSON resources extracted
from Hailo-compiled model files.

The Bridge's tokenizer implementation is separate from
these model resources. Original third-party rights and
applicable redistribution conditions remain in effect.

No endorsement by the original model publishers or Hailo
is implied.
