<p align="center">
  <img src="figures/occ.png" alt="OCC" width="320"/>
</p>

<p align="center">
  <a href="OCC_Technical_Report.pdf"><b>📑 Technical Report</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="https://huggingface.co/collections/occ-ai/occ"><b>🤗 Hugging Face</b></a>
</p>

# OCC

Welcome to the GitHub repository of the OCC model series. Here you can find official information about our models and post your questions ([Issues](https://github.com/optimal-cognitive-core/OCC/issues)).

## Introduction

**OCC-4B** is our first general-purpose agentic model, built for long-running assistant tasks that combine user interaction and tool use, with a focus on multi-turn workflows and iterative search.

- **Agentic training.** Fine-tuned for agentic tasks and supports both instruct and thinking modes.
- **Function calling.** Natively supports function calling, taking actions across multiple tools as the conversation unfolds.
- **Search.** Answers questions through iterative search across diverse sources, using each finding to guide the next query and connect evidence along the way.

## Performance

<p align="center">
  <b>Instruct mode (default)</b><br>
  <img src="figures/OCC-4B_instruct_benchmarks.png" alt="OCC-4B benchmark results in instruct mode" width="100%"/>
</p>

<p align="center">
  <b>Thinking mode</b><br>
  <img src="figures/OCC-4B_thinking_benchmarks.png" alt="OCC-4B benchmark results in thinking mode" width="100%"/>
</p>

For full results, see our [model card](https://huggingface.co/occ-ai/OCC-4B#performance).

## News

- 2026-11-28: OCC-4B is now available on [Hugging Face](https://huggingface.co/occ-ai/OCC-4B), along with [GGUF](https://huggingface.co/occ-ai/OCC-4B-GGUF) and [ONNX](https://huggingface.co/occ-ai/OCC-4B-ONNX) versions. Read more on the model card and in our [Technical Report](OCC_Technical_Report.pdf).

## Models

| Model | Base model | Context length | Modes | Download |
|---|---|---|---|---|
| OCC-4B | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 262,144 | Instruct (default), thinking | [🤗 Hugging Face](https://huggingface.co/occ-ai/OCC-4B) |

## Quickstart

OCC-4B keeps the architecture and chat template of Qwen3.5-4B, so it runs anywhere Qwen3.5-4B runs. It supports both instruct and thinking modes. Instruct is the default and recommended mode. To enable thinking, pass `enable_thinking: true` in the chat template arguments.

### vLLM

```bash
vllm serve occ-ai/OCC-4B \
  --port 8000 \
  --max-model-len 262144 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

Add `--language-model-only` to skip the vision encoder and free memory for the KV cache.

### SGLang

```bash
python -m sglang.launch_server \
  --model-path occ-ai/OCC-4B \
  --port 8000 \
  --context-length 262144 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder
```

Both commands start an OpenAI-compatible server at `http://localhost:8000/v1`.

### Function calling

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

response = client.chat.completions.create(
    model="occ-ai/OCC-4B",
    messages=[{"role": "user", "content": "What's the weather in Moscow?"}],
    tools=tools,
    temperature=0.7,
    top_p=0.8,
    extra_body={"top_k": 20},
)
print(response.choices[0].message.tool_calls)
```

### Transformers

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "occ-ai/OCC-4B"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": [{"type": "text", "text": "Plan a three-day trip to Kazan."}]}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False,  # set to True for thinking mode
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=32768, do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
print(processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

### Recommended sampling parameters

> [!Tip]
> We recommend using the following sampling parameters for generation:
> - Instruct mode: `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`
> - Thinking mode: `temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`
>
> Please note that the support for sampling parameters varies according to inference frameworks.

## License

OCC models are released under the [Apache 2.0 License](LICENSE). OCC-4B is fine-tuned from [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), which is also licensed under Apache 2.0. Only the language model is fine-tuned; the vision components are inherited from Qwen3.5-4B unchanged.

## Citation

If you find our work helpful, feel free to give us a cite.

```bibtex
@misc{occ4b,
    title  = {{OCC-4B} Technical Report},
    author = {{OCC AI}},
    month  = {November},
    year   = {2026},
    url    = {https://github.com/optimal-cognitive-core/OCC/blob/main/OCC_Technical_Report.pdf}
}
```
