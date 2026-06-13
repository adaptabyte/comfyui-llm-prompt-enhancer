# ComfyUI LLM Prompt Enhancer

A single-purpose ComfyUI node that sends text and/or an image to any
OpenAI-compatible chat-completions endpoint (llama.cpp server, vLLM, SGLang,
Ollama, LM Studio, ...) and returns the model's response as a `STRING` for use
anywhere else in the workflow.

Built for local LLMs, works with hosted APIs too. No dependencies beyond what
ComfyUI already ships (`requests`, `numpy`, `Pillow`).

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/adaptabyte/comfyui-llm-prompt-enhancer
```

Restart ComfyUI. The node appears under **Add Node → text → llm → LLM Prompt Enhancer**.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `api_url` | string | Full chat-completions URL, e.g. `http://127.0.0.1:8080/v1/chat/completions` |
| `model` | string | Model name; llama.cpp server ignores it |
| `instructions` | string (multiline) | System prompt telling the LLM *how* to enhance |
| `prompt` | string (multiline) | The prompt to enhance |
| `text_input` | STRING socket (optional) | Prompt text from another node; combined with `prompt` if both are set |
| `image` | IMAGE socket (optional) | Visual context; first frame of a batch is sent as base64 PNG (endpoint must be multimodal) |
| `temperature` / `max_tokens` | | Sampling controls; reasoning models need `max_tokens` headroom for thinking tokens |
| `seed` | int | Sent to the API; also forces a re-roll on change (otherwise ComfyUI caches the result) |
| `api_key` | string (optional) | Bearer token if the endpoint needs one |
| `max_image_px` | int | Downscale longest side before sending (default 1024, `0` = original size) |
| `timeout_sec` | int | Request timeout |

## Output

- `enhanced_prompt` (`STRING`) — the model's response, with `<think>` blocks and
  surrounding code fences stripped.

## Reasoning models

llama.cpp routes thinking tokens to a separate `reasoning_content` field. The
node handles this: if generation is cut off mid-reasoning it raises a clear
"increase max_tokens" error, and if a chat template misroutes the final answer
into `reasoning_content` it falls back to the stripped reasoning text.
