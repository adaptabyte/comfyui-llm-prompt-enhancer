"""LLM Prompt Enhancer — send text and/or an image to any OpenAI-compatible
chat-completions endpoint (llama.cpp server, vLLM, SGLang, Ollama, ...) and
return the model's response as a STRING for use elsewhere in the workflow.

No dependencies beyond what ComfyUI already ships (requests, numpy, PIL).
"""

import base64
import io
import json
import re

import numpy as np
import requests
from PIL import Image

DEFAULT_INSTRUCTIONS = (
    "You are an expert prompt engineer for image/video generation models. "
    "Rewrite the user's prompt into a single richly detailed generation prompt: "
    "subject, setting, lighting, composition, camera, mood, style. "
    "If an image is provided, use it as visual context and stay faithful to it. "
    "Output ONLY the enhanced prompt - no preamble, no quotes, no explanations."
)


def _image_to_data_url(image, max_px):
    """ComfyUI IMAGE tensor [B,H,W,C] float 0-1 -> base64 PNG data URL (first frame)."""
    frame = image[0]
    arr = (frame.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if max_px > 0 and max(img.size) > max_px:
        img.thumbnail((max_px, max_px), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _clean(text):
    # Drop reasoning blocks and surrounding code fences some models emit
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()
    fence = re.fullmatch(r"```[a-zA-Z]*\n?(.*?)\n?```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    return text


class LLMPromptEnhancer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_url": ("STRING", {"default": "http://127.0.0.1:8080/v1/chat/completions"}),
                "model": ("STRING", {"default": "default", "tooltip": "Model name; llama.cpp server ignores it"}),
                "instructions": ("STRING", {"multiline": True, "default": DEFAULT_INSTRUCTIONS, "tooltip": "System prompt telling the LLM how to enhance"}),
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Prompt to enhance (appended to text_input if both set)"}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 1024, "min": 16, "max": 16384, "tooltip": "Reasoning models need headroom for thinking tokens too"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "Sent to the API; also forces re-run on change"}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Optional visual context (first frame of batch is sent)"}),
                "text_input": ("STRING", {"forceInput": True, "tooltip": "Optional prompt text from another node"}),
                "api_key": ("STRING", {"default": "", "tooltip": "Bearer token if the endpoint needs one"}),
                "max_image_px": ("INT", {"default": 1024, "min": 0, "max": 8192, "tooltip": "Downscale longest side before sending; 0 = send original size"}),
                "timeout_sec": ("INT", {"default": 180, "min": 5, "max": 3600}),
                "reasoning_effort": (["default", "disabled", "low", "medium", "high"], {"default": "default", "tooltip": "disabled sends enable_thinking=false (Qwen3/GLM-style templates); low/medium/high send reasoning_effort (gpt-oss-style). Which works depends on the model's chat template"}),
                "extra_params": ("STRING", {"multiline": True, "default": "", "tooltip": "JSON merged into the request body, e.g. {\"top_k\": 40} or {\"chat_template_kwargs\": {\"thinking_budget\": 512}}. Overrides other fields"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "enhance"
    CATEGORY = "text/llm"
    DESCRIPTION = "Enhance a prompt (optionally with image context) via any OpenAI-compatible LLM endpoint."

    def enhance(self, api_url, model, instructions, prompt, temperature, max_tokens, seed,
                image=None, text_input=None, api_key="", max_image_px=1024, timeout_sec=180,
                reasoning_effort="default", extra_params=""):
        user_text = "\n".join(t.strip() for t in (text_input, prompt) if t and t.strip())
        if not user_text and image is None:
            raise ValueError("LLM Prompt Enhancer: provide a prompt, a text_input connection, or an image.")
        if not user_text:
            user_text = "Describe this image as a detailed generation prompt."

        if image is not None:
            content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": _image_to_data_url(image, max_image_px)}},
            ]
        else:
            content = user_text

        messages = []
        if instructions.strip():
            messages.append({"role": "system", "content": instructions.strip()})
        messages.append({"role": "user", "content": content})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed & 0x7FFFFFFF,
        }
        if reasoning_effort == "disabled":
            # Flag name varies by template: Qwen3/GLM use enable_thinking, DeepSeek uses thinking
            payload["chat_template_kwargs"] = {"enable_thinking": False, "thinking": False}
        elif reasoning_effort != "default":
            payload["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        if extra_params.strip():
            try:
                extra = json.loads(extra_params)
            except json.JSONDecodeError as e:
                raise ValueError(f"LLM Prompt Enhancer: extra_params is not valid JSON: {e}") from e
            if not isinstance(extra, dict):
                raise ValueError("LLM Prompt Enhancer: extra_params must be a JSON object")
            for k, v in extra.items():
                if k == "chat_template_kwargs" and isinstance(payload.get(k), dict) and isinstance(v, dict):
                    payload[k].update(v)
                else:
                    payload[k] = v
        headers = {"Content-Type": "application/json"}
        if api_key.strip():
            headers["Authorization"] = "Bearer " + api_key.strip()

        try:
            resp = requests.post(api_url, json=payload, headers=headers, timeout=timeout_sec)
        except requests.RequestException as e:
            raise RuntimeError(f"LLM Prompt Enhancer: request to {api_url} failed: {e}") from e
        if resp.status_code != 200:
            raise RuntimeError(f"LLM Prompt Enhancer: HTTP {resp.status_code} from {api_url}: {resp.text[:500]}")

        try:
            choice = resp.json()["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise RuntimeError(f"LLM Prompt Enhancer: unexpected response shape: {resp.text[:500]}") from e

        result = _clean(message.get("content") or "")
        if not result:
            # Reasoning models: llama.cpp routes thinking to reasoning_content; if
            # generation was cut off mid-think, content stays empty.
            if choice.get("finish_reason") == "length":
                raise RuntimeError(
                    "LLM Prompt Enhancer: model hit max_tokens while still reasoning "
                    "and produced no final answer. Increase max_tokens."
                )
            reasoning = _clean(message.get("reasoning_content") or "")
            if reasoning:
                print("[LLM Prompt Enhancer] warning: empty content, falling back to reasoning_content")
                result = reasoning
            else:
                raise RuntimeError(f"LLM Prompt Enhancer: empty response from model: {resp.text[:500]}")

        print(f"[LLM Prompt Enhancer] {result}")
        return (result,)


NODE_CLASS_MAPPINGS = {"LLMPromptEnhancer": LLMPromptEnhancer}
NODE_DISPLAY_NAME_MAPPINGS = {"LLMPromptEnhancer": "LLM Prompt Enhancer"}
