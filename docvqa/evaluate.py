"""Evaluate a VLM on the held-out DocVQA documents with ANLS and exact match.

Three ways to run it:
    # base model, local GPU
    python -m docvqa.evaluate --model Qwen/Qwen2-VL-2B-Instruct
    # base model + LoRA adapter
    python -m docvqa.evaluate --model Qwen/Qwen2-VL-2B-Instruct --adapter checkpoints/qwen2vl-docvqa-lora
    # any OpenAI-compatible endpoint (e.g. GPT-4o) as a reference point
    python -m docvqa.evaluate --api --model gpt-4o --base-url https://api.openai.com/v1

Writes per-question predictions to JSONL so errors can be inspected.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import urllib.request
from pathlib import Path

from docvqa.data import PROMPT, build_messages, load_splits
from docvqa.metrics import anls, exact_match


def _data_url(image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class APIModel:
    def __init__(self, model: str, base_url: str) -> None:
        self.model, self.base_url = model, base_url.rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "EMPTY")

    def answer(self, image, question: str) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _data_url(image)}},
                        {"type": "text", "text": PROMPT.format(question=question)},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return (json.loads(r.read())["choices"][0]["message"]["content"] or "").strip()


class LocalModel:
    def __init__(self, model: str, adapter: str | None, max_pixels: int) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()

    def answer(self, image, question: str) -> str:
        text = self.processor.apply_chat_template(
            build_messages(question), tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=[image.convert("RGB")], return_tensors="pt").to(
            self.model.device
        )
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(new, skip_special_tokens=True).strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--adapter", help="path to a LoRA adapter")
    p.add_argument("--api", action="store_true", help="use an OpenAI-compatible endpoint instead of a local model")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--max-eval", type=int, default=500)
    p.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    _, evals = load_splits(max_eval=args.max_eval)
    runner = APIModel(args.model, args.base_url) if args.api else LocalModel(args.model, args.adapter, args.max_pixels)

    preds, golds = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    tag = (Path(args.adapter).name if args.adapter else args.model).replace("/", "_")
    with open(args.out / f"preds_{tag}.jsonl", "w") as f:
        for i, ex in enumerate(evals):
            pred = runner.answer(ex["image"], ex["question"])
            preds.append(pred)
            golds.append(list(ex["answers"]))
            f.write(json.dumps({"id": ex["questionId"], "q": ex["question"], "pred": pred, "gold": ex["answers"]}) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(evals)}  ANLS so far {anls(preds, golds):.3f}")

    report = {"model": tag, "n": len(preds), "anls": anls(preds, golds), "exact_match": exact_match(preds, golds)}
    print(json.dumps(report, indent=2))
    with open(args.out / f"report_{tag}.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
