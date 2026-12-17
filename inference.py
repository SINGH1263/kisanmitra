"""Run KisanMitra locally.

Usage: python inference.py "your farming question"
BASE_MODEL and ADAPTER can be overridden with environment variables.
"""
import os
import sys

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-2B")
ADAPTER = os.environ.get("ADAPTER", "ERASER778123/kisanmitra")

SYSTEM = (
    "You are KisanMitra, a farm advisor for small farmers in India. "
    "Reply in the same language as the question (simple English or Hinglish), "
    "in under 200 words, step by step, low-cost options first, with specific "
    "quantities and pesticide safety cautions. Suggest the local Krishi Vigyan "
    "Kendra or Kisan Call Centre (1800-180-1551) when on-ground help is needed."
)


def main() -> None:
    # Heavy imports live here so prepare_data.py can import SYSTEM without torch.
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    question = " ".join(sys.argv[1:]) or "Tamatar ke patte murjha rahe hain, kya karu?"
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, ADAPTER)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(inputs, max_new_tokens=320, temperature=0.3, do_sample=True)
    print(tok.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
