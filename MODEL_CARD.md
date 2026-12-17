---
license: apache-2.0
language:
- en
- hi
tags:
- agriculture
- india
- farming
- hinglish
- lora
- adaption
- autoscientist
base_model: Qwen/Qwen3.5-2B
pipeline_tag: text-generation
---

# KisanMitra: AI farm advisor for Indian smallholders

KisanMitra is a LoRA fine-tune of `Qwen/Qwen3.5-2B` that answers farmers' questions in **simple English or Hinglish**, with practical, low-cost, step-by-step advice.

Built for the **Adaptive Intelligence Challenge** with [Adaption](https://adaptionlabs.ai): the dataset was invented with Adaptive Data and the model was trained with AutoScientist.

## What it covers

- Crop selection by season (kharif / rabi / zaid) and region
- Soil health and fertilizer dosage (NPK, urea, DAP, organic manure)
- Pest and disease diagnosis from symptoms, with integrated pest management
- Irrigation and water saving (drip, sprinkler)
- Weather risk: heatwave, unseasonal rain, frost
- Post-harvest storage, mandi prices, e-NAM, MSP
- Schemes: PM-KISAN, PMFBY, Kisan Credit Card, Soil Health Card

## Behaviour

- Replies in the language of the question, in under 200 words
- Gives low-cost options first, with specific quantities
- Adds a pesticide-safety caution where relevant
- Refers the farmer to the local Krishi Vigyan Kendra or Kisan Call Centre (1800-180-1551) when an expert is needed on the ground

## Training

| | |
|---|---|
| Seed data | `kisan_mitra_farmer_advisory`, 1,000 synthetic instruction pairs (Adaption Adaptive Data, Invent) |
| Training data | 19,994 rows after AutoScientist domain and diversity augmentation |
| Base model | Qwen/Qwen3.5-2B |
| Method | SFT with LoRA (r=48, alpha=96, dropout 0.05, all attention and MLP projections), 4 epochs, lr 1e-4 with cosine schedule; recipe found by Adaption AutoScientist |
| Result | **+73.6% gain** over the base model, as reported by AutoScientist evaluation |

Dataset on Kaggle: https://www.kaggle.com/datasets/prashant778123/kisanmitra-indian-farmer-advisory-instructions

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", device_map="auto")
tok = AutoTokenizer.from_pretrained("ERASER778123/kisanmitra")
model = PeftModel.from_pretrained(base, "ERASER778123/kisanmitra")

msgs = [{"role": "user", "content": "Dhan mein bhura dhabba rog ka ilaj kya hai?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=300)[0][ids.shape[-1]:], skip_special_tokens=True))
```

## Limitations

The training data is synthetic, and the advice is general rather than specific to any region. Always check chemical doses against the product label and with your local KVK. Not a substitute for an agronomist.
