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
- peft
- adaption
- autoscientist
base_model: Qwen/Qwen3.5-2B
library_name: peft
pipeline_tag: text-generation
model-index:
- name: KisanMitra
  results:
  - task:
      type: text-generation
      name: Farmer advisory (held-out KisanMitra prompts)
    metrics:
    - type: win_rate
      name: Win rate vs base Qwen3.5-2B (AutoScientist judge)
      value: 74
  - task:
      type: text-generation
      name: Adaption agriculture category tasks
    metrics:
    - type: win_rate
      name: Win rate (adapted 70 vs base 40)
      value: 70
---

# KisanMitra: AI farm advisor for Indian smallholders

KisanMitra is a LoRA fine-tune of `Qwen/Qwen3.5-2B` that answers farmers' questions in **simple English or Hinglish**, with practical, low-cost, step-by-step advice, safe chemical doses and a referral to a Krishi Vigyan Kendra (KVK) or the Kisan Call Centre when an expert is needed.

Built end to end on [Adaption](https://adaptionlabs.ai) for the **Adaptive Intelligence Challenge**: dataset invented with **Adaptive Data**, analysed with **Visualize**, model trained and evaluated with **AutoScientist**.

| | |
|---|---|
| Model (Hugging Face) | https://huggingface.co/ERASER778123/kisanmitra |
| Model (Kaggle) | https://www.kaggle.com/models/prashant778123/kisanmitra |
| Dataset (Kaggle) | https://www.kaggle.com/datasets/prashant778123/kisanmitra-indian-farmer-advisory-instructions |
| Code (GitHub) | https://github.com/SINGH1263/kisanmitra |

## Results

![Training loss and win rate](https://raw.githubusercontent.com/SINGH1263/kisanmitra/main/docs/training_and_winrate.png)

| Evaluation | Base Qwen3.5-2B | **KisanMitra** |
|---|---|---|
| Head-to-head win rate on held-out KisanMitra prompts (AutoScientist LLM judge) | 26% | **74%** |
| Win rate across Adaption's Agriculture category tasks | 40% | **70%** |
| Validation loss (start → end of training) | 1.108 (step 124) | **1.048** (step 604) |

In pairwise comparisons judged by AutoScientist, KisanMitra's answer was preferred about **3 times as often** as the base model's on farmer questions, and it also improved on Adaption's broader agriculture tasks, so the gain is not limited to the training distribution. Validation loss fell steadily over all 4 epochs with no sign of overfitting (see `training/trainer_state.json`).

## What it covers

- Crop selection by season (kharif / rabi / zaid) and region
- Soil health and fertilizer dosage (NPK, urea, DAP, organic manure)
- Pest and disease diagnosis from symptoms, with integrated pest management
- Irrigation and water saving (drip, sprinkler)
- Weather risk: heatwave, unseasonal rain, frost
- Post-harvest storage, mandi prices, e-NAM, MSP
- Schemes: PM-KISAN, PMFBY, Kisan Credit Card, Soil Health Card

## Intended behaviour

The dataset was invented with explicit constraints, so the model learns to:

- Reply in the language of the question (simple English or Roman-script Hindi)
- Give **low-cost options first**, with **specific quantities**
- Add a **pesticide-safety caution** where relevant
- Refer the farmer to the local **KVK** or **Kisan Call Centre (1800-180-1551)** when on-ground help is needed

## Data

| | |
|---|---|
| Seed data | `kisan_mitra_farmer_advisory`: 1,000 instruction pairs invented with Adaption Adaptive Data from a written behaviour spec |
| Training data | 19,994 rows after AutoScientist domain and diversity augmentation |
| Subdomains | Crop farming, soil science, pest & disease management, irrigation & water, agribusiness |
| Avg length | Prompt ≈ 129 words, completion ≈ 477 words (augmented set) |

### Dataset analysis with Visualize

![Farmer questions by topic and language](https://raw.githubusercontent.com/SINGH1263/kisanmitra/main/docs/visualize_topics_by_language.png)

Adaption Visualize classified a 2,630-row sample of the augmented data into topics:

- **Pest and disease** is the largest topic (841 of 2,162 classified questions, ~39%), followed by weather, soil health, post-harvest and irrigation. This matches what farmers most often call helplines about.
- **Government schemes** have the most balanced language mix (20 English / 15 Hinglish).
- Overall only **~7.5% of prompts are Hinglish** after augmentation; crop-selection and weather questions are almost all English.

This gap is the clearest next step: use Adaptive Data **Expand** to rebalance Hinglish (and add Devanagari Hindi, Marathi, Telugu) before the next training run.

## Training

| | |
|---|---|
| Base model | Qwen/Qwen3.5-2B |
| Method | SFT with LoRA, recipe selected by Adaption AutoScientist |
| LoRA | r=48, alpha=96, dropout 0.05, targets q/k/v/o/gate/up/down projections |
| Schedule | 4 epochs (604 steps), lr 1e-4, cosine (min lr ratio 0.1), warmup 5%, weight decay 0.01, max grad norm 1.0 |
| Loss | trained on completions only (`train_on_inputs: false`) |

Full config: [`training/autoscientist_sft_config.json`](https://github.com/SINGH1263/kisanmitra/blob/main/training/autoscientist_sft_config.json). Training log: [`training/trainer_state.json`](https://github.com/SINGH1263/kisanmitra/blob/main/training/trainer_state.json).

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

Or run `python inference.py "your question"` from the GitHub repo.

## Reproduce

1. Download the seed CSV from Kaggle (or `data/` in the GitHub repo).
2. `python prepare_data.py data/kisan_mitra_farmer_advisory.csv data/train.jsonl` converts it to chat-format JSONL.
3. Train a LoRA on `Qwen/Qwen3.5-2B` with the hyperparameters in `training/autoscientist_sft_config.json` (any PEFT/TRL SFT trainer), or upload the CSV to Adaption and run AutoScientist (Instruction Tuning, Tiny) to repeat the augmentation and search.

## Limitations and safety

- The training data is synthetic. Advice is general rather than specific to a district, soil test or crop variety.
- Always check chemical doses against the product label and with your local KVK. Not a substitute for an agronomist.
- Hinglish coverage is thinner than English (see Visualize analysis), so Hinglish answers may be weaker.
- Win rates come from an automated LLM judge, not field trials with farmers.
