# KisanMitra: an AI farm advisor for Indian smallholders

[![Hugging Face](https://img.shields.io/badge/🤗%20Model-ERASER778123%2Fkisanmitra-yellow)](https://huggingface.co/ERASER778123/kisanmitra)
[![Kaggle Model](https://img.shields.io/badge/Kaggle-Model-20BEFF)](https://www.kaggle.com/models/prashant778123/kisanmitra)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF)](https://www.kaggle.com/datasets/prashant778123/kisanmitra-indian-farmer-advisory-instructions)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

KisanMitra is a small (2B) language model fine-tuned to answer the everyday questions of small and marginal farmers in India, in **simple English or Hinglish**. It gives practical, low-cost, step-by-step advice with specific doses and safety warnings, and points the farmer to a Krishi Vigyan Kendra (KVK) or the Kisan Call Centre (1800-180-1551) when a problem needs an expert in the field.

Built end to end on [Adaption](https://adaptionlabs.ai) for the **Adaptive Intelligence Challenge** (theme: *Build, Customize & Release Your Model*).

## Results

**KisanMitra wins 74% of head-to-head comparisons against the base Qwen3.5-2B** (base: 26%), judged by Adaption AutoScientist on held-out farmer questions. On Adaption's broader Agriculture category tasks it wins **70% vs 40%**, so the improvement generalises beyond the training set.

![Training loss and win rate](docs/training_and_winrate.png)

| Evaluation | Base Qwen3.5-2B | **KisanMitra** |
|---|---|---|
| Win rate, held-out KisanMitra prompts | 26% | **74%** |
| Win rate, Adaption Agriculture tasks | 40% | **70%** |
| Validation loss | 1.108 (step 124) | **1.048** (step 604) |

## Why

India has more than 140 million farm holdings, and most are under 2 hectares. Extension workers are stretched thin, and generic chatbots answer in formal English with advice that is either too expensive or unsafe (wrong pesticide doses, for example). KisanMitra is tuned for:

- **Language:** replies in the same language as the question (English or Roman-script Hindi)
- **Cost:** cheap or organic options first
- **Safety:** specific doses, a pesticide-safety caution where relevant, and a referral to an expert when needed
- **Size:** 2B parameters plus a 131 MB LoRA adapter, small enough for co-ops, FPOs and NGOs to run on modest hardware

## How it was built (Adaption workflow)

| Step | Adaption tool | What we did |
|---|---|---|
| 1. Build data | **Adaptive Data → Invent** | Wrote a behaviour spec (language matching, under 200 words, low-cost first, specific quantities, pesticide safety, KVK/Kisan Call Centre referral) and generated 1,000 seed instruction pairs |
| 2. Analyse | **Visualize** | Asked plain-language questions of the data: topic mix and English/Hinglish split (below) |
| 3. Train | **AutoScientist** | Instruction Tuning, Tiny tier: augmented the seed set to 19,994 rows, searched the recipe, trained a LoRA on Qwen3.5-2B and evaluated it against the base model |
| 4. Release | Export | Open weights on Hugging Face and Kaggle Models, seed dataset on Kaggle, code and config here |

### What Visualize showed

![Farmer questions by topic and language](docs/visualize_topics_by_language.png)

- **Pest and disease** is the biggest topic (~39% of classified questions), then weather, soil health, post-harvest and irrigation, which mirrors what farmers most often ask helplines.
- **Government schemes** have the most even English/Hinglish split.
- Only **~7.5% of prompts are Hinglish** after augmentation. That is the main gap, and the next iteration will use Adaptive Data **Expand** to rebalance Hinglish and add Indian languages.

## Repository

| Path | What it is |
|---|---|
| `inference.py` | Load base model + LoRA adapter and answer a question |
| `prepare_data.py` | Convert the Adaption CSV into chat-format JSONL |
| `data/kisan_mitra_farmer_advisory.csv` | 1,000-row seed dataset |
| `training/autoscientist_sft_config.json` | Exact training recipe chosen by AutoScientist |
| `training/trainer_state.json` | Full training log (loss, learning rate, grad norm per step) |
| `MODEL_CARD.md` | Model card (same as on Hugging Face) |
| `docs/` | Charts used above |

## Quick start

```bash
pip install -r requirements.txt
python inference.py "Gehu mein peela rog lag gaya hai, kya karu?"
```

Needs a GPU with ~6 GB of memory (or run on CPU, slowly).

## Reproduce

```bash
python prepare_data.py data/kisan_mitra_farmer_advisory.csv data/train.jsonl
```

Then train a LoRA on `Qwen/Qwen3.5-2B` with the hyperparameters in `training/autoscientist_sft_config.json` (r=48, alpha=96, dropout 0.05, all projections, 4 epochs, lr 1e-4 cosine, completion-only loss), or upload the CSV to Adaption and run AutoScientist to repeat the augmentation and recipe search.

## Limitations

The data is synthetic. Advice is general and not specific to your region, so always check doses against the product label and your local KVK. Hinglish coverage is thinner than English. Win rates come from an automated LLM judge, not field trials. This is not a replacement for an agronomist.

## License

Code and model: Apache-2.0. Dataset: CC BY 4.0.
