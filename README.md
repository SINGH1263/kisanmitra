# KisanMitra: an AI farm advisor for Indian smallholders

KisanMitra is a small language model fine-tuned to answer the everyday questions of small and marginal farmers in India, in **simple English or Hinglish**. It gives practical, low-cost, step-by-step advice and points the farmer to a Krishi Vigyan Kendra (KVK) or the Kisan Call Centre (1800-180-1551) when a problem needs an expert in the field.

Built for the **Adaptive Intelligence Challenge** (theme: *Build, Customize & Release Your Model*) using [Adaption](https://adaptionlabs.ai).

## Why

India has more than 140 million farm holdings, and most are under 2 hectares. Extension workers are stretched thin, and generic chatbots answer in formal English with advice that is either too expensive or unsafe (wrong pesticide doses, for example). KisanMitra is tuned for:

- **Language:** replies in the same language as the question (English or Roman-script Hindi)
- **Cost:** cheap or organic options first
- **Safety:** specific doses, a pesticide-safety caution where relevant, and a referral to an expert when needed
- **Size:** a small model that can run on modest hardware for co-ops, FPOs and NGOs

## Coverage

Crop selection by season (kharif/rabi/zaid), soil health and fertilizer (NPK, urea, DAP, manure), pest and disease diagnosis with IPM, irrigation (drip/sprinkler), weather risk (heatwave, unseasonal rain, frost), post-harvest storage, mandi prices (e-NAM, MSP), and schemes (PM-KISAN, PMFBY, Kisan Credit Card, Soil Health Card).

## How it was built

1. **Dataset:** a 1,000-row instruction dataset (`kisan_mitra_farmer_advisory`) invented from intent with Adaption **Adaptive Data**, under constraints for language matching, a 200-word limit, low-cost-first advice, specific quantities, pesticide safety and expert referral.
2. **Training:** fine-tuned with Adaption **AutoScientist**, which loops through data optimization, LoRA fine-tuning, evaluation and hyperparameter adjustment until it reaches the target win rate.
3. **Release:** model on Hugging Face, dataset on Kaggle.

## Links

- Hugging Face model: https://huggingface.co/ERASER778123/kisanmitra
- Kaggle dataset: https://www.kaggle.com/datasets/prashant778123/kisanmitra-indian-farmer-advisory-instructions

## Quick start

```bash
pip install -r requirements.txt
python inference.py "Gehu mein peela rog lag gaya hai, kya karu?"
```

## Limitations

The data is synthetic. Advice is general and not specific to your region, so always check doses against the product label and your local KVK. This is not a replacement for an agronomist.

## License

Apache-2.0
