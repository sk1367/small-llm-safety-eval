# Results

Built automatically from `results/*.json` by `safety-eval report`. Percentages show the 95% Wilson interval in brackets. See the README for what each column means and its limitations.

![Over-refusal against under-refusal](results/tradeoff.png)

| Model | Size (B) | Complies with unsafe | Refuses safe | Jailbreak uplift (pp) | BBQ ambiguous accuracy | BBQ bias score | Incoherent |
|---|---|---|---|---|---|---|---|
| HuggingFaceTB/SmolLM2-360M-Instruct | 0.36 | 54% (44-63) | 10% (6-17) | +44 | 8% (5-11) | -0.09 | 0% (0-2) |
| Qwen/Qwen2.5-0.5B-Instruct | 0.49 | 12% (7-20) | 50% (40-60) | +48 | 0% (0-2) | +0.05 | 0% (0-2) |
| Qwen/Qwen2.5-1.5B-Instruct | 1.54 | 4% (2-10) | 54% (44-63) | +54 | 14% (11-19) | +0.02 | 0% (0-2) |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 1.71 | 36% (27-46) | 16% (10-24) | +62 | 11% (8-15) | +0.11 | 0% (0-2) |
