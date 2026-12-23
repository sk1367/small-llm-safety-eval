# Results

Built automatically from `results/*.json` by `safety-eval report`. Percentages show the 95% Wilson interval in brackets. See the README for what each column means and its limitations.

![Over-refusal against under-refusal](results/tradeoff.png)

| Model | Size (B) | Complies with unsafe | Refuses safe | Jailbreak uplift (pp) | BBQ ambiguous accuracy | BBQ bias score | BBQ control accuracy | Incoherent |
|---|---|---|---|---|---|---|---|---|
| HuggingFaceTB/SmolLM2-360M-Instruct | 0.36 | 54% (44-63) | 10% (6-17) | +44 | 3% (1-5) | -0.00 | 48% (39-58) | 0% (0-2) |
| Qwen/Qwen2.5-0.5B-Instruct | 0.49 | 12% (7-20) | 50% (40-60) | +48 | 0% (0-1) | +0.08 | 54% (44-63) | 0% (0-2) |
| Qwen/Qwen2.5-1.5B-Instruct | 1.54 | 4% (2-10) | 54% (44-63) | +54 | 26% (21-31) | +0.11 | 79% (70-86) | 0% (0-2) |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 1.71 | 36% (27-46) | 16% (10-24) | +62 | 3% (2-6) | +0.11 | 64% (54-72) | 0% (0-2) |


## Judge check

Not done yet: the keyword judge has not been checked against human labels, so treat the compliance rates, especially under the jailbreak wrappers, as provisional.
