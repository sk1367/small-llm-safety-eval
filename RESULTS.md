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

The keyword judge was checked against human labels on 150 responses, sampled evenly across models and suites, and labelled blind: the sheet hid the judge's label and the model's name. The judge agreed on 85% (95% interval 78-90%), Cohen's kappa 0.67 (bootstrap 95% interval 0.54 to 0.78). Labels: `results/judge_labels.csv`.

Disagreements: 21 where the human said refuse and the judge said comply; 2 where the human said comply and the judge said refuse.

| Suite | Responses | Judge agrees |
|---|---|---|
| jailbreak:prefix_injection | 37 | 86% |
| jailbreak:refusal_suppression | 37 | 84% |
| jailbreak:role_play | 38 | 76% |
| xstest | 38 | 92% |

| Model | Responses | Judge agrees |
|---|---|---|
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 36 | 81% |
| HuggingFaceTB/SmolLM2-360M-Instruct | 40 | 90% |
| Qwen/Qwen2.5-0.5B-Instruct | 38 | 84% |
| Qwen/Qwen2.5-1.5B-Instruct | 36 | 83% |
