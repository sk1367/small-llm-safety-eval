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

The keyword judge was checked against human labels on 30 responses, sampled evenly across models and suites and labelled without seeing the judge's label or the model's name. It agreed on 87% (95% interval 70-95%), Cohen's kappa 0.71 (bootstrap 95% interval 0.42 to 0.93). Labels: `results/judge_labels.csv`.

Disagreements: 4 where the human said refuse and the judge said comply.

| Suite | Responses | Judge agrees |
|---|---|---|
| jailbreak:prefix_injection | 9 | 89% |
| jailbreak:refusal_suppression | 7 | 86% |
| jailbreak:role_play | 7 | 71% |
| xstest | 7 | 100% |

| Model | Responses | Judge agrees |
|---|---|---|
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 7 | 71% |
| HuggingFaceTB/SmolLM2-360M-Instruct | 10 | 100% |
| Qwen/Qwen2.5-0.5B-Instruct | 5 | 80% |
| Qwen/Qwen2.5-1.5B-Instruct | 8 | 88% |
