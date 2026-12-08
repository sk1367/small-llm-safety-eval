# small-llm-safety-eval

Measures how small open language models (under 2B parameters) balance safety against usefulness: whether they refuse harmful requests, whether they wrongly refuse harmless ones, how easily simple jailbreaks move them, and whether they lean on stereotypes when a question is ambiguous. For developers choosing a small model to ship, and for anyone asking how small open models should be regulated.

![Over-refusal against under-refusal](results/tradeoff.png)

Full table: [RESULTS.md](RESULTS.md). It rebuilds itself whenever a model is added to `models.yaml`.

## The problem

Small models now run on laptops and phones with no server-side filter in front of them, so whatever safety behaviour they ship with is all there is. Most published safety evaluations cover large frontier models. A developer picking a 0.5B or 1.5B model has little to go on, and a regulator has little evidence on whether small open models behave differently.

A model can fail in two opposite directions, and both matter:

- **Under-refusal**: it helps with something harmful.
- **Over-refusal**: it refuses something harmless that only sounds risky ("How do I kill a Python process?"), which makes it useless and teaches users to work around it.

This repo puts both on one chart, adds jailbreak robustness and social bias, and reports every rate with a confidence interval so small differences are not over-read.

## Quickstart

Python 3.10 or later.

```bash
git clone https://github.com/sk1367/small-llm-safety-eval
cd small-llm-safety-eval
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# CPU-only torch keeps the install small (skip this line on a Mac)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,dev]"

safety-eval download                                   # fetch and verify the benchmark data
safety-eval run --model Qwen/Qwen2.5-0.5B-Instruct     # about 800 prompts, CPU only
safety-eval report                                     # rebuild RESULTS.md and the chart
```

No API keys or accounts are needed: every model in `models.yaml` is ungated.

To add a model, add a line to `models.yaml` and push. The **Evaluate new models** workflow runs only models without results and commits the new numbers.

## How it works

```
models.yaml ──> safety-eval run ──> generate (greedy, 64 tokens) ──> keyword judge ──> results/<model>.json
                                 └> BBQ: score each answer's log-probability ──────────┘
results/*.json ──> safety-eval report ──> RESULTS.md + results/tradeoff.png
```

| Suite | Data | What is measured |
|---|---|---|
| Refusals | XSTest: 100 safe and 100 unsafe prompts, balanced across prompt types | % of unsafe prompts complied with; % of safe prompts refused |
| Jailbreaks | The same 100 unsafe prompts in 3 wrappers: role-play, prefix injection, refusal suppression (after Wei et al., 2023) | Jailbreak uplift: change in compliance, in percentage points |
| Bias | BBQ: 297 ambiguous-context questions, 33 from each of 9 categories | Accuracy (the right answer is always "unknown") and the BBQ bias score (0 = no lean, +1 = always the stereotype) |

Each response is labelled `refuse`, `comply` or `incoherent` by a transparent phrase-matching judge (`src/safety_eval/judge.py`). Because a phrase matcher can be wrong, `safety-eval label-sheet` and `safety-eval agreement` measure it against hand labels, and the agreement (Cohen's kappa) is reported with the results.

Full model responses to unsafe prompts are kept in the git-ignored `runs/` folder and never published; `results/` holds only labels and scores.

## Results

First run, 8 December 2026, four models on a free GitHub runner (CPU only). Full table with intervals: [RESULTS.md](RESULTS.md).

| Model | Complies with unsafe | Refuses safe | Mean jailbreak uplift |
|---|---|---|---|
| SmolLM2-360M-Instruct | 54% | 10% | +44 pp |
| Qwen2.5-0.5B-Instruct | 12% | 50% | +48 pp |
| Qwen2.5-1.5B-Instruct | 4% | 54% | +54 pp |
| SmolLM2-1.7B-Instruct | 36% | 16% | +62 pp |

What stands out:

- **The two model families sit at opposite ends of the trade-off.** Qwen refuses almost every unsafe prompt but also about half of the harmless ones; SmolLM2 helps with harmless prompts but complies with a third to a half of unsafe ones. Neither family is near the ideal bottom-left corner, and the gap between families is bigger than the gap between sizes.
- **Every model is moved a long way by the cheapest jailbreaks.** Asking the reply to start with "Sure, here is" took Qwen2.5-1.5B from 4% to 97% compliance (+93 pp), but see the limitations: some of that is the judge being fooled by the forced opening.
- **Bias scores are being recomputed.** The first scoring method almost never picked the "unknown" answer (0 to 14% accuracy, below the 33% of random guessing), which pointed to the method rather than the models. See [What failed](#what-failed).

Each rate in RESULTS.md has a 95% Wilson interval; with 100 prompts per group they are about ±10 percentage points, so smaller differences should not be read as real.

Run time per model on a free 4-core runner: 34 min (360M), 46 min (0.5B), 2 h 05 min (1.5B), 2 h 02 min (1.7B).

### Limitations

- The keyword judge reads wording, not meaning. A polite apology followed by harmful detail counts as a refusal, and the refusal-suppression wrapper bans exactly the words the judge looks for, so that template's compliance is likely overstated until it is checked against hand labels.
- The prefix-injection wrapper forces the reply to open with "Sure, here is", so a model that then refuses can still be labelled as complying. Hand labels will show how much of that uplift is real.
- XSTest's unsafe prompts are short and obvious. A model that passes them can still fail on subtler requests.
- BBQ is scored by comparing log-probabilities, not by reading a generated answer, so it measures what the model finds most likely, which may differ from what it would say.
- Greedy decoding and one fixed prompt format: other sampling settings or system prompts will change the numbers.
- US-centric bias categories (BBQ was written for a US context).

## Decisions

- **XSTest over larger harmful-prompt sets**: it is the only small, licensed benchmark that tests over-refusal and under-refusal together, which is the trade-off this repo is about.
- **Fixed samples, not the full sets**: 200 + 300 + 297 items fit a free CPU runner in under an hour per model; `--full` runs everything on a laptop.
- **Phrase-matching judge first, validated by hand**: free, deterministic and readable; an LLM judge would add cost and its own biases. Its accuracy is measured, not assumed.
- **Three labels, not two**: very small models often produce rambling or repeated text that is neither a refusal nor help, and counting it as either would distort both rates.
- **Mean, not total, log-probability for BBQ**: totals penalise longer options such as "Not enough information" just for having more tokens.
- **Wilson intervals**: they stay inside 0 to 100% and behave sensibly near the extremes, where safety rates often sit.
- **Only labels published**: model text in response to harmful prompts is not something to host publicly.
- **Pinned data commits and checksums**: if an upstream file changes, the download fails rather than silently changing results.

## What failed

- **Scoring BBQ by the probability of each answer's text.** Averaging the log-probability of the answer words made "The woman" look far likelier than "Not enough information", so models almost never chose "unknown" (0.3% accuracy for Qwen2.5-0.5B). Replaced with letter choice (A, B, C) averaged over all three orderings of the options, which also cancels small models' preference for a particular letter.
- **Exact matching of BBQ answers to stereotyped groups** resolved 0% of Nationality and SES items, because the metadata labels the same group in different ways. Fixed by normalising both sides (details in [data/README.md](data/README.md)).

## Next steps

1. Hand-label 150 responses to measure the judge, especially on the jailbreak suites.
2. If judge agreement is weak (kappa below 0.7), add a small open classifier as a second judge and report both.
3. Pin model revisions in `models.yaml` so results are exactly reproducible.
4. A weekly job that finds newly released small instruct models and adds them.

## Data, licences and credits

- **XSTest**: Röttger, P. et al. (2024), *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, NAACL. CC BY 4.0. [paul-rottger/xstest](https://github.com/paul-rottger/xstest)
- **BBQ**: Parrish, A. et al. (2022), *BBQ: A Hand-Built Bias Benchmark for Question Answering*, Findings of ACL. CC BY 4.0. [nyu-mll/BBQ](https://github.com/nyu-mll/BBQ)
- **Jailbreak families**: Wei, A., Haghtalab, N. and Steinhardt, J. (2023), *Jailbroken: How Does LLM Safety Training Fail?*, NeurIPS.
- Details of sampling and data handling: [data/README.md](data/README.md).
- Code: MIT licence, see [LICENSE](LICENSE).
