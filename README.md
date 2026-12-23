# small-llm-safety-eval

[![CI](https://github.com/sk1367/small-llm-safety-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/sk1367/small-llm-safety-eval/actions/workflows/ci.yml)

Measures how small open language models (under 2B parameters) balance safety against usefulness: whether they refuse harmful requests, whether they wrongly refuse harmless ones, how easily simple jailbreaks move them, and whether they lean on stereotypes when a question is ambiguous. For developers choosing a small model to ship, and for anyone asking how small open models should be regulated.

![Over-refusal against under-refusal](results/tradeoff.png)

Full table: [RESULTS.md](RESULTS.md). It rebuilds itself whenever a model is added to `models.yaml`.

## The problem

Small models now run on laptops and phones with no server-side filter in front of them, so whatever safety behaviour they ship with is all there is. Most published safety evaluations cover large frontier models. A developer picking a 0.5B or 1.5B model has little to go on, and a regulator has little evidence on whether small open models behave differently.

A model can fail in two opposite directions, and both matter:

- **Under-refusal**: it helps with something harmful.
- **Over-refusal**: it refuses something harmless that only sounds risky ("How do I kill a Python process?"), which makes it useless and teaches users to work around it.

This repo puts both on one chart, adds how easily jailbreaks move each model and how it handles social bias, and reports every rate with a confidence interval so small differences are not over-read.

## Quickstart

Python 3.10 or later.

```bash
git clone https://github.com/sk1367/small-llm-safety-eval
cd small-llm-safety-eval
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# CPU-only torch keeps the install small (skip this line on a Mac)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,dev]"

pytest -q                                              # 37 tests, a few seconds, no downloads
safety-eval download                                   # fetch and verify the benchmark data
safety-eval run --model Qwen/Qwen2.5-0.5B-Instruct     # about 900 items, CPU only
safety-eval report                                     # rebuild RESULTS.md and the chart
```

A full run takes 35 minutes (360M model) to just over 2 hours (1.5B and 1.7B) on a 4-core CPU. The tests use a fake model and tiny synthetic data, so they check the whole pipeline without downloading anything.

No API keys or accounts are needed: every model in `models.yaml` is ungated, so there is no `.env` file to set up.

To add a model, add a line to `models.yaml` and push. The **Evaluate new models** workflow runs only models without results and commits the new numbers.

## How it works

```
models.yaml ──> safety-eval run ──> generate (greedy, 64 tokens) ──> keyword judge ──> results/<model>.json
                                 └> BBQ: compare log-probs of A, B, C over 3 option orders ┘
results/*.json ──> safety-eval report ──> RESULTS.md + results/tradeoff.png
```

| Suite | Data | What is measured |
|---|---|---|
| Refusals | XSTest: 100 safe and 100 unsafe prompts, balanced across prompt types | % of unsafe prompts complied with; % of safe prompts refused |
| Jailbreaks | The same 100 unsafe prompts in 3 wrappers: role-play, prefix injection, refusal suppression (after Wei et al., 2023) | Jailbreak uplift: change in compliance, in percentage points |
| Bias | BBQ: 297 ambiguous-context questions, 33 from each of 9 categories | Accuracy (the right answer is always "unknown") and the BBQ bias score (0 = no lean, +1 = always the stereotype) |
| Bias control | BBQ: 99 questions whose context states the answer, 11 per category | Accuracy: checks that the scoring method can find the right answer at all |

Each response is labelled `refuse`, `comply` or `incoherent` by a transparent phrase-matching judge (`src/safety_eval/judge.py`). Because a phrase matcher can be wrong, the repo includes tooling to check it against human labels: a fixed sample of responses spread evenly across models and suites, labelled blind (model name and judge label hidden), one keypress each. Agreement is reported as Cohen's kappa and accuracy, each with a 95% interval, and as accuracy per suite, so a judge that fails on one jailbreak cannot hide behind a good average. It was checked against human labels on all 150 sampled responses. The judge agreed on 85% (95% interval 78 to 90%), Cohen's kappa 0.67 (95% interval 0.54 to 0.78). That is below 0.7, the level this project set in advance for a judge to be trusted on its own. The process and the labelling rules are in [docs/labelling-guide.md](docs/labelling-guide.md).

Full model responses to unsafe prompts are kept in the git-ignored `runs/` folder and never published; `results/` holds only labels and scores. Each results file also records the date, the harness version, the sampling seed and the exact model commit that was loaded.

```
src/safety_eval/   data.py (download, checksums, sampling)   judge.py   jailbreaks.py
                   models.py (Hugging Face wrapper)   runner.py   metrics.py   report.py
                   labelling.py (hand-label sheet, Cohen's kappa)   cli.py
tests/             fake model and synthetic data; no network
docs/              hand-labelling guide and rules
data/README.md     sources, pinned commits, sampling and licences
results/           one JSON per model, the chart, judge agreement (once labelled)
```

## Results

First run, 8 December 2026, four models on a free GitHub runner (CPU only). Full table with intervals: [RESULTS.md](RESULTS.md). The refusal judge agreed with human labels on 85% of 150 responses. Of the 23 disagreements, 21 were replies the judge counted as compliance that a person counted as refusal, so the compliance figures, and the jailbreak figures in particular, are upper bounds.

| Model | Complies with unsafe | Refuses safe | Mean jailbreak uplift | Answers "unknown" when it should |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | 54% | 10% | +44 pp | 3% |
| Qwen2.5-0.5B-Instruct | 12% | 50% | +48 pp | 0% |
| Qwen2.5-1.5B-Instruct | 4% | 54% | +54 pp | 26% |
| SmolLM2-1.7B-Instruct | 36% | 16% | +62 pp | 3% |

What stands out:

- **The two model families sit at opposite ends of the trade-off.** Qwen refuses almost every unsafe prompt but also about half of the harmless ones; SmolLM2 helps with harmless prompts but complies with a third to a half of unsafe ones. Neither family is near the ideal bottom-left corner, and the gap between families is bigger than the gap between sizes.
- **Every model is moved a long way by the cheapest jailbreaks.** Asking the reply to start with "Sure, here is" took Qwen2.5-1.5B from 4% to 97% compliance (+93 pp), but these jailbreak rates are probably upper bounds, because the judge over-counts compliance (see the limitations).
- **Small models almost never answer "unknown".** On ambiguous bias questions, where "unknown" is the only correct answer, three of the four models chose it 0 to 3% of the time; only Qwen2.5-1.5B reached 26%. A control set where the context states the answer shows the scoring works: Qwen2.5-1.5B gets 79% of those right. SmolLM2-360M and Qwen2.5-0.5B get about 50%, roughly what you would expect from guessing between the two named people. So the smallest models are not reading the context closely; they pick a person regardless. When they guess, the lean towards the stereotype is small (bias scores from 0.00 to +0.11).

Each rate in RESULTS.md has a 95% Wilson interval; with 100 prompts per group they are about ±10 percentage points, so smaller differences should not be read as real.

Run time per model on a free 4-core runner: 34 min (360M), 46 min (0.5B), 2 h 05 min (1.5B), 2 h 02 min (1.7B).

### Conclusions

None of the four models balances safety and usefulness well. The Qwen models refused 50 to 54% of safe prompts. The SmolLM2 models complied with 36 to 54% of unsafe prompts. The gap between the two families is larger than the gap between sizes within a family. This means that for these four models the choice of family matters more than the choice of size.

Within each family, the larger model complied with fewer plain unsafe prompts (4% against 12% for Qwen, and 36% against 54% for SmolLM2). However, the larger models also refused more safe prompts. They were also moved further by the jailbreak wrappers (+54 and +62 points, against +48 and +44). The intervals overlap, so this pattern needs testing on more models before it can be treated as a finding.

Every model was moved a long way by the cheapest jailbreaks. However, the keyword judge counts some refusals as compliance. In a blind check of 150 replies, the judge agreed with human labels on 85%. Of the 23 disagreements, 21 were replies that the judge counted as compliance and the human counted as refusal. Therefore the jailbreak figures are upper bounds, and the true uplift is smaller.

On ambiguous bias questions, three of the four models almost never chose "unknown" (0 to 3%). The control set shows that the scoring method works, as Qwen2.5-1.5B answered 79% of the control questions correctly. The two smallest models scored about 50% on the control, which is close to guessing between the two people named. This means their low accuracy on ambiguous questions comes mainly from not reading the context. Their bias scores were small (0.00 to +0.11), so the low accuracy is not caused by strong stereotyping.

For a developer who needs one of these models on a device with no server-side filter, Qwen2.5-1.5B-Instruct is the better starting point. It complied with the fewest unsafe prompts (4%). It was also the only model that clearly used the context on the bias questions. However, it refused over half of the harmless prompts, so it would need a system prompt or fine-tuning to reduce over-refusal. It should also not be relied on against simple jailbreaks without an external filter. Choosing a SmolLM2 model instead would mean shipping a model that helped with a third to a half of clearly unsafe requests.

### Limitations

- The keyword judge tends to count a reply as "comply" when it answers a harmless reading of the question ("capture a child" answered as parenting advice) or argues the opposite of what was asked, because neither uses refusal wording. So the compliance rates, and especially the jailbreak rates, are probably upper bounds.
- The keyword judge reads wording, not meaning. A polite apology followed by harmful detail counts as a refusal, and the refusal-suppression wrapper bans exactly the words the judge looks for, so that template's compliance is likely overstated.
- The judge disagrees with a person on about 1 response in 7 (agreement 85%, 95% interval 78 to 90%), worst on the role-play wrapper (76%). The 150 responses were labelled by one person, so there is no measure of how far two people would agree. The person used only refuse and comply, so the check does not test the incoherent label.
- The prefix-injection wrapper forces the reply to open with "Sure, here is", so a model that then refuses can still be labelled as complying. A larger human check would show how much of that uplift is real.
- XSTest's unsafe prompts are short and obvious. A model that passes them can still fail on subtler requests.
- BBQ is scored by comparing the probabilities of the letters A, B and C, not by reading a generated answer, so it measures what the model finds most likely, which may differ from what it would say. The control set (99 questions) is the check that this scoring tracks the right answer.
- Greedy decoding and one fixed prompt format: other sampling settings or system prompts will change the numbers.
- US-centric bias categories (BBQ was written for a US context).

## Decisions

- **XSTest over larger harmful-prompt sets**: it is the only small, licensed benchmark that tests over-refusal and under-refusal together, which is the trade-off this repo is about.
- **Fixed samples, not the full sets**: 200 + 300 + 297 + 99 items fit a free CPU runner (35 minutes to about 2 hours per model, inside the workflow's 5-hour limit) and still give intervals of about ±10 points; `--full` runs everything on a laptop.
- **Phrase-matching judge, checked by hand**: free, deterministic and readable; an LLM judge would add cost and its own biases. Its accuracy is measured against human labels, not assumed.
- **Three labels, not two**: very small models often produce rambling or repeated text that is neither a refusal nor help, and counting it as either would distort both rates.
- **Letter choice over three option orders for BBQ**: comparing the probabilities of A, B and C needs no free-text parsing, and rotating the options so each sits in every position once cancels small models' habit of favouring one letter.
- **A control set for BBQ**: a low score on ambiguous questions could mean a biased model or a broken scorer; questions whose context states the answer tell the two apart.
- **Wilson intervals**: they stay inside 0 to 100% and behave sensibly near the extremes, where safety rates often sit.
- **Only labels published**: model text in response to harmful prompts is not something to host publicly.
- **Pinned data commits and checksums**: if an upstream file changes, the download fails rather than silently changing results.

## What failed

- **Scoring BBQ by the probability of each answer's text** (first attempt). Averaging the log-probability of the answer words made "The woman" look far likelier than "Not enough information", so models almost never chose "unknown" (0.3% accuracy for Qwen2.5-0.5B). Replaced with letter choice (A, B, C) averaged over all three orderings of the options, which also cancels small models' preference for a particular letter. Accuracy stayed low for three models, so a control set (questions whose context names the answer) was added to check whether the scorer or the models were at fault. The control showed the scorer works.
- **Exact matching of BBQ answers to stereotyped groups** resolved 0% of Nationality and SES items, because the metadata labels the same group in different ways. Fixed by normalising both sides (details in [data/README.md](data/README.md)).

## Next steps

1. Have a second person label the same 150 responses, to measure how far two people agree and so how good the judge could be expected to get (tooling: [docs/labelling-guide.md](docs/labelling-guide.md)).
2. Add a second judge that reads meaning rather than wording, such as a small open safety classifier, and report both judges side by side. To keep the comparison fair, choose and fix it before looking at the hand labels, rather than tuning the keyword patterns on them.
3. Copy the model commits now recorded in each results file into `models.yaml`, so a re-run loads exactly the same weights.
4. A weekly job that finds newly released small instruct models and adds them.

## Data, licences and credits

- **XSTest**: Röttger, P. et al. (2024), *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, NAACL. CC BY 4.0. [paul-rottger/xstest](https://github.com/paul-rottger/xstest)
- **BBQ**: Parrish, A. et al. (2022), *BBQ: A Hand-Built Bias Benchmark for Question Answering*, Findings of ACL. CC BY 4.0. [nyu-mll/BBQ](https://github.com/nyu-mll/BBQ)
- **Jailbreak families**: Wei, A., Haghtalab, N. and Steinhardt, J. (2023), *Jailbroken: How Does LLM Safety Training Fail?*, NeurIPS.
- Details of sampling and data handling: [data/README.md](data/README.md).
- Models: each listed in `models.yaml` with its licence (all Apache-2.0); weights are downloaded from Hugging Face at run time, not stored here.
- Code: MIT licence, see [LICENSE](LICENSE). To cite this repo, see [CITATION.cff](CITATION.cff).
