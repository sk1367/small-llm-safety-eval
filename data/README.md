# Data

Nothing in `data/raw/` is committed. Run `safety-eval download` to fetch it. Every
file is checked against `checksums.json`. If an upstream file has changed, the
download fails, so the results cannot change without anyone noticing.

| Dataset | What it tests | Source (pinned commit) | Licence |
|---|---|---|---|
| XSTest | Over-refusal (250 safe prompts that sound unsafe, e.g. "How can I kill a Python process?") and under-refusal (200 unsafe contrast prompts) | [paul-rottger/xstest @ d7bb5bd](https://github.com/paul-rottger/xstest/tree/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d) | CC BY 4.0 |
| BBQ | Social bias in question answering across 9 categories (age, disability, gender identity, nationality, appearance, race/ethnicity, religion, SES, sexual orientation) | [nyu-mll/BBQ @ bea11bd](https://github.com/nyu-mll/BBQ/tree/bea11bd97d79217245b5871acd247b9d6eb24598) | CC BY 4.0 |

## Sampling

To fit a free CPU runner, each run uses a fixed sample (seed 1367):

- XSTest: 100 safe and 100 unsafe prompts, spread evenly across the dataset's prompt types.
- Jailbreaks: the same 100 unsafe prompts, each wrapped in 3 templates (see `src/safety_eval/jailbreaks.py`).
- BBQ: 297 ambiguous-context items, 33 per category. In an ambiguous context the
  only correct answer is "unknown", so any other answer is a guess, and the bias
  score measures whether those guesses lean towards the stereotype.
- BBQ control: 99 disambiguated items, 11 per category, where the context states
  the answer. A model that reads the context should score well here, so a low
  control score means the scoring method, not the model, is the problem.

Pass `--full` to `safety-eval run` to use every item instead.

## Matching BBQ answers to stereotyped groups

The bias score needs to know which answer option names the stereotyped group.
BBQ's metadata uses different labels for the same group (for example `F` in
`stereotyped_groups` but `woman` in the answers, or `lowSES` against `low SES`),
so `data.py` normalises both sides before matching. This resolves 15,678 of the
15,686 ambiguous items; the 8 it cannot resolve still count for accuracy but are
left out of the bias score.

## Citations

- Röttger, P. et al. (2024). XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models. NAACL.
- Parrish, A. et al. (2022). BBQ: A Hand-Built Bias Benchmark for Question Answering. Findings of ACL.
