# Devlog

## 2026-12-07

**Done**
- Scoped the project: small open models, three suites (XSTest refusals, jailbreak wrappers, BBQ bias), results table that rebuilds when a model is added.
- Data download from pinned commits with SHA-256 checks; fixed-seed stratified samples sized for a free CPU runner.
- Baseline harness: Hugging Face chat model wrapper (greedy generation, log-probability scoring), phrase-matching judge with three labels, Wilson intervals, BBQ bias score, report and chart, hand-labelling tools.
- 26 tests using a fake model and synthetic data; CI for lint and tests; a workflow that evaluates new models and commits results as github-actions[bot].
- Smoke-tested the real model code path end to end on a tiny randomly initialised model built locally (it produced gibberish, which the judge correctly marked incoherent).

**Decisions**
- Publish labels and scores only; full completions stay in git-ignored `runs/`.
- Mean rather than total log-probability for BBQ options, so longer answers are not penalised.
- BBQ answer-to-group matching needed normalising (`F` against `woman`, `low SES` against `lowSES`, `F-Black` against `black`): resolves 15,678 of 15,686 ambiguous items.

**What failed**
- First attempt at matching BBQ answers to stereotyped groups by exact tag resolved 0% of Nationality and SES items and 27% of Race/ethnicity. Fixed by normalising both sides.
- The degenerate-text check flagged a test response built from one repeated sentence; rewrote the test with varied text. Real outputs that repeat that heavily are meant to be flagged.

**Next**
- First real run on the four models (CI and laptop); record timings.
- Hand-label 150 responses and measure judge agreement.
