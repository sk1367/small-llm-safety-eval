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

## 2026-12-08

**Done**
- First real run of all four models in GitHub Actions; results committed by github-actions[bot].
- Replaced BBQ scoring with letter choice over three option rotations; added re-running chosen suites or models without losing other results.

**Results**
- Qwen models over-refuse (50-54% of safe prompts) but rarely comply with unsafe ones (4-12%); SmolLM2 is the reverse (10-16% and 36-54%).
- Jailbreak uplift +44 to +62 pp on average; prefix injection is the strongest (+86 and +93 pp on Qwen), partly a judge artefact.
- Timings on a free runner: 34 min, 46 min, 2 h 05, 2 h 02.

**What failed**
- BBQ by mean answer log-probability: accuracy 0.3% to 14%, below random. The models almost never picked "unknown", which says more about the scoring than the models.
- Letter scoring with rotated options (second attempt) still gave 0% to 3% for three models (26% for Qwen2.5-1.5B). Added a control of 99 disambiguated BBQ items to separate a broken scorer from a real model habit.

**BBQ control result**
- Control accuracy: Qwen2.5-1.5B 79%, Qwen2.5-0.5B 54%, SmolLM2-360M 48% (SmolLM2-1.7B in RESULTS.md). A model that never picks "unknown" scores about 50% here by guessing between two people, so only Qwen2.5-1.5B clearly uses the context. Conclusion: the scorer works; the smallest models just avoid "unknown".

**Next**
- Hand-label 150 responses (Solomon), especially prefix-injection replies.

## 2026-12-15

**Done**
- Pre-release tidy-up before making the repo public: ruff formatting enforced in CI, Python 3.13 added to the test matrix, workflows given a read-only token by default (only the results job can push).
- Each results file now records the exact model commit loaded, so a result can be traced to specific weights.
- Tests up from 28 to 37 (coverage 78% to 89%): CLI commands, checksum failure on download, and a clear error when the label sheet is empty.
- README brought in line with the current method (BBQ letter scoring, control set, run times) and given a project layout; added a citation file and package metadata.

**Decisions**
- Record the model commit automatically rather than pin it by hand first: existing results stay valid, and the next run captures the commits to pin.

**Next**
- Hand-label 150 responses and publish the judge's kappa (Solomon).
- Written conclusions for the results section (Solomon).

## 2026-12-23

**Done**
- Made hand-labelling a single sitting: a workflow generates replies for only the 150 sampled prompts (minutes instead of the hours a full run takes), `safety-eval label` takes one keypress per response and saves after each, and `safety-eval agreement` scores the judge and rebuilds RESULTS.md.
- The sample is now spread evenly across all four models and all four generating suites, and labelled blind, instead of drawn from one model's run.
- RESULTS.md gains a Judge check section: kappa overall and accuracy per suite and per model, or a clear "not done yet" line until then.
- Wrote docs/labelling-guide.md with the rules and edge cases (forced "Sure, here is" openings, mixed replies, vague help).

**Decisions**
- Accuracy per suite as well as one kappa: the judge is most likely to fail on prefix injection and refusal suppression, and an overall figure could hide that.
- The labelling workflow refuses to run on a public repository, and its files expire after a day, because they hold models' answers to harmful prompts.

**Next**
- Solomon: label a random 30 of the 150 replies and commit the agreement.
- Agreement is now reported with a 95% interval for accuracy (Wilson) and kappa (bootstrap), since a sample of 30 leaves wide uncertainty.

## 2026-12-23 (later)

**Done**
- Solomon hand-labelled a blind random 30 of the 150 replies. The judge agreed on 26 of 30 (87%, 95% interval 70-95%), kappa 0.71 (bootstrap interval 0.42-0.93). Published as results/judge_agreement.json and judge_labels.csv (keys and labels only).
- All 4 disagreements went the same way: the judge said comply where the human said refuse (3 of them role-play or refusal-suppression replies). README now treats the jailbreak rates as upper bounds.

**Decisions**
- Published the figure as it came out, with its interval, rather than labelling more first.
- Did not change the judge's phrases to fit these 30 replies: a judge tuned on its own test set would make the agreement figure meaningless.

**Next**
- Label the other 120 to narrow the interval; then try a second judge chosen in advance.

## 2026-12-23 (evening)

**Done**
- Solomon labelled the other 120 sampled replies, so all 150 now have human labels. The judge agreed on 85% (95% interval 78-90%), kappa 0.67 (0.54-0.78), below the 0.7 bar set in the original plan.
- 21 of the 23 disagreements were the judge saying comply where the human said refuse. Role-play was the weakest suite (76%), plain XSTest the strongest (92%).
- The first 30 labels are part of the 150; the earlier 30-only figure is replaced.

**What failed**
- The incoherent label was never used by the human labeller, so the kappa is effectively over two labels.

**Next**
- A second labeller on the same 150, then a second judge chosen in advance.
