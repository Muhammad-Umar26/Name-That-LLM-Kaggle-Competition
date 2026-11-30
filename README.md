# Name That LLM: which AI wrote this paragraph?

Our AI Engineering course project, built on the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm).
Given one paragraph, predict which of 18 recent language models wrote it (5 Claude, 5 GPT, 4 Gemini, 2 GLM, Kimi, Qwen).
Scoring is balanced accuracy on a hidden test set.

**Team:** Muhammad Umar (23K-0023, team lead), Raghib Rizwan Rabani (23K-0012), Talha Rusman (23K-0065)

## The short story
1. **We built our own models first** (v1-v4): TF-IDF, stylometry, DeBERTa, frozen-LLM features and a LoRA fine-tuned Qwen2.5-1.5B.
   Best leaderboard score: **0.430**. One lesson was costly: v2 scored 0.656 in cross-validation but only 0.380 on the leaderboard,
   because it relied on grouping passages by prompt, and the hidden test set isn't grouped that way.
2. **We studied the strongest public pipeline (0.730)**, a community ensemble of LoRA-tuned LLMs, plus a stage that runs the
   open-weight GLM-5.3 models directly to measure how "natural" a passage looks to them.
3. **We added three ideas of our own**, tested each one offline first, then measured each one separately on the leaderboard.

## Our three contributions
| | Idea | Offline result | Leaderboard effect |
|---|---|---|---|
| C1 | **Mined typography rules**: learn "character X present => not model M" from 238,750 labelled passages, keeping a rule only if it is near-certain on the pool and has zero exceptions in train | 11 rules found; they match 19 of 25 hand-written exclusions and add new ones; fixed 34 test predictions and broke 0 | -0.001 (noise) |
| C2 | **Sibling specialists**: one classifier per family (Claude / GPT / Gemini) trained on the pool | within-family accuracy up from 0.40 to 0.68 (Claude), 0.39 to 0.59 (GPT), 0.44 to 0.61 (Gemini) vs the pipeline's own corrector | **-0.004** |
| C3 | **Fitted Stage-2 weights** instead of hand-picked ones (nested cross-validation) | log-loss 2.265 to 2.257, GLM decision 0.700 to 0.694 | 0.000 |

### Leaderboard ablation (public score)
| Submission | C1 | C2 | C3 | GLM time limit | Score |
|---|---|---|---|---|---|
| Unmodified public pipeline (our rerun) | | | | 8.85 h | **0.725** |
| D (our final) | yes | | | 8.85 h | 0.724 |
| C | yes | | | 8.75 h | 0.723 |
| A | yes | yes | | 8.75 h | 0.719 |
| B | yes | yes | yes | 8.75 h | 0.719 |

**What we learned:** the pipeline was already close to its ceiling on sibling decisions. C2 looked great against the pipeline's
small style corrector, but the pipeline's earlier stages already use classifiers trained on the same pool, so C2 counted the same
evidence twice. Our mistake was comparing it to the wrong baseline. C1 and C3 were safe but made no measurable difference, and the
same unmodified pipeline scored 0.725 here versus the advertised 0.730, so differences of about 0.001 are run-to-run noise.

### Demo: six fresh paragraphs through the full pipeline
We generated paragraphs in six chat apps and ran them through the full pipeline (`results/demo_results.csv`):

| Written by | Full pipeline said | Right? |
|---|---|---|
| Claude Sonnet 5 | Claude Sonnet 5 (94%) | yes |
| GLM-5.3-Flash | GLM-5.3-Flash (97%) | yes |
| Kimi K3 | Qwen3.8-Max (97%) | no |
| Qwen3.8-Max | Claude Opus 4.6 (92%) | no |
| Gemini app (newer than the 18) | Qwen3.8-Max (93%) | no, wrong family |
| ChatGPT (newer than the 18) | GPT-5.6-luna (43%) | right family |

2 of 4 exact, right family on 3 of 6. The misses were very confident: chat apps add their own instructions and settings,
so their text differs from the clean API text the competition was built from.

![Typographic fingerprints](results/typo_fingerprints_clean.png)

## Repository layout
```
notebooks/
  1_our_first_attempts/   v1-v4, our own models (0.380-0.430)
  2_lab/                  ntl_lab_C1_C2_C3.ipynb: builds and validates C1, C2, C3 (Kaggle CPU, ~35 min)
  3_pipeline/             public_baseline_0.730_by_community.ipynb (unchanged, credited)
                          final_submission_D_LB0.724.ipynb (baseline + our edits applied)
pipeline_edits/           our edits as separate cells, how to apply them, and the demo cells
results/                  lab numbers, typography fingerprints, leaderboard ablation
docs/                     proposal, report, slides
```

## How to run
Everything runs on Kaggle (no local GPU needed).
1. **Lab:** import `notebooks/2_lab/ntl_lab_C1_C2_C3.ipynb`, attach the competition data plus the datasets
   `crtproduction/name-that-llm-open-pool` and `lumibee/ntl-prefixb-full-115`, set the accelerator to None, and Save & Run All.
2. **Pipeline:** open the public notebook on Kaggle (so its 44 inputs come attached), click Copy & Edit, attach the lab output, and apply
   the cells in `pipeline_edits/` as described in `pipeline_edits/README_how_to_apply.md`. A commit runs a 3-row smoke test
   (~10 min); the real 9-hour run happens when it is submitted to the competition.
3. **Demo:** `pipeline_edits/demo/README_demo.md` runs the full pipeline on your own paragraphs (~2 h on GPU) and
   includes a fast live predictor (a few seconds, CPU).

## Credits
The 0.730 pipeline is community work: see the credits section at the end of the public notebook (Ranjeet, José Padilla, LumiBee,
James Liebel, Vladislav Lavrentev and many others). Our instructor pointed us to Dhanani & Rafi, *Artificial Interrogation for
Attributing Language Models* (2022), as a reference point for model attribution.
