# Evaluating Adaptive Routing for Recipe Entity Extraction

## Validation handoff

Work continued on main at 4265bea with pre-existing uncommitted model work. The checkout contains later edits and new files. No commit, push, history change or data migration was made. The [original selection](../outputs/experiments/validation_seed42.md) and existing checkpoints were retained. This opening section covers validation only. See [held-out results](#held-out-results) for final evidence. See the [six-step review](../docs/protocol/acceptance.md) and [experiment definitions](../docs/protocol/study.md).

| Evidence | Outcome |
| --- | --- |
| [Extraction](tables/extraction.csv) and [training variation](tables/variability.csv) | Micro-F1 for seeds 42 / 43 was 88.60 / 89.31% for E1, 89.91 / 89.85% for E2 and 89.76 / 89.74% for supplementary E5. E2 received 5,110 updates versus 515 for E1. |
| [Primary timing](tables/primary_timing.csv) | H1 supported on the measured GPU. Batch-1 E2 cost 40.31 ms vs E1 at 35.61 ms. H2 failed. The original E5 fallback selected every type and cost 46.14 ms. |
| [Paired comparison](tables/paired_timing.csv) | At 0.10, seed-42 E5 removed 36.76% of queries, retained 98.60% type recall and lost 0.15 F1 points. The 95% paired recipe interval for the F1 difference was −0.33 to +0.03 points. Batch-1 latency rose 13.58%. |
| [Controlled comparisons](tables/ablation.csv) | H3 has limited support. At five queries, weighting recovered 31 vs 25 and 32 vs 25 rare mentions out of 70 at seeds 42 and 43, respectively, at lower overall F1. At the 98% recall floor the cost term gave no consistent query saving or micro-F1 gain. |
| [Scaling](tables/efficiency.csv) and [stages](tables/stages.csv) | All 20 configurations completed. E1 was fastest. E5 at 0.10 beat E2 at batches 16, 32 and 64, with one extractor forward each. The router added 5.02 ms at batch 1 in the separate profile. At 64 the extractor stage fell from 265.40 to 163.74 ms. Do not add synchronized stages to reconstruct latency. |
| [Examples](tables/errors.csv), [subsets](tables/difficult.csv) and [label scores](tables/by_type.csv) | Seed-42 E5 correctly extracted examples of all ten labels. Of 210 missed gold mentions, 22 had their type excluded. Only three ACTION_BY_TOOL mentions occurred. Predictions are spans, with no inferred relations. |

## What changed

- Shared inference and prediction output in `src/inference/`, run recording in `src/training/runtime.py`, study, controls, examples, timing, plots and campaign code in `src/evaluation/`. Entry points below live in `scripts/`. See [study settings](../configs/study.yaml) and [training inventory](tables/training.csv).
- Updated README, PLANNING, related work and protocol documents, including the test rules and repository ignore policy. No modification of the Member A partition, preprocessing, prompt policy or manuscript section.
- Added executed [model](../notebooks/demos/04_models_and_predictions.ipynb) and [analysis](../notebooks/demos/05_results_and_errors.ipynb) notebooks, run records under `outputs/experiments/study/`, generated [tables](tables/), [figures](figures/) and [English paper](lncs/main.tex). The optional reading copy uses `src/reporting/review.py`.

## Commands used

From the repository root in PowerShell, follow the [environment and private checkpoint instructions](../README.md) first. The recorded release is `0c1f18acee6a7e6b43e8` with manifest SHA-256 `cf02a684c12c9e2a82bb072d49f919664eb9af0bb5944311ba1d701eef4c1521` and split SHA-256 `00a0339d4295332f0252cca32ceeabcb1ea02c34f5fd2f62bf93184d6378daed`. All 12 checkpoint files matched their SHA-256 sidecars. Use the exact runs listed in [sources](tables/sources.json) to reproduce the paper tables. Training was only needed for seed 43. New training creates different directories and requires a separate reproduction checkout with updated study paths.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
# Executed once. Skip this block when using the existing weights.
& $py -u -m scripts.train --config configs/full_ka.yaml --seed 43
& $py -u -m scripts.train --config configs/joint.yaml --seed 43
& $py -u -m scripts.train_routers --config configs/routing.yaml --seed 43

# Run without competing GPU work. Skip to the next block for saved records.
& $py -u -m scripts.efficiency
& $py -u -m scripts.analyze_models --seeds 42 43
```

Derived tables, figures and notebook outputs are regenerated in place. Use a copy to preserve the delivered version. For a new study replace the three paths below with its run IDs.

```powershell
$base = "outputs/experiments/study"
$a42 = "$base/analysis-s42-20261212T151302629938Z"
$a43 = "$base/analysis-s43-20261212T151341462683Z"
$eff = "$base/efficiency-s42-20261212T150700257566Z"
& $py -m scripts.research_tables --analysis $a42 $a43 --efficiency $eff
& $py -m scripts.run_demos
git diff --check
```

Both notebooks ran successfully. The optional proof was built with a separate Python interpreter containing ReportLab 4.4.9 via `python -m scripts.reading_proof`. See [LNCS build notes](lncs/README.md) for the official build.

## Held-out results

The single seed-42 campaign finished on 13 December 2026 with 12 prespecified points, 100 recipes, 554 sentences, 2,201 mentions and 7,200 timed batches. The private campaign directory remains under `outputs/heldout/` keyed by the original digest. Test is exposed. Do not repeat, tune or replace an operating point.

| Measure | E1 | E2 | E5 primary | E5 supplementary |
| --- | ---: | ---: | ---: | ---: |
| Type threshold | — | — | 0 | 0.10 |
| Total type queries on full split | — | 5,540 | 5,540 | 3,350 |
| Correct / spurious / missed | 1973 / 234 / 228 | 2011 / 218 / 190 | 2011 / 218 / 190 | 2002 / 215 / 199 |
| Exact micro-F1 | 89.52% | 90.79% | 90.79% | 90.63% |
| Macro-F1 | 61.97% | 72.24% | 72.24% | 71.81% |
| Rare recovered out of 70 | 2 | 35 | 35 | 34 |
| Batch 1 median / p95 ms | 36.90 / 48.54 | 39.64 / 68.52 | 47.51 / 71.85 | 43.50 / 62.61 |
| Batch 8 median / p95 ms | 41.80 / 55.85 | 48.79 / 67.13 | 56.76 / 75.83 | 49.26 / 70.02 |

**H1** has qualified support from median timing on this device. E2 gained 1.27 micro-F1 points over E1 with a paired recipe interval of +0.23 to +2.31. E2 recovered 33 more rare mentions and 38 more mentions overall. The training update budgets differ.

**H2** failed at the primary operating point. Batch-one median latency increased by 19.87% over E2 with the same spans. Supplementary E5 cut 2,190 queries and kept 98.88% type recall. The difference in micro-F1 was −0.16 points (paired interval −0.37 to +0.01). The observed quality tolerances held but batch-one median latency increased by 9.76%. Batch-eight latency increased by 0.97% while throughput increased from 167.45 to 181.18 sentences/s. Throughput uses all elapsed time and can diverge from the median. Batch-one E2 round medians ranged from 11.23 to 44.50 ms and selective E5 from 12.16 to 48.34 ms. No timings were removed. The larger batch gains were measured on validation only.

**H3** remains a qualified validation finding. The fixed test threshold gives E5 more queries than E6a, so unequal coverage confounds the rare recall comparison. E5 and E6b chose different sets on 49 sentences yet returned identical spans. The penalty reduced 3,400 queries to 3,350. E3 with nine labels reached 90.81% micro-F1, one fewer false positive than E2 with the same number of true positives. The primary configuration remains unchanged.

**Error propagation** was directly verified. The selector omitted 19 gold mentions. Filtering E2 to E5's selected types reproduced E5 exactly, removing nine correct spans and three false positives across 11 sentences. Only one tool action occurred. E2 and E5 both missed it.

## Execution and checks

The original [candidate](../configs/test_lock.json) was verified before access. Its validation rehearsal covered all 12 points. The initial signature check failed. Member B then explicitly authorized one run without separate signatures in the local file. No independent Member A sign-off was recorded. Both entries remain pending. The [amendment](../configs/test_authorization.json) and [diff](../docs/protocol/authorization.diff) bind that decision to this digest alone. The source inventory changed only in the two campaign authorization files. Checkpoints, data, experiment list, prediction logic, timing policy and scoring were unchanged.

The two historical commands were `python -m scripts.test_campaign check` and `python -u -m scripts.test_campaign run`. The first verified the amendment and execution state. The second repeated those checks and created the exclusive campaign directory. Do not invoke the run again.

Rebuild the derived artifacts without running any model on test.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.heldout_tables --audit-predictions
& $py -m scripts.run_demos --only 05
```

The prediction audit requires saved private predictions. Omit the audit argument to use only aggregate records. The [source receipt](tables/heldout/sources.json) records the two digests and input hashes. The [prediction audit](tables/heldout/prediction_audit.json) contains counts and hashes only. Independent checks recomputed micro-F1 from 120 per-type rows and median, p95 and throughput from all 7,200 raw timings. Notebook 05 completed all eight code cells. The Windows runner uses a selector event loop for ZeroMQ shutdown.

- [Extraction](tables/heldout/extraction.csv), [per-type](tables/heldout/by_type.csv), [difficult cases](tables/heldout/difficult.csv) and [paired intervals](tables/heldout/bootstrap.csv)
- [Timing](tables/heldout/efficiency.csv), [per-round medians](tables/heldout/rounds.csv) and [differences from full KA](tables/heldout/vs_full_ka.csv)
- [English test section](lncs/heldout.tex), [reading copy](lncs/heldout_review.pdf) and [portable LaTeX archive](lncs_heldout.zip)

## Before submission

Confirm author information, check the original course PDFs and verify attribution and redistribution terms. The original documents could not be opened on this host. The reading copy uses simplified typography and equations. Compile the official PDF with the Springer class following the [build notes](lncs/README.md). Keep the Git history, data, predictions and review files private.
