# Validation study, seed 42

The data release is `0c1f18acee6a7e6b43e8`. Training used the 300 training recipes. Validation covers 100 recipes, 549 sentences and all 2,182 original gold entities, including projection exceptions. Test remained locked. No silver or ERFG supervision was added. All scores here are exploratory validation results.

## Training records

| Model | Selected epoch / trained | Updates | Train seconds | Peak allocated MiB | Parameters trained |
| --- | ---: | ---: | ---: | ---: | ---: |
| [E1 joint](baselines/E1-s42-20261210T132315077429Z/completed.json) | 3 / 5 | 515 | 112.98 | 2,103.43 | 108,907,797 |
| [E2 full KA](baselines/E2-s42-20261212T134753160272Z/completed.json) | 5 / 5 | 5,110 | 762.64 | 2,109.82 | 108,893,955 |
| [E4 unweighted](proposed/E4-s42-20261212T140211812390Z/completed.json) | 10 / 13 | 676 | 24.15 | 100.18 | 4,107,530 |
| [E5 weighted + cost](proposed/E5-s42-20261212T140241584993Z/completed.json) | 4 / 7 | 364 | 12.28 | 100.18 | 4,107,530 |
| [E6a cost only](ablations/E6a-s42-20261212T140256997370Z/completed.json) | 10 / 13 | 676 | 21.50 | 100.18 | 4,107,530 |
| [E6b weighted only](ablations/E6b-s42-20261212T140324059950Z/completed.json) | 4 / 7 | 364 | 12.22 | 100.18 | 4,107,530 |

Times sum the training loops in each history, excluding validation and checkpoint writes. Memory is the maximum recorded epoch peak including validation. Router rows cover the selector alone. E3 uses train frequencies and has no learned parameters of its own. All selectors use the same frozen E2 weights. Runs share an epoch cap within each family, with different realized update counts under early stopping. E1 was resumed from its existing final epoch to verify and finalize the record. E2 was trained from the pinned pretrained checkpoint. Reloaded E1 and E2 reproduced the ordered validation predictions, including when tokenizing the original sentences again. All four router logit streams passed checkpoint verification.

## Exact extraction

| Model | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | Rare recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 1,936 | 252 | 246 | 88.48% | 88.73% | 88.60% | 63.20% | 7/70 |
| E2 | 1,982 | 245 | 200 | 89.00% | 90.83% | 89.91% | 79.58% | 37/70 |

E2 gained 1.30 percentage points in micro-F1 over E1. The paired 95% percentile interval was +0.13 to +2.52 points from 1,000 resamples of whole validation recipes. This interval conditions on the chosen runs. One training seed cannot establish stability. E2 made 200 false negatives. In 50 cases a prediction had the same boundaries and a different type, 79 had a same-type overlap with a different boundary, and 71 had neither. These categories use that order of precedence.

## Operating points and measured latency

The [full quality sweep](comparison/comparison-s42-20261212T140405900679Z/threshold_sweep.csv) screened 87 points. [Live validation](comparison/comparison-s42-20261212T140405900679Z/live_validation.csv) evaluated 10 candidates. Cached and live spans can differ when changing the batch shape under BF16. For example, E5 at 0.10 scored 89.78% from filtered predictions and 89.76% in live execution. Use live values for comparisons. All-type predictions matched E2 exactly.

The primary E5 selection fell back to threshold zero because no quality-feasible E5 setting met the 10% batch-1 speed target in screening. E3 selected k=10 and all learned selectors selected all types. Consequently all five selectors reproduced E2's extraction metrics. A single screening round suggested E4 could save time even with all types enabled. The repeated rounds did not reproduce that result.

| Primary point | Batch 1 median / p95 ms | Batch 8 median / p95 ms | Batch 8 sentences/s | Batch 8 peak MiB |
| --- | ---: | ---: | ---: | ---: |
| E1 | 35.61 / 48.69 | 41.25 / 51.02 | 193.7 | 435.5 |
| E2 | 40.31 / 57.95 | 49.72 / 59.79 | 160.7 | 519.1 |
| E3 | 44.10 / 74.92 | 48.87 / 57.35 | 163.4 | 519.1 |
| E4 | 44.01 / 56.96 | 55.02 / 71.03 | 142.7 | 535.1 |
| E5 | 46.14 / 65.12 | 57.34 / 75.97 | 132.7 | 535.1 |
| E6a | 46.23 / 60.77 | 55.63 / 67.58 | 142.9 | 535.1 |
| E6b | 44.73 / 59.78 | 55.96 / 70.85 | 140.9 | 535.1 |

The [primary table](comparison/comparison-s42-20261212T140405900679Z/summary.csv) pools 300 timed batches per model and size across three rounds. Batch 1 covered 300 distinct sentences and batch 8 covered 549 with repeats. Measurements used the RTX 5050 Laptop GPU under the Acer Windows power plan. CUDA synchronization brackets live sentence-to-span inference. Loading weights and file I/O are excluded. The E3 all-types control does essentially the same work as E2. Its batch-1 median differed by 9.4%, illustrating timing variability on this laptop.

![Validation quality, latency and recall](comparison/comparison-s42-20261212T140405900679Z/validation_tradeoff.png)

## Supplementary fixed-threshold analysis

After observing screening variability and all-type fallback, we ran a separate diagnostic at 0.10, the highest threshold passing all quality guards for both E5 and E6b. This analysis does not replace the primary selection. The [live scores](comparison/comparison-s42-20261212T141034022676Z/metrics_val.json) compare every learned router at the same threshold. The budgets differ.

| Variant | Queries / sentence | Type recall | Skipped entities | Rare recall | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E4 | 3.78 | 94.66% | 86 | 26/70 | 89.47% | 74.82% |
| E5 | 6.32 | 98.60% | 22 | 37/70 | 89.76% | 79.40% |
| E6a | 3.75 | 94.54% | 88 | 26/70 | 89.44% | 74.75% |
| E6b | 6.41 | 98.73% | 20 | 37/70 | 89.81% | 79.50% |

E5 saved 36.76% of the type queries at a cost of 0.15 micro-F1 points relative to E2. The paired recipe bootstrap interval for the F1 difference was −0.33 to +0.03 points. E5 skipped 22 gold mentions and had ten fewer true positives than E2. Skipped mentions include entities E2 also missed. Weighting coincided with better rare recall and more queries. The cost term saved only 0.08 queries per sentence compared with E6b. These results do not isolate a clear benefit at identical cost.

The [interleaved timing table](comparison/comparison-s42-20261212T141034022676Z/summary.csv) contains 1,800 timed batches, with the model order rotated on each shared input. The three methods stayed resident together. We omit peak memory in this diagnostic. Compare timings within the same campaign.

| Point | Batch 1 median / p95 ms | Batch 8 median / p95 ms |
| --- | ---: | ---: |
| E2 | 36.34 / 52.32 | 43.72 / 59.96 |
| E5 at 0.10 | 41.27 / 55.27 | 49.18 / 67.68 |
| E6b at 0.10 | 40.51 / 56.77 | 50.17 / 67.14 |

E5 was 13.58% slower than E2 at batch 1 and 12.48% slower at batch 8 by pooled median. At batch 1 the slowdown occurred in all three rounds. At batch 8 the direction reversed in the third round. At both sizes E2 already fit every prompt into one BERT forward per batch. E5 reduced the number of pairs but still ran one BERT forward plus one router forward. The 10% reduction target was missed.

For this validation run, E1 gives the lowest batch-1 latency and E2 the strongest extraction quality without selector overhead. The evidence supports fewer type queries with selective routing. It does not support an end-to-end speedup. Review the code, release, hashes, operating points and test plan together before any held-out evaluation.

## Reproduction

Use the [repository instructions](../../README.md) for training. The following PowerShell commands replay the comparison with the local checkpoint directories. Each new comparison creates a fresh output directory. Timings and the resulting selection can vary.

```powershell
$run = "outputs/experiments/baselines/E1-s42-20261210T132315077429Z"
$ka = "outputs/experiments/baselines/E2-s42-20261212T134753160272Z"
$e4 = "outputs/experiments/proposed/E4-s42-20261212T140211812390Z"
$e5 = "outputs/experiments/proposed/E5-s42-20261212T140241584993Z"
$e6a = "outputs/experiments/ablations/E6a-s42-20261212T140256997370Z"
$e6b = "outputs/experiments/ablations/E6b-s42-20261212T140324059950Z"
python -m scripts.compare --joint $run --ka $ka --routers $e4 $e5 $e6a $e6b --config configs/routing.yaml
$comparison = "outputs/experiments/comparison/comparison-s42-20261212T140405900679Z"
python -m scripts.paired --comparison $comparison --threshold 0.10
python -m scripts.plot_comparison --run $comparison
python -m scripts.predict --run $ka --router $e5 --threshold 0.10 --text "Add salt. Cook for 5 minutes."
```

`$comparison` above points to the recorded primary comparison. Substitute the directory printed by the new run to analyze a fresh comparison. Each provenance file records the base commit, working-tree status, source hashes, release, split, hardware and command. The code was run from a working tree with changes. Use the recorded hashes with the code and checkpoint files, since the base commit alone cannot reconstruct the runs.
