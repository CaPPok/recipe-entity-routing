# Evaluating Adaptive Routing for Recipe Entity Extraction

## CO3133 evidence and outstanding review

This crosswalk uses the six steps and 40-point rubric transcribed in [PLANNING.md](../../PLANNING.md). It is a checklist, not a grade. The course sample informed the emphasis on hypotheses, leakage, stopping and failed targets through its repository description. Direct PDF verification is pending.

| Step | Evidence | Remaining checks |
| --- | --- | --- |
| 1. Problem and data | Typed character spans, ten labels, 500 gold recipes, measured sparsity and train-only priors. See the [inventory](../../data/audit/dataset_inventory.md), [notebooks](../../notebooks/eda/) and [related work](../RELATED.md). | Verify any distribution permissions before packaging. No evidence for other languages. |
| 2. Preprocessing and training | Member A's unchanged recipe split, offset mapping, projection audit and EDA. Separate joint and type-specific BERT models plus four router objectives. [Training runs](../../reports/tables/training.csv) record actual budgets and checkpoint hashes. | E1 and E2 have different update counts. Reproduce with the pinned model revision and original prompts. |
| 3. Metrics | [Exact-span protocol](metric_spec.md), original gold support, class and subset counts, selection recall, synchronized latency, throughput, peak allocation and stage timings. | Synchronized profiling is diagnostic. Do not use its totals as official latency. |
| 4. Experiments | [Original study](../../outputs/experiments/validation_seed42.md), [supplementary evidence](../../reports/tables/sources.json), controlled budgets, recall floors, two validation seeds and [held-out seed-42 results](../../reports/tables/heldout/extraction.csv). | The [test campaign](test_lock.md) used a documented pre-access waiver of separate signatures. No independent Member A sign-off is recorded. Generalization beyond ReciFineGold remains untested. |
| 5. Reproducibility | [README](../../README.md), unpinned requirements, per-run environments and commands, immutable run IDs, checksum checks and [executed demonstrations](../../notebooks/demos/). | Arrange private release and checkpoint handoff. Verify author names, code package and disclosure. Tracked data requires controlled access. |
| 6. English report | [LNCS manuscript](../../reports/lncs/main.tex) includes Member A's section, formulas, figures, tables, the [test analysis](../../reports/lncs/heldout.tex), limitations and citations. | Validate against the course PDFs, fill author details, compile with official class and check final PDF. |

## Boundaries of the claims

H1 evaluates the overhead of full KA against a joint model. H2's original speed target concerns batch 1 and remains failed even if larger batches benefit. H3 requires matched cost. Raw threshold comparisons alone cannot establish protection of rare labels. Fixed top-k controls equalize query counts and leave lengths, selector cost and calibration as possible differences. Two seeds are descriptive. The recipe bootstrap does not measure model initialization variance.

## Reproduction hygiene

The coding session retained the prior seed-42 records and added fresh seed-43 and supplementary run directories. Development used training and validation. Only the final campaign consumed test gold for scoring. Subsequent reporting uses aggregate records. The existing release validator computes integrity hashes, including byte digests over split artifacts. It does not supply test labels to model development. The main provenance record is the specific run directory plus source hashes and training history. A Git commit alone does not represent this uncommitted checkout. The current source can reload the learned weights. Historical training and timing code hashes may differ after instrumentation. Keep the original records unchanged.

The raw snapshot, interim global and held-out annotations, and historical processed test shards are tracked. A software lock cannot prevent a collaborator with filesystem access from viewing them. Keep this checkout and its history private. A new allowlisted distribution must respect the dataset, BERT, tokenizer and ERFG terms. Exclude private annotations, text-bearing prediction files, unidentified ownership material, environment folders and private reviews. Keep approved author attribution and license notices. An AI assistant contributed code, analysis and prose. Human review and attestation are still necessary.
