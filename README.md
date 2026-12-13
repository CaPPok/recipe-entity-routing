# Evaluating Adaptive Routing for Recipe Entity Extraction

**Course:** CO3133 — Deep Learning and Applications  
**Team:** 2 members  
**Domain:** Natural Language Processing / Food Information Extraction  
**Submission:** 13 December 2026  
**Research artifact:** Springer LNCS report, reproducible Python implementation, experiment records and model checkpoints

## 1. Project overview

This project studies **multi-type entity extraction from English cooking instructions**. Given a recipe sentence, a model identifies entity spans and their categories (food, cooking tools, actions, durations, quantities and states). The output is a machine-readable list of entity spans with character offsets and entity types.

**Research question.** Can a trainable entity-type selection mechanism reduce the inference cost of knowledge-augmented, type-specific token classification while preserving useful entity-level extraction quality, including recall for infrequent types?

**Proposed approach.** A lightweight, recall-aware entity-type router selects relevant types for a shared knowledge-augmented extraction model. The study evaluates prediction quality against actual inference latency and GPU memory consumption. The learned routing head and its training objective are the model-related contribution evaluated by controlled experiments.

The project targets **entity extraction**, not coreference resolution, relation extraction, recipe generation, or full cooking workflow construction.

### Example input/output

Input: `Add chopped onions and cook for 5 minutes.`

Illustrative output format (not a model prediction):

```json
{
  "text": "Add chopped onions and cook for 5 minutes.",
  "entities": [
    {"text": "Add", "type": "ACTION_BY_CHEF"},
    {"text": "chopped", "type": "FOOD_STATE"},
    {"text": "onions", "type": "FOOD"},
    {"text": "cook", "type": "ACTION_BY_CHEF"},
    {"text": "5 minutes", "type": "DURATION"}
  ]
}
```

Entity offsets must be returned in the actual prediction output and evaluated with exact-span matching. Annotated label conventions take precedence over illustrative examples.

## 2. Dataset and annotation protocol

| Dataset | Role | Notes |
| --- | --- | --- |
| [ReciFineGold](https://huggingface.co/datasets/nuhuibrahim/recifinegold) | Sole supervised data source | 500 procedures with original character spans. |
| [English Recipe Flow Graph (ERFG)](https://github.com/yamakata/recipe_dataset) | Local audit only | Training excluded pending reuse review. |
| [ReciFine](https://huggingface.co/datasets/nuhuibrahim/recifine) | Silver diagnostic only | A sampled prefix raised overlap concerns. No weak labels entered training. |

**Project partition.** Seed 42 assigns complete recipes to 300 train, 100 validation and 100 reserved test recipes. See `data/splits/`. Training seed 43 uses the same partition.

**Entity schema:** FOOD, TOOL, DURATION, QUANTITY, ACTION_BY_CHEF, ACTION_BY_CHEF_DISCONTINUOUS, ACTION_BY_FOOD, ACTION_BY_TOOL, FOOD_STATE, TOOL_STATE. Preserve the dataset's span and discontinuity conventions; do not silently map incompatible datasets into a unified scheme.

**Leakage controls:**

- Split by entire recipe, never by individual sentence.
- Detect exact and near-duplicate recipes across gold train/validation/test and any added ERFG/silver data.
- Keep validation/test texts out of training, pseudo-label generation and data-dependent preprocessing.
- Verify that task-adapted published checkpoints did not train on the held-out evaluation recipes. Use an independently initialized open-weight base encoder when provenance is uncertain.
- Tune thresholds, early stopping and hyperparameters on validation only. Run the held-out test only after configuration lock.
- Record data provenance, versions, license terms and all exclusions; do not redistribute restricted datasets or checkpoints.

## 3. Repository layout

```text
recipe-entity-routing/
├── configs/                        # Training and evaluation configurations
├── data/
│   ├── raw/                         # Source snapshots (see data handling below)
│   ├── interim/                     # Parsed records before final processing
│   ├── processed/                   # Tokenized examples and derived labels
│   ├── splits/                      # Recipe-level split IDs and manifests
│   └── audit/                       # Deduplication and annotation audit
├── src/
│   ├── data/                        # Data access, EDA helpers, token alignment
│   ├── models/                      # Joint NER, type-specific KA NER, router
│   ├── training/                    # Losses, optimizers, trainers, checkpointing
│   ├── evaluation/                  # Exact-span F1, routing recall, benchmarking
│   ├── inference/                   # Prediction and entity decoding
│   └── utils/                       # Seeds, configuration, logging
├── scripts/                         # Terminal entry points for project tasks
├── notebooks/
│   ├── eda/                         # Dataset exploration and plots
│   └── demos/                       # Demonstrations of commands and predictions
├── outputs/
│   ├── eda/                         # Dataset summaries and EDA figures
│   ├── experiments/
│   │   ├── baselines/               # Single-pass and full-KA runs
│   │   ├── proposed/                # Full routing model runs
│   │   └── ablations/               # Component removal/control runs
│   └── predictions/                 # Prediction examples and error analysis
├── reports/
│   ├── figures/                     # Publication-quality charts
│   ├── tables/                      # Experiment tables
│   └── lncs/                        # LaTeX source and final report artifacts
├── docs/
│   └── RELATED.md                   # Papers, official links, dataset sources and notes
└── README.md
```

The repository includes the data pipeline, EDA, B0 checks, exact-span scoring, both BERT baselines and selective routing. B0 smoke results are in `outputs/acceptance/b0/`.

## 4. Research workflow and responsibilities

| Course step | Member A | Member B |
| --- | --- | --- |
| Step 1: Problem and data | Source audit, annotation schema, duplicates and EDA | Literature, research design and experiment plan |
| Step 2: Preprocessing and training | Recipe splits, character offsets, token targets and batches | Training design, E1/E2, learned routing and controls |
| Step 3: Metrics | Supply hand-checked span fixtures and difficult-case definitions | Exact entity evaluator and latency/memory benchmark |
| Step 4: Experiments | Data freeze and provenance verification | E1–E6b experiments, ablations, validation selection, final test and prediction error analysis |
| Step 5: Reproducibility | Data commands, requirements, EDA notebooks and data access | Training, evaluation, inference, run records and checkpoints |
| Step 6: LNCS report | Dataset, EDA and preprocessing | Related work, method, experimental settings and results |

The team shares responsibility for protocol, release and manuscript review. The single-run change in the review process is recorded in [the test protocol](docs/protocol/test_lock.md). See [the data handoff](docs/protocol/data_handoff.md) and [data contract](docs/protocol/data_contract.md).

## 5. Data exploration and preprocessing

EDA must inspect recipe count, source/licensing, per-type span counts, utterance and recipe lengths, type presence per sentence, co-occurrence, class imbalance, missing or malformed spans, gold/silver distribution differences, and exact/near duplicates. Report how often fewer than all ten types appear; this validates the compute-saving motivation for selective routing.

Preprocessing includes recipe-level split manifests, lossless text handling, character-span validation, tokenizer/subword alignment, task-specific BIO targets and multi-label type-presence targets for the router. Preserve original text and offsets for evaluation.

Expected EDA artifacts are stored under `outputs/eda/`; plots used in the paper are copied or regenerated into `reports/figures/` from recorded data.

## 6. Experiments and evaluation

| ID | Configuration | Purpose |
| --- | --- | --- |
| E1 | Joint multi-type NER, single encoder pass | Fast and credible non-KA baseline |
| E2 | Knowledge-augmented type-specific NER, all types | Strong full-KA reference |
| E3 | Full-KA plus fixed top-k / frequency selection | Non-learned routing control |
| E4 | Full-KA plus learned router | Test effect of routing learning |
| E5 | Full-KA plus recall-/cost-aware routing objective | Primary proposed model |
| E6a | E5 without positive class weighting | Isolate positive weighting |
| E6b | E5 without the probability penalty | Isolate cost pressure |

**Primary quality metric:** exact entity-span-and-type micro-F1 on human-labeled held-out data.  
**Supporting quality metrics:** macro-F1, per-type P/R/F1, support counts, type-presence recall and a predefined difficult-case analysis.  
**Efficiency metrics:** synchronized median/p95 end-to-end latency, peak GPU memory, number of encoder calls and average selected entity types; report hardware and batch size.  
**Comparisons:** same splits, tokenizer conventions, matched backbone where applicable, explicit training budgets and repeat seeds when feasible. Never choose examples or thresholds using final test results.

A reduced encoder-call count is not a substitute for measured end-to-end latency. Always report E1, even when E2 is the research baseline.

### Final held-out results

The [single campaign](reports/tables/heldout/sources.json) evaluated 554 sentences from 100 unseen recipes with 2,201 gold entities. All results below use seed 42. Latency is the pooled median in ms per batch from three rounds on one RTX 5050 Laptop GPU.

| Operating point | Micro-F1 | Macro-F1 | Rare TP / 70 | Queries per sentence | Batch 1 | Batch 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 joint | 89.52% | 61.97% | 2 | — | 36.90 | 41.80 |
| E2 full KA | 90.79% | 72.24% | 35 | 10.00 | 39.64 | 48.79 |
| E5 primary, threshold 0 | 90.79% | 72.24% | 35 | 10.00 | 47.51 | 56.76 |
| E5 supplementary, threshold 0.10 | 90.63% | 71.81% | 34 | 6.05 | 43.50 | 49.26 |

E2 gained 1.27 micro-F1 points over E1. Its paired 95% recipe interval was +0.23 to +2.31 points. E5's primary all-type fallback preserved E2's predictions but increased batch-one latency by 19.87%. At 0.10 E5 retained 98.88% type recall while reducing queries by 39.53%. Its micro-F1 difference from E2 was −0.16 points (paired interval −0.37 to +0.01). Median batch-one latency increased by 9.76%. The 10% speed target failed. Round medians varied substantially. No timings were discarded. The wider scaling study below is validation only.

See [all 12 points](reports/tables/heldout/extraction.csv), [24 timing summaries](reports/tables/heldout/efficiency.csv), [round medians](reports/tables/heldout/rounds.csv), [paired intervals](reports/figures/heldout_intervals.png) and the [research handoff](reports/HANDOFF.md).

### Recorded validation results

The [seed-42 report](outputs/experiments/validation_seed42.md) links all training runs, the 87-point search, the repeated benchmark and a supplementary interleaved comparison. On 549 validation sentences E1 achieved 88.60% exact micro-F1 and E2 reached 89.91%. E1 had the lowest median batch-1 latency. No E5 candidate met both quality and speed targets in screening. The primary E5 fallback selected all types.

In the supplementary run at threshold 0.10, E5 achieved 89.76% micro-F1 and 98.60% type-presence recall with 6.32 queries per sentence. Its median batch-1 latency was 41.27 ms versus 36.34 ms for E2 in that run. Both used a single batched BERT forward. These validation results show query savings and a latency penalty on the RTX 5050 Laptop.

### Replication and batch scaling on validation

Across seeds 42 and 43, mean exact micro-F1 was 88.96% for E1, 89.88% for E2 and 89.75% for supplementary E5 at 0.10. The two-seed sample SDs were 0.50, 0.04 and 0.01 percentage points. Training budgets differed between E1 and E2. At the 98% validation type-recall floor E5 and E6b tied on extraction micro-F1 within each seed. Their query difference changed sign. Weighting recovered more rare mentions at a fixed five queries but reduced overall F1 relative to E6a. The evidence for a cost penalty is weak.

In the separate seed-42 scaling study, E5 at 0.10 was slower than E2 at batch sizes 1 and 8 and faster at 16, 32 and 64. At 64, median latency fell from 318.14 to 220.18 ms per batch and throughput rose from 190.43 to 279.03 sentences/s. E1 remained fastest. All three used one extractor call per batch. At batch 1 the router alone took 5.02 ms in a separate synchronized profile. These results leave the original batch-1 target unmet.

See the [handoff and exact commands](reports/HANDOFF.md), [two-seed estimates](reports/tables/variability.csv), [batch measurements](reports/tables/efficiency.csv) and [course checklist](docs/protocol/acceptance.md).

## 7. Running the project

Use **Python 3.14** from the repository root. The [B0 acceptance record](docs/protocol/b0_acceptance.md) lists the versions actually tested on the RTX 5050 Laptop. Dependencies in `requirements.txt` are unpinned. Set up the environment once in Windows PowerShell. If `.venv` already exists, verify its Python version and reuse it.

```powershell
python --version
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m scripts.check_cuda --output outputs/acceptance/b0/cuda-py314.json
```

The CUDA check uses synthetic inputs and a randomly initialized BERT-base token classifier. It checks matrix multiplication, FP32 and AMP gradients and peak allocated memory without updating weights.

**Using the existing split**. On a fresh checkout with the verified interim files and train EDA, materialize the local release before loading it. The encode stage preserves recipe assignments. Run this stage again only when rebuilding the data environment, never inside training or evaluation.

```powershell
& $py -m scripts.prepare_data --config configs/data.yaml --stage encode
& $py -m pytest -q tests/data
& $py -m scripts.validate_data --config configs/data.yaml --smoke-size 64 --output-dir outputs/acceptance/b0
```

The B0 release is `0c1f18acee6a7e6b43e8`. The release ID includes the installed `tokenizers` version. Compare hashes against the acceptance record before using a rebuild. Stop for review on drift. Do not edit hashes. A fresh build may have a different manifest digest because it records the build commit and Python version.

**Full data rebuild by Member A**. Use a separate clean checkout and activate its environment first. These commands include partition creation and regenerate audit evidence.

```bash
python -m scripts.audit_dataset --config configs/data.yaml --download
python -m scripts.audit_erfg --download
python -m scripts.prepare_data --config configs/data.yaml --stage split
python -m scripts.run_eda --config configs/data.yaml --split train --download-silver
python -m scripts.prepare_data --config configs/data.yaml --stage encode
python -m scripts.validate_data --config configs/data.yaml --smoke-size 64
python -m pytest -q tests/data
```

`audit_dataset --download` retrieves the byte-pinned gold JSONL and tokenizer. `audit_erfg --download` retrieves and audits the two pinned ERFG archives for local descriptive analysis. `run_eda --download-silver` verifies a 24 MiB HTTP range and samples 10,000 rows for recipe-level Silver diagnostics. With cached inputs, omit the download flags. See the [dataset inventory](data/audit/dataset_inventory.md) for source terms, snapshot paths and manual staging.

With verified inputs and a completed audit, `python -m scripts.prepare_data --config configs/data.yaml` runs split, train EDA and encode. `python -m scripts.run_eda --split val` generates separate diagnostic tables. The main analysis uses train only. Historical raw, interim and processed files including test gold are tracked in Git. Ignore rules keep newly generated data directories local. Keep this checkout private until redistribution terms and packaging have been reviewed. For the three model-facing views, load the manifest named in `data/processed/latest.json`.

### E1 training and validation

Use the active Python 3.14 environment. The initial pretrained run needs the pinned BERT configuration and weights from Hugging Face or the local cache. The [joint configuration](configs/joint.yaml) specifies the expected revision and weight digest. A missing pretrained checkpoint fails the run. Smoke mode uses random weights in a separate directory.

```powershell
python -m pytest -q tests/evaluation
python -m scripts.train --config configs/joint.yaml --seed 42 --smoke
python -m scripts.train --config configs/joint.yaml --seed 42
```

Use the run directory printed by the training command. For the recorded seed-42 run on this machine, replay validation and predict on raw text with the following commands.

```powershell
$run = "outputs/experiments/baselines/E1-s42-20261210T132315077429Z"
python -m scripts.evaluate --run $run --split val
python -m scripts.predict --run $run --text "Add salt. Cook for 5 minutes."
```

An interrupted full run with a complete epoch checkpoint can resume via `python -m scripts.train --resume <run-directory>`. Keep its source, config, data and pretrained weights unchanged. A completed run cannot be resumed. Checkpoints and row-level predictions are local and ignored by Git. A fresh checkout needs to train its own run or retrieve the matching checkpoint from the team, then verify the recorded SHA-256. The [scoring protocol](docs/protocol/metric_spec.md) defines entity matching and checkpoint selection.

### Full KA and routing

Use the same pinned BERT initialization for E2. Its three labels are O, B and I. The prompt specifies the type. Each epoch uses all ten prompts per window, including negatives. Both BERT runs have an effective batch of 16 examples and select the earliest best validation micro-F1. E2 therefore has about ten times as many updates per epoch. E3 through E6b share the same frozen E2 checkpoint.

```powershell
python -m scripts.train --config configs/full_ka.yaml --seed 42 --smoke
python -m scripts.train --config configs/full_ka.yaml --seed 42
python -m scripts.train_routers --config configs/routing.yaml --seed 42 --smoke
python -m scripts.train_routers --config configs/routing.yaml --seed 42
```

The router smoke run uses 128 training sentences and E5. Full runs share the seed, training order, embedding and BiGRU architecture. Each router uses the earliest minimum of its own validation objective, with patience three and a 15-epoch limit. E4 uses masked BCE. E5 and E6b weight positives by the train negative-to-positive ratio clipped to [1,20]. E5 and E6a add 0.05 times the mean predicted probability. We fix a single positive coefficient to give all four objectives the same training budget. At inference a global threshold selects types, with highest probability as the fallback and first index breaking ties. E3 ranks types by train sentence frequency.

### Validation selection and timing

Use the full run directories printed by the commands above for `$ka`, `$e4`, `$e5`, `$e6a` and `$e6b`. Set `$run` to the E1 directory. Close other GPU jobs before measuring.

```powershell
python -m scripts.evaluate --run $ka --split val
python -m scripts.compare --joint $run --ka $ka --routers $e4 $e5 $e6a $e6b --config configs/routing.yaml
```

The [routing configuration](configs/routing.yaml) fixes the validation search. Screen k and thresholds using full KA predictions. Rerun quality-feasible points on raw validation sentences with actual selective execution. Require presence recall ≥98%, micro-F1 loss ≤1 percentage point against E2, and pooled rare recall loss ≤3 points when rare support reaches 30. Verify all-type equivalence. Use batch-1 median latency to select the fastest feasible point with at least 10% savings over E2, breaking ties by F1 then fewer queries. If no point qualifies, report the highest feasible F1 with latency as tie-breaker and flag the missed target.

Time each feasible point once for selection. Independently repeat timing for the selected methods three times in alternating order, using batches of 1 and 8 sentences, 20 warmups and 100 timed batches per round. Include tokenization, router, packing, transfers, BERT and decoding. Synchronize CUDA at both ends. Report latency per batch and separate query count from actual batched encoder forwards. All model selection and comparisons here use validation only. The final test procedure is recorded separately below.

In the comparison directory, `threshold_sweep.csv` contains the cached quality grid. `matched_controls.csv` shows the nearest grid point for each selector at five queries and at 98% recall, with the signed gap to each target. These are descriptive controls. `live_validation.csv` and `selection_times.csv` record actual selective execution for the screened points. `metrics_val.json`, `timings.csv` and `summary.csv` cover the chosen operating points. `diagnostics.json` groups false negatives and reports paired 95% percentile intervals from 1,000 recipe resamples. These intervals condition on the chosen checkpoints and thresholds and do not quantify training variability.

```powershell
# Set $comparison to the directory printed by scripts.compare
python -m scripts.plot_comparison --run $comparison
$tau = (Get-Content -Raw "$comparison/selection.json" | ConvertFrom-Json).points.E5.value
python -m scripts.predict --run $ka --router $e5 --threshold $tau --text "Add salt. Cook for 5 minutes."
```

## 8. Notebook demonstration order

The three data notebooks contain executed figures and tables and call the same scripts as the terminal workflow. Use the `.venv` kernel and set `REBUILD = True` in each notebook to rerun its stage. Use `DOWNLOAD = True` where shown if a snapshot is missing.

1. [Dataset and split audit](notebooks/eda/01_dataset_overview.ipynb) — sources, ERFG schema, annotation integrity, duplicates and recipe-level splits.
2. [Train EDA and routing](notebooks/eda/02_router_feasibility.ipynb) — length/truncation, label imbalance, co-occurrence, routing headroom and Silver diagnostics.
3. [Preprocessing walkthrough](notebooks/demos/03_preprocessing_walkthrough.ipynb) — sentence offsets, Joint/KA BIO, router targets, masked exceptions and real batches.
4. [Models and predictions](notebooks/demos/04_models_and_predictions.ipynb) verifies the seed-42 checkpoints and shows joint, full-KA and routed extraction on identical sentences.
5. [Results and errors](notebooks/demos/05_results_and_errors.ipynb) presents validation analyses followed by separate held-out tables, paired intervals and timing results.

Select the repository kernel, open from the repository root or `notebooks/demos/`, then run all cells in order. Alternatively use `python -m scripts.run_demos` to execute and save both notebooks from the root. Notebook 04 needs the local weights. Notebook 05 needs the saved tables and analysis records. No web application is included.

## 9. Run artifacts and reproducibility

Each training run records the experiment ID, seed, dataset/split hashes, configuration, checkpoint, environment and hardware versions, training history, validation metrics and runtime. Held-out test metrics are written only after the selected configuration is frozen.

Each run carries `config.yaml`, `environment.txt`, `provenance.json`, `training_history.csv`, `best_model.pt.json` and a completion record. The local `best_model.pt` is required for inference. [Training inventory](reports/tables/training.csv) gives the exact run directory names and SHA-256 values. Retrieve those directories privately from the training host under `outputs/experiments/{baselines,proposed,ablations}/`. The loading code verifies each weight file before deserialization. Check manually with `Get-FileHash -Algorithm SHA256 "$ka/best_model.pt"`. No weights are tracked. Training from scratch creates different run IDs. In a separate reproduction checkout, point `configs/study.yaml` at your new comparison, paired run and exact full training IDs. Do not edit the recorded lock or substitute checkpoints for this campaign.

### Reproduce the supplementary studies

The [study protocol](docs/protocol/study.md) distinguishes original selection from post-hoc analyses. Training commands in section 7 use seed 42. Run the following seed-43 commands once when rebuilding. Skip training on a machine with matching checkpoints.

```powershell
& $py -u -m scripts.train --config configs/full_ka.yaml --seed 43
& $py -u -m scripts.train --config configs/joint.yaml --seed 43
& $py -u -m scripts.train_routers --config configs/routing.yaml --seed 43
& $py -u -m scripts.efficiency
& $py -u -m scripts.analyze_models --seeds 42 43
# Use the three new RUN directories for $efficiency, $a42 and $a43.
& $py -m scripts.research_tables --analysis $a42 $a43 --efficiency $efficiency
```

Run GPU jobs one at a time. The report generator replaces derived validation tables and graphics. Use a separate checkout to preserve the recorded study when rebuilding. The [source index](reports/tables/sources.json) records the exact input folders under `outputs/experiments/study/`. New tables exclude held-out results. Batch-1 timings from different campaigns are not directly interchangeable.

### Held-out evaluation

The single-use test campaign used the [seed-42 lock](configs/test_lock.json). Before test access Member B explicitly authorized one run without the two individual signature records. The [protocol amendment](docs/protocol/test_lock.md) documents the authorization, source diff and unchanged scientific settings. There is no independently recorded Member A signature. The test set has been exposed. Preserve the private `outputs/heldout/<digest>/` directory. Do not repeat inference or select a new threshold using these results.

Run `python -m scripts.heldout_tables` to regenerate held-out tables from the completed records. This export requires the matching completion receipt. It reads aggregate metrics, diagnostics and timing records only. Add `--audit-predictions` to compare saved spans and selection decisions from E2, supplementary E5 and E6b without reopening test gold. See the [table definitions](docs/protocol/test_lock.md#reporting-after-completion).

### Packaging and attribution

The tested host used Python 3.14.6, PyTorch 2.11.0+cu128, CUDA 12.8, NVIDIA driver 610.91, Transformers 5.17.0, tokenizers 0.23.3, NumPy 2.5.5 and Matplotlib 3.11.2. Run environment files record the remaining packages. They are evidence, including host-local wheel paths. Install from the name-only requirements and the CUDA wheel index in section 7.

Raw snapshots, interim annotations and several older processed releases containing test labels remain in Git history. Ignore rules cannot protect previously tracked files. Keep this checkout private. Prepare an allowlisted source package without Git history, raw/interim/processed snapshots, private predictions, reviews or model weights. Review redistribution terms before sharing. Provide authorized access to the verified release and checkpoints separately. A public clone containing only the allowlisted files cannot reconstruct private inputs on its own.

The [English LNCS source](reports/lncs/main.tex) uses the [original dataset section](reports/lncs/dataset_and_preprocessing.tex). See [build and submission notes](reports/lncs/README.md). OpenAI Codex assisted with engineering, running experiments, analysis, graphics, notebooks and writing. Predictions came from the local models. The authors must verify the final claims, citations and required disclosure.

The final submission includes the **English Springer LNCS PDF** (Abstract, Introduction, Related Work, Proposed Method, Experimental Setup, Results and Analysis, Limitations, Conclusion, References) plus code, configuration, dependencies, trained weights or retrieval instructions, and commands that reproduce the reported tables and figures.

## 10. Related work and sources

The annotated reading list, dataset access links, and comparisons with prior work are maintained in [`docs/RELATED.md`](docs/RELATED.md).

- Goel et al. (2024), [Deep Learning Based Named Entity Recognition Models for Recipes](https://aclanthology.org/2024.lrec-main.406/).
- Yamakata et al. (2020), [English Recipe Flow Graph Corpus](https://aclanthology.org/2020.lrec-1.638/).
- Ibrahim et al. (2026), [Knowledge Augmentation Enhances Token Classification for Recipe Understanding](https://aclanthology.org/2026.eacl-long.127/).
- Ibrahim et al. (2026), [ReciFine: Finely Annotated Recipe Dataset for Controllable Recipe Generation](https://aclanthology.org/2026.findings-eacl.210/).
- Ventirozos et al. (2026), [RiCoRecA: Rich Cooking Recipe Annotation Schema](https://doi.org/10.3389/frai.2025.1550604).
- CO3133, *Deep Learning Bootcamp – Project Assignment* (2026).

**Research integrity:** Use accessible model weights and implementation, respect all dataset/model licenses, cite reused methods and code, preserve fair comparisons, and report unsuccessful experiments and limitations. No proprietary prediction API is part of the experimental solution.
