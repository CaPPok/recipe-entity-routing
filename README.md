# Efficient Cooking Recipe Entity Extraction with Recall-Constrained Adaptive Routing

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
| [ReciFineGold](https://huggingface.co/datasets/nuhuibrahim/recifinegold) | Human-labeled data for supervised training, validation and held-out evaluation | 500 recipes; create and persist a recipe-level, deduplicated split. |
| [English Recipe Flow Graph (ERFG)](https://github.com/yamakata/recipe_dataset) | Additional annotated recipe data / comparison | 300 recipes; verify schema compatibility and duplicate overlap before inclusion. |
| [ReciFine](https://huggingface.co/datasets/nuhuibrahim/recifine) | Weak/silver training labels | >2.2 million recipes with machine-generated entity annotations; sample and audit before training. Never treat these annotations as gold test labels. |

**Initial gold split plan:** 300 train / 100 validation / 100 test recipes. The exact manifests and seed belong in `data/splits/`; these numbers are a project-specific split, not an official dataset split.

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

The repository includes the data pipeline, EDA, B0 checks, exact-span scoring and the E1 joint baseline. B0 smoke results are in `outputs/acceptance/b0/`.

## 4. Research workflow and responsibilities

| Course step | Member A | Member B |
| --- | --- | --- |
| Step 1: Problem and data | Source audit, annotation schema, duplicates and EDA | Literature, research design and experiment plan |
| Step 2: Preprocessing and training | Recipe splits, character offsets, token targets and batches | Training design, E1/E2, learned routing and controls |
| Step 3: Metrics | Supply hand-checked span fixtures and difficult-case definitions | Exact entity evaluator and latency/memory benchmark |
| Step 4: Experiments | Data freeze and provenance verification | E1–E7 experiments, ablations, validation selection, final test and prediction error analysis |
| Step 5: Reproducibility | Data commands, requirements, EDA notebooks and data access | Training, evaluation, inference, run records and checkpoints |
| Step 6: LNCS report | Dataset, EDA and preprocessing | Related work, method, experimental settings and results |

Both members review the protocol, release hashes, test lock and manuscript. See [the data handoff](docs/protocol/data_handoff.md) and [data contract](docs/protocol/data_contract.md).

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
| E6 | E5 with loss terms removed individually | Ablation of recall and compute components |

**Primary quality metric:** exact entity-span-and-type micro-F1 on human-labeled held-out data.  
**Supporting quality metrics:** macro-F1, per-type P/R/F1, support counts, type-presence recall and a predefined difficult-case analysis.  
**Efficiency metrics:** synchronized median/p95 end-to-end latency, peak GPU memory, number of encoder calls and average selected entity types; report hardware and batch size.  
**Comparisons:** same splits, tokenizer conventions, matched backbone where applicable, explicit training budgets and repeat seeds when feasible. Never choose examples or thresholds using final test results.

A reduced encoder-call count is not a substitute for measured end-to-end latency. Always report E1, even when E2 is the research baseline.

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

The current CLI accepts validation only. E2 and routing experiments, end-to-end benchmarks and the jointly reviewed test campaign are later phases.

## 8. Notebook demonstration order

The three data notebooks contain executed figures and tables and call the same scripts as the terminal workflow. Use the `.venv` kernel and set `REBUILD = True` in each notebook to rerun its stage. Use `DOWNLOAD = True` where shown if a snapshot is missing.

1. [Dataset and split audit](notebooks/eda/01_dataset_overview.ipynb) — sources, ERFG schema, annotation integrity, duplicates and recipe-level splits.
2. [Train EDA and routing](notebooks/eda/02_router_feasibility.ipynb) — length/truncation, label imbalance, co-occurrence, routing headroom and Silver diagnostics.
3. [Preprocessing walkthrough](notebooks/demos/03_preprocessing_walkthrough.ipynb) — sentence offsets, Joint/KA BIO, router targets, masked exceptions and real batches.
4. `notebooks/demos/04_models_and_predictions.ipynb`: baseline, full-KA and routed extraction on identical examples.
5. `notebooks/demos/05_results_and_errors.ipynb`: quality–latency comparisons, ablation tables and representative failure cases.

Notebooks must reference saved experiment records rather than re-entering metrics by hand. A web interface is not a required deliverable.

## 9. Run artifacts and reproducibility

Each training run records the experiment ID, seed, dataset/split hashes, configuration, checkpoint, environment and hardware versions, training history, validation metrics and runtime. Held-out test metrics are written only after the selected configuration is frozen.

Recommended run outputs include `config.yaml`, `environment.txt`, `best_model.pt`, `history.csv`, `metrics_val.json`, `metrics_test.json`, `predictions.jsonl` and `latency.json`. Keep large weights/datasets outside Git unless repository size and licenses explicitly permit them; provide data-access and checkpoint retrieval instructions in the submitted README.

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
