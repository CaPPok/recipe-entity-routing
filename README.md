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
│   ├── raw/                         # Downloaded source data (not committed)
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

The directory skeleton contains `.gitkeep` files to retain empty directories in Git. Source modules, scripts, notebooks, configurations, trained weights, and result files are added as the experiments are implemented.

## 4. Research workflow and responsibilities

| CO3133 stage | Member A — Data and baselines | Member B — Method and experiments |
| --- | --- | --- |
| Step 1: Dataset and research problem | Dataset provenance, EDA, duplicate audit | Related work, hypotheses, experiment plan |
| Step 2: Preprocessing and training | Recipe-level split, offsets/BIO alignment, base NER | Router labels, learnable routing head and loss |
| Step 3: Metrics | Entity-level evaluator, error inspection | End-to-end latency and GPU memory benchmarking |
| Step 4: Experiments | Single-pass / full-KA baselines, hard cases | Routing controls, ablations, quality–cost analysis |
| Step 5: Reproducibility | Data commands, environment and dataset README checks | Training/inference commands, checkpoints and run records |
| Step 6: LNCS report | Dataset and Experimental Setup | Related Work, Proposed Method, Results and Analysis |

Both members review dataset splits, verify experimental claims, reproduce selected runs and proofread the final submission.

The detailed task IDs, dependencies, required outputs and acceptance criteria are documented in the companion implementation plan.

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

The `scripts/` directory is the entry-point layer; reusable computation is implemented in `src/`. The command interface is:

```bash
# Setup once requirements have been added
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Dataset and EDA
python -m scripts.audit_dataset --config configs/data.yaml
python -m scripts.run_eda --config configs/data.yaml
python -m scripts.prepare_data --config configs/data.yaml

# Training
python -m scripts.train --config configs/joint.yaml --seed 42
python -m scripts.train --config configs/full_ka.yaml --seed 42
python -m scripts.train --config configs/router.yaml --seed 42

# Evaluation, benchmarks and inference
python -m scripts.evaluate --config configs/router.yaml --split val
python -m scripts.benchmark --run outputs/experiments/proposed/RUN_ID --batch-size 1
python -m scripts.predict --config configs/router.yaml --text "Cook the onions for 5 minutes."
```

These commands define the required CLI entry points; add the corresponding Python modules and configuration files before executing them. PyTorch must be installed with a build compatible with the local NVIDIA RTX 5050 GPU and driver. The exact Python/PyTorch/CUDA versions are recorded alongside experiments.

## 8. Notebook demonstration order

Notebooks are supplementary visual and explanatory material; reproducible experiment logic remains in `src/` and `scripts/`. The notebook sequence is:

1. `notebooks/eda/01_dataset_overview.ipynb`: inventory, label distribution, text lengths and duplicate audit.
2. `notebooks/eda/02_router_feasibility.ipynb`: types-per-sentence and co-occurrence analysis, class rarity and annotation examples.
3. `notebooks/demos/03_preprocessing_walkthrough.ipynb`: split manifests, offsets and BIO/token alignment.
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