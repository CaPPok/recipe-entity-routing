# Evaluating Adaptive Routing for Recipe Entity Extraction

**CO3133 · Deep Learning and Applications**

[Paper source](reports/L01_2311111_2311012.pdf) · [Results](reports/tables/heldout/extraction.csv) · [Prediction demo](notebooks/demos/04_models_and_predictions.ipynb) · [Setup](#7-running-the-project) · [Run records](reports/HANDOFF.md)

## 1. Project overview

Given an English cooking instruction, the models return typed entities and their original character offsets. In our training set, a recipe instruction mentions **2.90 of 10 entity types** on average. We trained a router to decide which types a BERT extractor should look for before it processes a sentence.

**The router saved queries, but missed the single-sentence speed target.** At a supplementary threshold of 0.10, it used 39.53% fewer queries on held-out recipes and lost 0.16 micro-F1 points. Median latency increased by 9.76%. The full extractor already processes all ten queries in one batched encoder call.

## 2. Example predictions

> Heat the oil in a large pan. Add chopped onions and cook for 5 minutes.

The [saved E5 prediction](outputs/experiments/study/analysis-s42-20261212T151302629938Z/demo.json) selected ten types for the first sentence and six for the second. These three predictions use half-open character offsets into the original passage, so `text[start:end]` returns the extracted text.

```json
[
  {"type": "TOOL", "start": 24, "end": 27, "text": "pan"},
  {"type": "FOOD", "start": 41, "end": 47, "text": "onions"},
  {"type": "DURATION", "start": 61, "end": 70, "text": "5 minutes"}
]
```

This author-written example has no gold labels. The system extracts spans. It does not infer relations, resolve references across sentences or reconstruct cooking workflows.

## 3. Dataset

[ReciFineGold](https://huggingface.co/datasets/nuhuibrahim/recifinegold) supplied all supervised examples. The [split](data/splits/split_meta.json) assigns whole recipes to training (300), validation (100) and test (100). Silver and English Recipe Flow Graph data were used only for diagnostics.

The [ten labels and prompts](configs/types.json) cover food, tools, quantities, durations, food and tool states, chef actions and their continuations, and actions by food or tools. See the [dataset inventory](data/audit/dataset_inventory.md) for provenance and reuse terms.

## 4. Model architecture

E1 predicts all labels jointly. Full knowledge augmentation (KA) in E2 pairs each sentence with a description of each entity type. E3–E6b reuse the same frozen E2 extractor and vary how they select queries.

| Experiment | Selection rule |
| --- | --- |
| E3 | Top *k* types by training frequency |
| E4 | Bidirectional GRU router trained with binary cross-entropy (BCE) |
| **E5** | **Positive-weighted BCE plus a penalty on mean selection probability** |
| E6a | Unweighted BCE plus the penalty |
| E6b | Positive-weighted BCE alone |

[Architecture diagram](reports/figures/architecture.png) · [Study design](docs/protocol/study.md) · [Scoring rules](docs/protocol/metric_spec.md)

## 5. Experimental results

### Held-out evaluation

Training seed 42 · 100 test recipes · 554 sentences · 2,201 gold entities · NVIDIA GeForce RTX 5050 Laptop GPU

| Model | Exact micro-F1 | Macro-F1 | Queries per sentence | Batch 1 | Batch 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 · Joint BERT | 89.52% | 61.97% | — | 36.90 ms | 41.80 ms |
| E2 · Full KA | 90.79% | 72.24% | 10.00 | 39.64 ms | 48.79 ms |
| E5 · Primary, threshold 0 | 90.79% | 72.24% | 10.00 | 47.51 ms | 56.76 ms |
| E5 · Supplementary, threshold 0.10 | 90.63% | 71.81% | 6.05 | 43.50 ms | 49.26 ms |

A prediction must match the entity type and original character boundaries exactly. Latency is the median per batch over 300 measurements per configuration. [Round medians](reports/tables/heldout/rounds.csv) varied substantially.

- **Primary result.** No validation setting met both quality requirements and the 10% batch-1 speed target. The fallback queried all types, reproduced E2's spans and increased batch-1 latency by 19.87%.
- **Supplementary result.** At threshold 0.10, E5 retained 98.88% type-presence recall. It removed nine correct predictions and three false positives from E2. The paired 95% recipe bootstrap interval for the micro-F1 difference was −0.37 to +0.01 points.

[All 12 operating points](reports/tables/heldout/extraction.csv) · [Per-type scores](reports/tables/heldout/by_type.csv) · [Timing and memory](reports/tables/heldout/efficiency.csv) · [Error analysis](reports/lncs/heldout.tex)

### Validation and ablations

- **Batch size matters.** In the separate [validation benchmark](reports/figures/scaling.png), selective E5 was faster than E2 at batches 16, 32 and 64. At 64, median latency fell from 318.14 to 220.18 ms. The held-out study covered only batches 1 and 8.
- **Weighting helped some rare types.** At five queries per sentence, E5 recovered more rare mentions than E6a on both seeds but had lower overall micro-F1. The selection penalty showed [no consistent advantage](reports/tables/ablation.csv) at matched recall.

## 6. Repository structure

| Location | Contents |
| --- | --- |
| [`src/`](src/) · [`scripts/`](scripts/) | Data processing, models, training, inference, evaluation and command-line entry points |
| [`configs/`](configs/) · [`tests/`](tests/) | Experiment settings, pinned runs and correctness checks |
| [`notebooks/eda/`](notebooks/eda/) · [`notebooks/demos/`](notebooks/demos/) | Data exploration, preprocessing, prediction and error analysis |
| [`outputs/eda/`](outputs/eda/) · [`outputs/experiments/`](outputs/experiments/) | Training statistics, run metadata, histories and validation records |
| [`reports/`](reports/) · [`docs/protocol/`](docs/protocol/) | Tables, figures, LNCS source and evaluation protocols |

## 7. Running the project

Choose the workflow that matches what you want to verify. Commands use **Windows PowerShell** from the directory containing `README.md`. Use a fresh working copy for any rebuild.

| Goal | Files needed | GPU |
| --- | --- | --- |
| 1. Inspect the reported results | `source-code.zip` or a Git checkout | No |
| 2. Predict and replay validation | Source, verified data and `recipe-weights-seed42.zip` | CUDA |
| 3. Reproduce training and benchmarks | Source in Git, verified data and the pinned BERT initialization | CUDA |

### 7.1. Get the source code and model weights

- **ZIP** — Extract `source-code.zip` into an empty folder.
- **Git** — With [repository access](https://github.com/CaPPok/recipe-entity-routing), run `git clone https://github.com/CaPPok/recipe-entity-routing.git`. To update an existing checkout, run `git pull --ff-only` from the repository root.

**[Open the Google Drive folder](https://drive.google.com/drive/folders/1NiNjk1ebCf1LYZUtV_bftfH9WSVyaUvf?usp=sharing)**

- `heldout_results.zip` - Final test metrics and benchmark results, ready for inspection without rerunning evaluation.
- `recipe-weights-seed42.zip` — Download for prediction and validation.
- `recipe-weights-seed43.zip` — Add only for two-seed comparisons.

Unpack the weights into the folder containing `README.md` and merge the `outputs/` folders. You can view saved results without downloading weights.

### 7.2. Inspect results without running a model

Open [Notebook 05](notebooks/demos/05_results_and_errors.ipynb) with its saved outputs or inspect [held-out extraction](reports/tables/heldout/extraction.csv), [timing](reports/tables/heldout/efficiency.csv) and [paired intervals](reports/tables/heldout/bootstrap.csv). Compare the [validation results](reports/tables/extraction.csv) separately. CSV scores are fractions. The tables above use percentages.

**The test campaign is complete.** Do not repeat it or tune against its results. The [protocol](docs/protocol/test_lock.md) records the change. Only the team with the private campaign records can regenerate these test tables with `python -m scripts.heldout_tables`.

### 7.3. Set up Python

The recorded runs used Python 3.14.6, PyTorch 2.11.0+cu128, CUDA 12.8, Transformers 5.17.0 and tokenizers 0.23.3.

```powershell
python --version
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -c "import torch, tokenizers; print(torch.__version__, tokenizers.__version__, torch.cuda.is_available())"
```

### 7.4. Prepare the data

If the verified release is already installed, skip to validation below. For a fresh source ZIP, the commands below fetch the pinned [ReciFineGold and tokenizer files](configs/data.yaml), recreate the recipe split and prepare all three views. The ZIP excludes the underlying corpus and test annotations. Follow the [source terms](data/audit/dataset_inventory.md).

```powershell
& $py -m scripts.audit_dataset --config configs/data.yaml --download
& $py -m scripts.prepare_data --stage split
& $py -m scripts.run_eda --split train
& $py -m scripts.prepare_data --stage encode
```

For the optional external-data diagnostics, see [Notebook 01](notebooks/eda/01_dataset_overview.ipynb) and [Notebook 02](notebooks/eda/02_router_feasibility.ipynb). Neither Silver nor ERFG is needed for model training.

<details>
<summary>Required for replay from a fresh source ZIP · Verify rebuilt files against the original release</summary>

The model loader checks the entire manifest, including the build commit and Python version. A standalone ZIP has no Git history. Run this block **only in your freshly rebuilt ZIP copy** before loading the team's weights. It checks the original digest against the recorded E2 run, compares all scientific metadata and verifies each regenerated shard byte for byte. It preserves the local build metadata in `data/processed/rebuild_metadata/` when restoring the original metadata files. No labels, split assignments or recorded hashes are edited.

```powershell
@'
from pathlib import Path
from src.data.io import file_hash, read_json
import shutil

meta = Path("reports/release_metadata")
root = Path("data/processed")
ref = read_json(meta / "latest.json")
run = read_json(Path("outputs/experiments/baselines/E2-s42-20261212T134753160272Z/provenance.json"))
folder = root / ref["release_id"]
live = folder / "manifest.json"
original = meta / "manifest.json"
def science(path):
    return {k:v for k,v in read_json(path).items() if k not in ("base_git_commit","python_version")}
if (file_hash(original) != ref["manifest_sha256"] or ref["manifest_sha256"] != run["manifest_sha256"]
        or read_json(root / "latest.json")["release_id"] != ref["release_id"]
        or science(live) != science(original)):
    raise ValueError("Release mismatch")
for shard in read_json(original)["shards"].values():
    if file_hash(folder / shard["path"]) != shard["sha256"]:
        raise ValueError("Shard mismatch")
if file_hash(live) != ref["manifest_sha256"]:
    backup = root / "rebuild_metadata"
    backup.mkdir()
    for dest in (live, root / "latest.json"):
        shutil.copyfile(dest, backup / dest.name)
        shutil.copyfile(meta / dest.name, dest)
print("Verified", ref["release_id"])
'@ | & $py -
if ($LASTEXITCODE -ne 0) { throw "Stop and check the pinned inputs and environment." }
```

On any mismatch, consult the [data handoff](docs/protocol/data_handoff.md) or request the verified release from the team. Never relax a checksum check to load a model.

</details>

Validate the release on CPU. The smoke check should cover 64 examples per view (joint, KA and router).

```powershell
& $py -m scripts.validate_data --config configs/data.yaml --smoke-size 64
```

### 7.5. Load the trained models and predict

Each weight must sit next to its matching `best_model.pt.json`. The loader checks its digest automatically. See [all run IDs and hashes](reports/tables/training.csv) or the manual verification command in the ZIP's `START_HERE.md`.

```powershell
$exp = "outputs/experiments"
$joint = "$exp/baselines/E1-s42-20261210T132315077429Z"
$ka = "$exp/baselines/E2-s42-20261212T134753160272Z"
$e5 = "$exp/proposed/E5-s42-20261212T140241584993Z"
$text = "Heat the oil in a large pan. Add chopped onions and cook for 5 minutes."

& $py -m scripts.predict --run $joint --text $text
& $py -m scripts.predict --run $ka --text $text
& $py -m scripts.predict --run $ka --router $e5 --threshold 0.10 --text $text
```

The last command uses the supplementary setting from section 1. Use `--threshold 0` for the primary fallback. [Notebook 04](notebooks/demos/04_models_and_predictions.ipynb) also displays the selected types for each sentence.

<details>
<summary>Replay validation and run the demonstrations</summary>

```powershell
& $py -m scripts.evaluate --run $joint --split val
& $py -m scripts.evaluate --run $ka --split val
& $py -m scripts.run_demos
```

The evaluator checks both metrics and the prediction digest. Expected validation micro-F1 is **88.60% for E1** and **89.91% for E2**. The notebook command updates saved outputs. Use `--only 05` to run just the analysis notebook.

</details>

### 7.6. Reproduce experiments

New experiments record the Git commit and working tree. Use a separate local Git checkout with a valid `HEAD` for training, comparisons, profiling and fresh analyses. For a ZIP-only workflow, create a private Git snapshot of the source before adding any data or weights. A plain extracted ZIP is sufficient for the replay commands above. Keep all data and weights private.

<details>
<summary>Train the baselines and four routers from scratch</summary>

Use the data preparation steps above. When training from scratch, keep the newly generated manifest and skip the archive-only metadata restoration. Fresh training uses the pinned [BERT initialization](configs/joint.yaml) from Hugging Face or a local cache. The team's trained weights are optional for this workflow. Each command prints its new `RUN` directories.

```powershell
foreach ($seed in 42,43) {
    & $py -m scripts.train --config configs/joint.yaml --seed $seed
    & $py -m scripts.train --config configs/full_ka.yaml --seed $seed
    & $py -m scripts.train_routers --config configs/routing.yaml --seed $seed
}
```

Record the new directory names under `runs` in your working copy of [study.yaml](configs/study.yaml). Preserve the original release and test lock. New runs can differ due to hardware and software versions.

</details>

<details>
<summary>Compare thresholds, run controls and benchmark validation inference</summary>

First set `$exp`, `$joint`, `$ka` and `$e5` as in section 7.5. For a new training run, substitute all six of your own directories. Run GPU jobs one at a time.

```powershell
$e4 = "$exp/proposed/E4-s42-20261212T140211812390Z"
$e6a = "$exp/ablations/E6a-s42-20261212T140256997370Z"
$e6b = "$exp/ablations/E6b-s42-20261212T140324059950Z"
& $py -m scripts.compare --joint $joint --ka $ka --routers $e4 $e5 $e6a $e6b
$comparison = Read-Host "Paste the RUN directory printed by scripts.compare"
& $py -m scripts.paired --comparison $comparison --threshold 0.10
```

The comparison directory contains `threshold_sweep.csv`, `matched_controls.csv` and `selection.json`. Set `primary` and `paired` in your copy of [study.yaml](configs/study.yaml) to the two new project-relative paths. The efficiency script measures batches 1, 8, 16, 32 and 64 and profiles stages separately. The analysis needs both trained seeds.

```powershell
& $py -m scripts.efficiency
& $py -m scripts.analyze_models --seeds 42 43
```

</details>

<details>
<summary>Regenerate validation tables and figures from saved records</summary>

After data preparation, run the following in a disposable copy. This replaces derived validation tables and figures. It does not train a model or re-evaluate test. The paths below reproduce the submitted analysis. For a new experiment, use its two analysis directories and efficiency directory instead.

```powershell
$base = "outputs/experiments/study"
$a42 = "$base/analysis-s42-20261212T151302629938Z"
$a43 = "$base/analysis-s43-20261212T151341462683Z"
$eff = "$base/efficiency-s42-20261212T150700257566Z"
& $py -m scripts.research_tables --analysis $a42 $a43 --efficiency $eff
```

See the [validation source index](reports/tables/sources.json) and [handoff](reports/HANDOFF.md) for provenance and interpretation.

</details>

## 8. Limitations

- **Generalization remains uncertain.** The study used one English corpus and one GPU. E2 received 5,110 training updates versus 515 for E1. [Seeds 42 and 43](reports/tables/variability.csv) used the same split. Only seed 42 was evaluated on test.
- **Routing errors are irreversible.** At threshold 0.10, E5 excluded the types of 19 gold mentions. The full extractor would have recovered nine of them. Only one tool action occurred in the test set. See the [prediction audit](reports/tables/heldout/prediction_audit.json) and [per-type counts](reports/tables/heldout/by_type.csv).

## 9. References

The study builds on [knowledge augmentation for recipe understanding](https://aclanthology.org/2026.eacl-long.127/) and the [ReciFine annotation project](https://aclanthology.org/2026.findings-eacl.210/). The [related work notes](docs/RELATED.md) cover the annotation guidelines, model sources and differences between evaluation protocols.

## 10. Authors and AI disclosure

Prepared the data pipeline, annotation audit and preprocessing. Implemented the models and conducted the experiments. OpenAI Codex assisted with code, experiment execution, analysis and writing. The trained models produced all predictions.

Keep the working repository private because its history includes annotations. Distribute the source archive and authorized checkpoints separately. See the [LNCS build instructions](reports/lncs/README.md) and [course checklist](docs/protocol/acceptance.md).
