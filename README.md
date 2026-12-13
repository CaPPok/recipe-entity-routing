# Evaluating Adaptive Routing for Recipe Entity Extraction

**CO3133 · Deep Learning and Applications**

[Paper](L01_2311111_2311012.pdf) · [Results](reports/tables/heldout/extraction.csv) · [Prediction demo](notebooks/demos/04_models_and_predictions.ipynb) · [Setup](#7-running-the-project) · [Reproduction guide](reports/HANDOFF.md)

In our training set, a recipe instruction mentions **2.90 of 10 entity types** on average. We trained a router to decide which types a BERT extractor should look for before it processes a sentence.

**The router saved queries, but missed the single-sentence speed target.** At a supplementary threshold of 0.10, it used 39.53% fewer queries on held-out recipes and lost 0.16 micro-F1 points. Median latency increased by 9.76%. The full extractor already processes all ten queries in one batched encoder call.

## 1. Example prediction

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

## 2. Held-out results

Seed 42 · 100 recipes · 554 sentences · 2,201 gold entities · NVIDIA GeForce RTX 5050 Laptop GPU

| Model | Exact micro-F1 | Macro-F1 | Queries per sentence | Batch 1 | Batch 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 · Joint BERT | 89.52% | 61.97% | — | 36.90 ms | 41.80 ms |
| E2 · Full knowledge augmentation (KA) | 90.79% | 72.24% | 10.00 | 39.64 ms | 48.79 ms |
| E5 · Primary, threshold 0 | 90.79% | 72.24% | 10.00 | 47.51 ms | 56.76 ms |
| E5 · Supplementary, threshold 0.10 | 90.63% | 71.81% | 6.05 | 43.50 ms | 49.26 ms |

A prediction must match the entity type and original character boundaries exactly. Latency is the median per batch over 300 measurements per configuration. [Round medians](reports/tables/heldout/rounds.csv) varied substantially.

- **Primary result.** No validation setting met both quality requirements and the 10% batch-1 speed target. The fallback queried all types, reproduced E2's spans and increased batch-1 latency by 19.87%.
- **Supplementary result.** At threshold 0.10, E5 retained 98.88% type-presence recall. It removed nine correct predictions and three false positives from E2. The paired 95% recipe bootstrap interval for the micro-F1 difference was −0.37 to +0.01 points.

[All 12 operating points](reports/tables/heldout/extraction.csv) · [Per-type scores](reports/tables/heldout/by_type.csv) · [Timing and memory](reports/tables/heldout/efficiency.csv) · [Error analysis](reports/lncs/heldout.tex)

## 3. Models

E1 predicts all labels jointly. E2 pairs each sentence with a description of each entity type. E3–E6b reuse the same frozen E2 extractor and vary how they select queries.

| Experiment | Selection rule |
| --- | --- |
| E3 | Top *k* types by training frequency |
| E4 | Bidirectional GRU router trained with binary cross-entropy (BCE) |
| **E5** | **Positive-weighted BCE plus a penalty on mean selection probability** |
| E6a | Unweighted BCE plus the penalty |
| E6b | Positive-weighted BCE alone |

[Architecture diagram](reports/figures/architecture.png) · [Study design](docs/protocol/study.md) · [Scoring rules](docs/protocol/metric_spec.md) · [Related work](docs/RELATED.md)

## 4. Validation and limitations

- **Batch size matters.** In the separate [validation benchmark](reports/figures/scaling.png), selective E5 was faster than E2 at batches 16, 32 and 64. At 64, median latency fell from 318.14 to 220.18 ms. The held-out study covered only batches 1 and 8.
- **Weighting helped some rare types.** At five queries per sentence, E5 recovered more rare mentions than E6a on both seeds but had lower overall micro-F1. The selection penalty showed [no consistent advantage](reports/tables/ablation.csv) at matched recall.
- **Generalization remains uncertain.** The study used one English corpus and one GPU. E2 received 5,110 training updates versus 515 for E1. [Seeds 42 and 43](reports/tables/variability.csv) used the same split. Only seed 42 was evaluated on test.

## 5. Data

[ReciFineGold](https://huggingface.co/datasets/nuhuibrahim/recifinegold) supplied all supervised examples. The [split](data/splits/split_meta.json) assigns whole recipes to training (300), validation (100) and test (100). Silver and English Recipe Flow Graph data were used only for diagnostics.

The [ten labels and prompts](configs/types.json) cover food, tools, quantities, durations, food and tool states, chef actions and their continuations, and actions by food or tools. See the [dataset inventory](data/audit/dataset_inventory.md) for provenance and reuse terms.

## 6. Repository guide

| Location | Contents |
| --- | --- |
| [`src/`](src/) · [`scripts/`](scripts/) | Data processing, models, training, inference, evaluation and command-line entry points |
| [`configs/`](configs/) · [`tests/`](tests/) | Experiment settings, pinned runs and correctness checks |
| [`notebooks/eda/`](notebooks/eda/) · [`notebooks/demos/`](notebooks/demos/) | Data exploration, preprocessing, prediction and error analysis |
| [`outputs/eda/`](outputs/eda/) · [`outputs/experiments/`](outputs/experiments/) | Training statistics, run metadata, histories and validation records |
| [`reports/`](reports/) · [`docs/protocol/`](docs/protocol/) | Tables, figures, LNCS source and evaluation protocols |

## 7. Running the project

**To inspect results**, open [Notebook 05](notebooks/demos/05_results_and_errors.ipynb) or the [saved tables](reports/tables/heldout/). No training or model download is needed to read them.

**To run predictions**, use PowerShell from the repository root. The [tested environment](docs/protocol/b0_acceptance.md) used Python 3.14.6, PyTorch 2.11.0+cu128, CUDA 12.8 and Transformers 5.17.0.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pip check
```

Obtain the matching data release `0c1f18acee6a7e6b43e8` and checkpoint archives from the project team. Extract `recipe-weights-seed42.zip` at the project root. Seed 43 is needed only for replication. The loader verifies the release and checkpoint hashes against the run records. See the [data handoff](docs/protocol/data_handoff.md) and [checkpoint inventory](reports/tables/training.csv).

```powershell
$ka = "outputs/experiments/baselines/E2-s42-20261212T134753160272Z"
$router = "outputs/experiments/proposed/E5-s42-20261212T140241584993Z"
$text = "Heat the oil in a large pan. Add chopped onions and cook for 5 minutes."

& $py -m scripts.predict --run $ka --text $text
& $py -m scripts.predict --run $ka --router $router --threshold 0.10 --text $text
```

<details>
<summary>Rebuild the data in a separate checkout</summary>

Use the pinned sources in [configs/data.yaml](configs/data.yaml). The audit and EDA commands also retrieve diagnostic resources. A rebuild can produce a different manifest digest if the Git revision or Python version changes. Preserve all checksum checks.

```powershell
& $py -m scripts.audit_dataset --config configs/data.yaml --download
& $py -m scripts.audit_erfg --download
& $py -m scripts.prepare_data --config configs/data.yaml --stage split
& $py -m scripts.run_eda --config configs/data.yaml --split train --download-silver
& $py -m scripts.prepare_data --config configs/data.yaml --stage encode
& $py -m scripts.validate_data --config configs/data.yaml --smoke-size 64
& $py -m pytest -q tests/data tests/evaluation
```

</details>

<details>
<summary>Train, validate and benchmark</summary>

Training requires the pinned BERT initialization from Hugging Face or a local cache. Use the new run paths printed by each command when reproducing the study in a separate checkout.

```powershell
& $py -m scripts.train --config configs/joint.yaml --seed 42
& $py -m scripts.train --config configs/full_ka.yaml --seed 42
& $py -m scripts.train_routers --config configs/routing.yaml --seed 42
```

The following commands use the recorded E2 path above and the runs pinned in [configs/study.yaml](configs/study.yaml). The two-seed analysis requires both checkpoint archives. See the [reproduction guide](reports/HANDOFF.md) for exact run IDs and table generation.

```powershell
& $py -m scripts.evaluate --run $ka --split val
& $py -m scripts.efficiency
& $py -m scripts.analyze_models --seeds 42 43
& $py -m scripts.run_demos
```

</details>

**Test status.** The single held-out campaign is complete. Member B waived separate signatures before test access. [The protocol](docs/protocol/test_lock.md) records the change and the absence of an independent Member A signature. Do not rerun test or tune against its results. With the original private records, `python -m scripts.heldout_tables` regenerates aggregate tables without running inference.

## Credits and distribution

Member A prepared the data pipeline, annotation audit and preprocessing. Member B implemented the models and conducted the experiments. OpenAI Codex assisted with code, experiment execution, analysis and writing. The trained models produced all predictions.

Keep the working repository private because its history includes annotations. Distribute the source archive and authorized checkpoints separately. See the [LNCS build instructions](reports/lncs/README.md) and [course checklist](docs/protocol/acceptance.md).
