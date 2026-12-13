# Related Work and Research Resources

**Project** — Evaluating Adaptive Routing for Recipe Entity Extraction
**Area:** Natural Language Processing · Recipe Understanding · Fine-Grained Token Classification  
**Course:** CO3133 — Deep Learning and Applications

This document indexes the research papers, datasets, implementations, and project references used in the study. Publication links point to the authors' or publishers' pages. The descriptions distinguish published contributions from the questions investigated in this repository.

## 1. Core Related Work

### [R1] Knowledge Augmentation Enhances Token Classification for Recipe Understanding (2026)

**Authors:** Nuhu Ibrahim, Robert Stevens, Riza Batista-Navarro  
**Venue:** EACL 2026, Long Papers, pp. 2776–2788  
**Paper:** https://aclanthology.org/2026.eacl-long.127/  
**PDF:** https://aclanthology.org/2026.eacl-long.127.pdf  
**Code and resources:** https://github.com/nuhu-ibrahim/ReciFine

**What the paper studies**

- Introduces knowledge-augmented, entity type-specific token classification with BERT and RoBERTa encoders (RecipeBERT-KA and RecipeRoBERTa-KA).
- Conditions each prediction on a description of the target entity type, reducing the output label space to BIO tags for that type.
- Compares five knowledge-context formats and evaluates seven food-related datasets, reporting best-in-benchmark performance on five of them.
- Uses a shared encoder architecture but processes each requested entity type as a separate prediction instance.

**Relevance to this project**

- **Primary methodological reference and full-type KA baseline (E2).**
- Establishes the type-specific input format and the main quality benchmark against traditional joint token classification.
- Motivates measuring the cost of predicting all entity types and testing whether a learned type selector can avoid unnecessary prediction instances.

**Important distinction:** The paper proposes knowledge augmentation and entity type-specific prediction. The project investigates *adaptive selection of entity types at inference time*; the efficiency benefit and any methodological novelty must be demonstrated by experiments and comparison with other routing approaches.

### [R2] ReciFine: Finely Annotated Recipe Dataset for Controllable Recipe Generation (2026)

**Authors:** Nuhu Ibrahim, Rishi Ravikumar, Robert Stevens, Riza Batista-Navarro  
**Venue:** Findings of EACL 2026, pp. 4058–4074  
**Paper:** https://aclanthology.org/2026.findings-eacl.210/  
**PDF:** https://aclanthology.org/2026.findings-eacl.210.pdf  
**Dataset collection and code:** https://github.com/nuhu-ibrahim/ReciFine

**What the paper studies**

- Presents ReciFine, a large collection of recipe instructions with fine-grained entity annotations for ten entity types.
- Reports more than 97 million extracted entities across approximately 2.2 million recipes, alongside a smaller human-annotated evaluation resource.
- Uses the extracted information to support more controllable recipe generation.

**Relevance to this project**

- **Primary data reference.** The large ReciFine dataset supplies automatically generated (*silver*) annotations, while ReciFineGold supplies human-annotated (*gold*) spans.
- Supplies the ten-type target schema used for NER, type-presence labels, per-type metrics, and error analysis.
- Makes it possible to study class imbalance, annotation quality, sentence lengths, and type co-occurrence before training a router.

**Important distinction:** The large-scale entity annotations are not equivalent to fully human-labeled ground truth. Gold evaluation must use human annotations, with careful checks for overlaps between sources and splits.

### [R3] Deep Learning Based Named Entity Recognition Models for Recipes (2024)

**Authors:** Mansi Goel et al.  
**Venue:** LREC-COLING 2024, pp. 4542–4554  
**Paper:** https://aclanthology.org/2024.lrec-main.406/  
**PDF:** https://aclanthology.org/2024.lrec-main.406.pdf

**What the paper studies**

- Studies NER on **ingredient phrases**, including ingredient names, amounts, units, and ingredient attributes.
- Compares statistical NER and fine-tuned neural architectures, including transformer-based models.
- Evaluates manually annotated, augmented, and machine-annotated ingredient data, discussing the impact of annotation quality and relatively rare entity labels.

**Relevance to this project**

- Background for food-domain NER baselines, annotation quality, class imbalance, and augmentation.
- Informs the EDA plan and per-class analysis, especially for infrequent entity types.

**Scope difference:** Ingredient-phrase extraction is not the same benchmark as fine-grained extraction from full cooking instructions. Its published F1 scores must not be compared directly with ReciFineGold scores as though they came from the same evaluation task.

### [R4] English Recipe Flow Graph Corpus (2020)

**Authors:** Yoko Yamakata, Shinsuke Mori, John Carroll  
**Venue:** LREC 2020, pp. 5187–5194  
**Paper:** https://aclanthology.org/2020.lrec-1.638/  
**PDF:** https://aclanthology.org/2020.lrec-1.638.pdf  
**Corpus information:** https://sites.google.com/view/yy-lab/resource/english-recipe-flowgraph

**What the paper studies**

- Introduces the English Recipe Flow Graph (ERFG) corpus, with recipe named-entity annotations and flow relations connecting ingredients, tools, actions, and intermediate products.
- Provides a benchmark for extracting structured cooking-process information beyond isolated entities.

**Relevance to this project**

- Provides a possible additional annotated resource and a foundation for the fine-grained recipe entity schema.
- Supports comparison of annotation conventions and evaluation on procedural recipe text.

**Important distinction:** ERFG is not automatically an independent test set. Before mixing it with ReciFineGold or other released resources, check recipe overlap, label mappings, provenance, and the original evaluation protocol.

### [R5] RiCoRecA: Rich Cooking Recipe Annotation Schema (2026)

**Authors:** Filippos Ventirozos, Mauricio Jacobo-Romero, Haifa Alrdahi, Sarah Clinch, Riza Batista-Navarro  
**Venue:** Frontiers in Artificial Intelligence, 2026  
**Paper:** https://doi.org/10.3389/frai.2025.1550604  
**Full text:** https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1550604/full  
**Code:** https://github.com/FilipposVentirozos/RicoReca

**What the paper studies**

- Defines a recipe annotation scheme for workflows, including named entities, relationships, coreference, and entity tracking.
- Investigates joint extraction with encoder–decoder models such as PEGASUS-X and LongT5.
- Targets structured execution of recipe instructions in automated or smart-kitchen settings.

**Relevance to this project**

- Establishes the distinction between **entity extraction** and more complete **workflow extraction**.
- Helps define project scope and downstream use cases without claiming that recipe workflow representation is new.

**Scope difference:** This project predicts entity spans and types; it does not claim to extract action–ingredient relations, resolve cross-sentence references, or construct a complete cooking workflow graph.

## 2. Dataset and Implementation Links

| Resource | Link | Intended use | Notes |
| --- | --- | --- | --- |
| **ReciFineGold** | https://huggingface.co/datasets/nuhuibrahim/recifinegold | Human-annotated supervision and final evaluation | Currently published as **500 rows in a single `train` split**; create fixed, recipe-level train/validation/test manifests and check duplicates. |
| **ReciFine** | https://huggingface.co/datasets/nuhuibrahim/recifine | Optional silver-label training data | Approximately **2.23 million rows**; audit quality, annotation conventions, and overlaps before use. |
| **ReciFine code and models** | https://github.com/nuhu-ibrahim/ReciFine | Method reference and implementation comparison | Reused code or weights require attribution and license compliance. Published task-trained checkpoints may overlap the chosen evaluation examples. |
| **ERFG corpus** | https://sites.google.com/view/yy-lab/resource/english-recipe-flowgraph | Optional second source / evaluation resource | Review schema compatibility and data provenance. |
| **RiCoRecA implementation** | https://github.com/FilipposVentirozos/RicoReca | Workflow-extraction related work | A different task scope from the primary NER experiments. |

**Dataset license:** The published ReciFine and ReciFineGold Hugging Face pages list **CC BY-NC 4.0**. Review the source licenses and terms before downloading, adapting, redistributing, or publishing derived resources.

**Data and checkpoint precautions**

1. Split entire recipes, not sentences extracted from the same recipe.
2. Check exact and near duplicates across gold, silver, ERFG, and final splits.
3. Keep gold validation/test data out of training and threshold selection, respectively; reserve test for final evaluation.
4. Do not assume an author's pretrained task checkpoint is safe for testing on a newly created holdout: verify the checkpoint's training data or retrain from an uncontaminated base encoder.
5. Preserve character offsets, span annotation conventions, and any discontinuous spans when preprocessing.

## 3. Comparison with the Proposed Research Direction

| Study | Main task | Method / resource | Connection to our experiment |
| --- | --- | --- | --- |
| Goel et al. (2024) [R3] | Ingredient-phrase NER | Traditional and neural NER benchmarks | Background on labels, noise, and NER baselines |
| Yamakata et al. (2020) [R4] | Recipe entities and flow graphs | ERFG corpus and flow annotation | Entity schema and procedural-text context |
| Ibrahim et al. (2026) [R1] | Type-specific recipe token classification | Knowledge-augmented BERT/RoBERTa | Main full-KA baseline; repeated type-specific prediction |
| Ibrahim et al. (2026) [R2] | Annotated recipe extraction and controlled generation | ReciFine / ReciFineGold resources | Main datasets and ten-type annotation schema |
| Ventirozos et al. (2026) [R5] | Recipe workflow extraction | Joint entity, relation and reference modelling | Broader task context, outside our primary scope |
| **This project** | Efficient multi-type recipe entity extraction | Recall-aware learned type selection for KA token classification | Test the **entity-level quality vs. measured inference cost** trade-off |

### Research questions

- **RQ1.** How accurately do the joint and type-specific models extract fine-grained entities?
- **RQ2.** Given observed type sparsity, can a learned selector reduce queries while retaining extraction quality?
- **RQ3.** What do positive weighting and the probability penalty change at comparable query budgets and recall?
- **RQ4.** Do fewer queries reduce latency or GPU memory after including router overhead? Include the joint baseline.
- **RQ5.** Which errors arise from routing, extraction and the limits of the data and representation?

The [study protocol](protocol/study.md) maps these questions to the original hypotheses. [Li et al. (2025)](https://machinelearning.apple.com/research/leveraging-power) provide a related example of routing for entity linking. This study decides which type descriptions to process before span extraction.

These are **project hypotheses**, not claims of results or established novelty. An improvement must be supported by reproducible experiments, ablations, and suitable baselines.

## 4. Course and Writing Resources

| Reference | Location | Purpose |
| --- | --- | --- |
| **CO3133 — Deep Learning Bootcamp: Project Assignment** | Course-provided PDF | Formal requirements, steps 1–6, evaluation rubric, deliverables, academic integrity |
| **When to Guess a Doodle: Scale Leakage, Stopping Rules and Coarse-to-Fine Answers for Early Sketch Recognition** | Course-provided sample report | Example of hypotheses, leakage audit, fair baselines, ablations, negative results, and LNCS reporting |
| **Springer LNCS author instructions / template** | https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj | Report structure and formatting |

For the executable experiment protocol, refer to the repository root [`README.md`](../README.md), tracked configurations in `configs/`, the data split manifests in `data/splits/`, and the final **Experimental Setup** section in `reports/lncs/`.

## 5. Reference and Citation Practices

- Cite the original research paper when discussing a method, result, dataset, or annotation scheme.
- Link to official publication pages, code repositories, and dataset cards rather than copying third-party PDFs into Git.
- Report published benchmark scores with their **specific dataset, split, label scheme, and metric**; scores across different tasks are not directly comparable.
- Preserve attribution for reused code, data, and pretrained models, and verify their licenses.
- Maintain the LNCS report's bibliography separately; this index is a reading guide, not a substitute for academic citations.
