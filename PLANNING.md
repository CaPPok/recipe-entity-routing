# Evaluating Adaptive Routing for Recipe Entity Extraction

**CO3133 implementation plan** · See the [current study protocol](docs/protocol/study.md) and [validation evidence](outputs/experiments/validation_seed42.md).
**Planning snapshot** — 9 December 2026 · two members · due Sunday **13 December 2026**  
**Status** — Historical proposal. The hypotheses, tolerances and falsification criteria below remain the original plan. The current README supersedes proposed file names and commands.

## 1. Start here

**[User] Member A owns the data pipeline. Member B owns all model training and evaluation, including E1 and E2.** This replaces the division in the team document §§7, 8, 10 and 12 and README §4. Do not assign the evaluator, baseline training, test runs or prediction error analysis back to A.

| Evidence label | Meaning and authority |
|---|---|
| **[Course]** | HK261_DL_BTL.pdf, pp. 1–5. Binding assignment requirements. |
| **[User]** | Latest explicit ownership clarification. Applies throughout this file. |
| **[Team]** | [BTL Deep Learning.docx](https://docs.google.com/document/d/1SlAl12uxgHstm3xe7WVR3Mv6IdsuonRYbK_bRESExao/edit?usp=drivesdk), 8 Dec plan, §§1–17, and recovered discussion [Tóm tắt đề tài](chatgpt-conversation://6b18d860-b6f4-83ec-b194-4cd299ddea3a). A design or reported source description, never a measured result. |
| **[Repo]** | README.md and docs/RELATED.md at 9afc244. The tracked project consists of documentation and directory placeholders at this snapshot. Recheck the working tree before editing. |
| **[Plan]** | Implementation choices proposed here. All unmarked operational instructions, schemas, thresholds and gates below have this status. Record changes before using them. |
| **[Verify]** | Open question requiring direct evidence. Keep unknowns null or explicitly pending. Never fill them with expected values. |

**First Codex session for A**

1. Read local instructions, this file, README and docs/RELATED.md. Run `git status --short` and inspect existing work. Preserve unrelated files. Reconcile the README ownership table when implementing the handoff.
2. Implement A0–A2 below first. Deliver a real inventory, a small synthetic contract fixture and audit failures before committing to a dataset parser. Do not download the full silver corpus.
3. Give B the fixture, type order, offset convention and batch signature immediately. B can implement the scorer and model interfaces in parallel. A continues through A3–A8.
4. At each handoff give changed paths, exact commands, test results, counts, hashes, unresolved issues and next dependency. A failed check blocks the affected release. Preserve diagnostic artifacts and continue independent work.
5. Keep work inside the assigned scope. A can validate gold round trips and loader tensors. B runs optimization, decoding predictions, all metrics, benchmarking and final evaluation. Both review the protocol, audit evidence and paper.

## 2. What the project must establish

**[Team §§1–3]** Extract typed spans from English recipe directions to support structured search by ingredient, action, tool or time. Accept one instruction sentence or a passage with retained boundaries. Return original character offsets, type and text for each entity. Include confidence only if its meaning and calibration are documented. Generation, nutrition advice, relations, coreference, complete workflow graphs, kitchen control and a web application are outside the study.

**Example, synthetic.** In `Add chopped onions and cook for 5 minutes.`, `onions` occupies [12,18) and `5 minutes` occupies [32,41). These illustrate coordinates. The audited annotation guide determines gold labels.

**Question.** Can a trainable sentence-level selector skip unnecessary knowledge-augmented (KA) type queries while retaining exact entity F1 and rare-type recall? Measure end-to-end time against all-type KA and place the result alongside a single-pass joint tagger.

| Hypothesis | Decisive comparison | Evidence against it |
|---|---|---|
| H1. All-type KA imposes material overhead. | A measures type sparsity. B times E1 and E2 under identical inputs and hardware. | Dense sentences or efficient batching leave little time to save. |
| H2. Learned selection preserves useful quality at lower cost. | E2, E3, E4 and E5 at matched budgets or recall, plus E1 on the same plot. | Selection misses entities, a frequency rule works as well, or overhead cancels savings. |
| H3. Positive weighting protects rare types under a compute penalty. | E5 vs E6a at comparable cost, E6b vs E4, with per-type support. | Gains vanish across seeds, arise only from selecting more types, or lack support. |

**[Team] Contribution boundary.** Type descriptions, BIO tagging and adaptive routing already have precedents. The candidate contribution is a trained ten-output selector with a recall-sensitive objective, explicit selection cost and validation-time recall constraint for type-specific recipe NER. JSON output, new data alone, a threshold alone or a copied implementation cannot establish it. B must check adjacent efficient NER, label pruning and conditional computation work before claiming distinctiveness. Avoid “first”, SOTA or universal speed claims.

### Prior work map [Team §2, §17 and Repo docs/RELATED.md]

| Reference | Use and boundary |
|---|---|
| [Ibrahim et al., EACL 2026](https://aclanthology.org/2026.eacl-long.127/) · [implementation](https://github.com/nuhu-ibrahim/ReciFine) | Direct KA reference. Inspect prompt formats, context order, negatives and decoder. Report deviations as a reimplementation. The reported five-of-seven result does not establish a score on this split. |
| [Ibrahim et al., Findings 2026](https://aclanthology.org/2026.findings-eacl.210/) | ReciFine source, fine-grained labels and machine annotations. Trace the origin of the human subset and annotation model. |
| [Yamakata et al., 2020](https://aclanthology.org/2020.lrec-1.638/) | ERFG entities and flow graphs. Check ancestry before claiming independent evaluation. |
| [Goel et al., 2024](https://aclanthology.org/2024.lrec-main.406/) | Seven-label ingredient phrases, augmentation and noisy supervision. Different task and denominator. |
| [RiCoRecA, 2026](https://doi.org/10.3389/frai.2025.1550604) | Richer workflow annotation. Do not extend this assignment to joint relation extraction. |
| [ARTER, 2025](https://machinelearning.apple.com/research/leveraging-power) | Adaptive entity linking precedent. Compare selector inputs, loss, decision unit and latency evidence. |
| *When to Guess a Doodle* [Team] | Structural example for hypotheses, leakage audit, stopping criteria and reporting failures. No results transfer. |

[Verify] These are leads from the project materials. Check original papers, code licenses, bibliographic metadata and protocols before citing specific published claims. Record reused files, commit, author, license, modifications and the team's original work separately.

## 3. Course requirements and evidence map

**[Course pp. 1–4]** 40 points, 40% of the course. A score of 30/40 or above denotes exceptionally high research quality. External submission is optional. No single score guarantees a grade.

| Category | Points | Evidence to preserve |
|---|---:|---|
| Method · problem and motivation | 4 | Input/output, use case, adequate data, imbalance and measured opportunity for routing |
| Method · contribution | 6 | Prior-work comparison, original selector and objective, falsifiable H1–H3 |
| Method · technical soundness | 6 | Architecture, gradients, alignment tests, justified training choices and trade-offs |
| Experiment · protocol and baselines | 5 | Leakage audit, unmodified base comparison, credible KA reference, identical scoring |
| Experiment · evidence and generalization | 7 | Measured quality and cost, controls, ablations, predefined subsets and variability where feasible |
| Experiment · analysis | 4 | Failures, limits, competing explanations, traceable run records |
| Presentation · report | 5 | Coherent English LNCS paper, figures, citations and precise claims |
| Presentation · code | 3 | Original organized implementation, environment, README, commands and attribution |
| **Total** | **40** | **Method 16 · Experiment 16 · Presentation 8** |

**[Course]** Inspect actual data. Explain why each processing and training choice fits. Fit on training data only, select on validation and reserve test for final evaluation. Build a working baseline first. Use accessible model weights and implementation under their terms. Do not feed project examples to closed APIs for predictions or labeling. No fabricated scores, uncited reuse, hidden failures, test tuning or selective comparisons. AI language assistance must be disclosed and checked by the authors. Negative results can support sound analysis but cannot prove an absent benefit.

**Two submissions** — an English PDF using the official Springer LNCS template with unchanged margins and font sizes, and original reproducible code with dependencies, configs, training/evaluation instructions and trained checkpoints or compliant retrieval instructions. [Course p. 5] Expert and compute support are possibilities only. Plan without them. [Verify] Submission portal, exact cutoff time and packaging rules.

## 4. Ownership and dependencies

| Course step / original task IDs | Member A | Member B | Joint release evidence |
|---|---|---|---|
| S1-01–05 | Inventory, schema, duplicates, EDA, data feasibility | Literature, design, checkpoint lineage review, hypotheses | research_design.md and experiment_plan.md |
| S2-01–04 | Recipe splits, token alignment, targets, collator, loader | **S2-03 and S2-04**, E1/E2 training and router implementation | Versioned sample batch and smoke log |
| S3-01–03 | Supply hand-checked span fixtures and subset metadata | **S3-01 and S3-02**, exact evaluator and timing harness | metric_spec.md reviewed against 5–10 examples |
| S4-01–05 | Freeze data, verify hashes, explain annotation issues | **All E1–E7 runs**, selection, errors, test, plots and tables | Signed lock and immutable final run list |
| S5-01–03 | Data CLIs, README data access, EDA notebooks, deterministic rebuild | Train/evaluate/benchmark/predict CLIs, checkpoints, environment and replay | Clean-environment reproduction log |
| S6-01–03 | Dataset, EDA, split and preprocessing sections | Method, model setup, metrics, results, limitations and related work | Both check abstract, introduction, conclusion, citations and submission |

A owns `src/data/`, data-facing scripts and `configs/data.yaml`. B owns `src/{models,training,evaluation,inference}/` and model configs. Agree on shared utilities, tensor shapes, prompt version and decoder rules before parallel changes. Store protocol documents under `docs/protocol/`.

## 5. Member A · implementation sequence

### A0 · Establish source inventory and access

**[Team §4, Repo] Source claims to verify against pinned releases**

| Source | Reported scale and role | Entry rule |
|---|---|---|
| [ReciFineGold](https://huggingface.co/datasets/nuhuibrahim/recifinegold) | 500 recipes, described as human annotated, one published train split | Primary supervised train/validation/test candidate. Verify rows vs recipes, annotation origin and source partitions. |
| [ERFG](https://github.com/yamakata/recipe_dataset) · [corpus](https://sites.google.com/view/yy-lab/resource/english-recipe-flowgraph) | 300 annotated recipes | Optional training addition **or** independent external check. Declare one role. Verify schema and independence first. |
| [ReciFine](https://huggingface.co/datasets/nuhuibrahim/recifine) | Over 2.2M recipes and 97M machine-extracted entities reported | Optional train-only silver. Stream a deterministic 10k–30k candidate subset if justified. No silver test scores as gold. |
| Goel ingredient phrases | Different seven-label task | Qualitative context only. No automatic label union. |

1. Add ignore rules before downloading. Exclude raw/intermediate text, caches, credentials, large weights and restricted predictions. Keep allowed manifests, policies and reproducible scripts. Store immutable snapshots in `data/raw/<source>/<revision>/`.
2. Record URL, revision or commit, retrieval UTC, source split, file name, bytes, SHA-256, collection process, annotator or generating model, licensing URL, permitted uses, redistribution constraints and citation. [Repo] CC BY-NC 4.0 is reported for both ReciFine cards. [Verify] Inspect the pinned terms, underlying texts, ERFG and model conditions separately. Unclear rights block affected reuse or distribution.
3. Implement source adapters in `src/data/sources.py`. Inspect field names, dtypes, nesting, nulls, malformed records, language, IDs and example annotations locally. Count rows, unique recipes, instructions, sentences, spans and distinct labels separately. Distinguish sample counts from full-corpus totals. Never infer a recipe from row position alone.
4. Write `data/audit/dataset_inventory.csv`, `source_schema.json`, `dataset_inventory.md` and `checkpoint_provenance.csv`. For optional absent sources give status and reason. B supplies weight revisions and training history. Quarantine adapted checkpoints with unknown exposure to held-out recipes. Start from accessible general-purpose base weights.

**Exit** — A can reconstruct every input and explain the meaning of a row. If gold access, human-label status or recipe grouping is unresolved, stop the supervised release and continue on synthetic fixtures.

### A1 · Normalize structure while preserving coordinates

Implement `schema.py` and `parse.py` in `src/data/`. Write immutable canonical records to `data/interim/`. Keep original source IDs and a reversible source-to-canonical mapping.

- Inspect whether directions are strings, arrays, tokens, BIO sequences or spans. Determine the source offset unit, inclusive/exclusive end and origin using annotated examples, repeated words, punctuation and Unicode. Document each conversion with a fixture. Reject ambiguous reconstruction.
- Preserve exact case, spacing, punctuation, fractions, degree signs, newlines and Unicode. Never strip, lowercase or normalize the model's coordinate text. A tokenizer may normalize internally only if its offsets trace back accurately.
- Prefer source-provided instruction boundaries. For passage segmentation persist sentence starts and ends. If only separate strings exist, retain instruction-local origins and a documented join map for any constructed recipe text. Do not claim constructed offsets were supplied. Merge boundaries that would split a gold span under a fixed policy or flag them. No gold-dependent segmentation at inference.
- Preserve original labels alongside the mapped type. Inspect unexpected aliases, missing types, repeated annotations, nested, overlapping, discontinuous and cross-boundary spans. A label containing DISCONTINUOUS does not establish the physical storage format. Never fill gaps between segments with invented entity text.
- Separate verified empty annotations from missing or partial supervision. Unknown is not a negative. Count and quarantine ambiguous records with source pointer, reason, action and reviewer. Never silently correct offsets with a first-substring search.

**Exit** — `data/audit/annotation_audit.csv`, `label_map.json`, `quarantine.jsonl` and reconciled counts. For each processing stage, input equals retained plus excluded plus pending at the same unit. Keep reason flags separate from mutually exclusive dispositions.

### A2 · Find duplicate families before partitioning

Implement `dedup.py`. Use a separate match key, never the coordinate text.

1. Compare namespaced source IDs, source URLs when available, raw hashes and normalized directions hashes. For matching only, apply Unicode NFKC, case folding and whitespace collapse. Preserve numbers and units. Use title as a candidate signal. A shared title or a generic “serve hot” sentence alone is insufficient.
2. For gold, compare all distinct recipe pairs where practical. A starting rule is token 5-gram Jaccard ≥0.85 for strong candidates and 0.70–0.85 for manual review. Inspect short recipes separately with token or character similarity. For large optional sources, index shingles with seeded MinHash/LSH and rescore candidates exactly. Log tokenizer, seed, bands and thresholds. These cutoffs are proposed, not verified operating points.
3. Review borderline pairs and sampled nonmatches without looking at model outcomes. Record both IDs, sources, scores, reasons, decision and reviewer in `data/audit/duplicate_audit.csv`. Keep a header even with zero matches. Resolve conflicting labels explicitly. Collapse identical copies to a deterministic representative with lineage. Keep related variants in one connected component, including transitive A–B–C chains. Inspect oversized components.
4. Freeze gold groups first. Screen every proposed external training recipe against gold, including near matches. Exclude matches to validation/test and uncertain candidates. Avoid double weighting train duplicates. Reject external evaluation overlap with any development data. If a new link bridges frozen partitions, invalidate the affected release and investigate before training.
5. Record cross-source overlap counts before/after filtering, exclusions and residual risk. Machine labels may encode information from a teacher trained on held-out gold even after text filtering. Without defensible teacher provenance keep silver out of the primary comparison.

**Exit** — `duplicate_groups.csv`, `exclusions.csv`, `dedup_policy.json` and a reproducible overlap matrix. No unresolved leakage candidate may enter the release. Approximate search cannot prove the absence of all semantic duplicates.

### A3 · Create a locked recipe-level split

**[Team]** Target 300 train / 100 validation / 100 test only if 500 eligible recipes and intact groups permit. This is a project split. It is not the authors' benchmark. [Plan] Otherwise target 60/20/20 by recipe count. Preserve related groups over exact quotas.

- Assign canonical recipes and their whole duplicate groups before generating windows, prompts or augmentations. Sort stable IDs, seed 42, place large groups first using remaining capacity with seeded tie breaks. Document algorithm/version. If a true official split exists, assess it before overriding it.
- Predeclare any group-level label balancing before assignment. Default to size-only assignment. Never reroll to improve scores or hide missing classes. Report deviations and unsupported classes. Keep split seed separate from model seeds.
- Save `data/splits/{train,val,test}.ids`, `split_manifest.csv`, `split_meta.json` and checksums. One row per retained recipe with source, revision, recipe ID, group ID, text hash and split. Persist auxiliary train IDs separately. Hash canonical sorted UTF-8 rows with LF endings, excluding timestamps and the digest field itself.
- Verify disjoint IDs, normalized hashes and accepted duplicate groups, complete eligible coverage and inheritance by all descendants. Screen augmented/pseudo-labeled data too. Do not fit vocabulary, weights, sampling, prompt examples or token limits on validation/test.
- Restrict test access to structural integrity checks and B's locked final job. Keep test targets outside development loaders and dashboards. Release descriptive test statistics for the paper after lock. If an integrity check fails, log it and version any rebuild. Do not use test outcomes to revise policy.

**Exit** — `data/audit/leakage_report.json` includes denominators, overlap counts, unresolved cases and pass/fail. Rebuilding with reordered input yields identical assignments and hashes.

### A4 · Turn EDA into a routing feasibility decision

Run structural inventory across sources for integrity. Use **gold train** for analysis driving design. Report validation diagnostics separately. Label optional silver sample size and selection method. Store plot data as CSV or JSON beside each figure under `outputs/eda/`.

| Question | Calculation | Required output / decision |
|---|---|---|
| Is the corpus usable? | Unique recipes, steps, sentences, spans, missing/empty, exact duplicates, exclusions, label provenance and representative train examples | summary.json, attrition.csv, audit reasons and bias discussion |
| Will text fit? | Recipe and sentence lengths in characters, words and actual subwords. p50/p90/p95/p99/max, fraction over 128 and 256 with special tokens and each KA prompt, affected spans | length_distribution.png, truncation.csv. Pick a shared coverage policy. |
| Which types are scarce? | Per type count entities, positive sentences, negative fully annotated sentences and positive recipes. Include zeros and proportions. | entity_type_counts.csv, entity_frequency.png. Inform train-only weights and rare bins. |
| Is there room to route? | Histogram of distinct types per sentence from 0 to 10, mean, median, p95, fraction below 10, empty rate, per-type prevalence and density | type_presence.csv, types_per_sentence.png, routing_opportunity.json |
| Which types travel together? | Binary presence matrix Y, pair counts YᵀY and conditional rate count(i,j)/count(i), undefined when denominator zero | type_cooccurrence.png and CSV. Explain common combinations and fragile rare pairs. |
| Where will BIO fail? | Offset/text mismatch, partial tokens, nesting, discontinuities, overlaps and lost supervision by type | annotation_audit.csv, coverage_by_type.csv, reviewed train examples |
| Does silver differ? | Compare length, density, prevalence and source mix. Manually inspect a seeded sample of positive and suspicious negative examples. | gold_silver_comparison.png, review log or explicit skipped reason. Drift is not proof of label error. |
| What could bias results? | Collection source, repeated templates, recipe length, English-only coverage, annotation policy, missing metadata | hard_case_definitions.md and dataset limitations |

For N fully annotated sentences and K=10, let `m_i = sum_j Y_ij`. Report `1 − sum(m_i)/(N*K)` as the fraction of all-type query instances absent from gold. With top-1 fallback also report `1 − sum(max(1,m_i))/(N*K)`. Include empty sentences in both denominators. These describe perfect-information query counts. They exclude router time, batching and merge cost. They cannot establish speedup or learned recall.

**Fixture check** — for three synthetic sentences with 0, 2 and 10 types there are 30 full queries, 12 gold-positive queries and 13 with fallback. Expected avoidable fractions are 60% and 56.67%. Use these values only in tests.

**Exit** — B can trace each chart to a split hash and discuss H1. If sentences are dense, flag limited headroom before extending training. Save hard-case definitions before final outcomes.

### A5 · Build targets and align tokens

1. Freeze `types.json`, tokenizer ID/revision, prompt text/order and special-token handling with B. Use a fast tokenizer exposing offset mappings and sequence IDs. Verify every labeled token maps to the instruction side. Never supervise the KA description.
2. Build three aligned views from the same sentence. Joint BIO has O plus B/I for each of ten types (21 labels). KA expands into ten sentence–type pairs with O/B/I and includes absent-type negatives where fully annotated. Router has one ten-bit vector per sentence based on original valid entities before BIO projection. Unknown types require a supervision mask.
3. Use all covered subtokens for BIO, B on the first and I on continuations, with a fresh B for adjacent entities. Ignore prompt, special, padded and unsupervised positions with -100. Real text outside entities is O only when known. Test [UNK], punctuation and partial-token boundaries. Reject unrepresentable boundaries from the loss projection with an explicit reason. Keep original gold for evaluation.
4. Flat BIO cannot encode all nested or discontiguous structures. Retain segment tuples and original entity IDs. Quantify collisions first. Default to masking ambiguous loss positions consistently, including any remaining fragment that would imply a false entity. Keep full representable supervision elsewhere. Do not merge gaps or delete challenging gold. If the source defines linked segments, agree on reconstruction and scoring with B before release. If unresolved, block the affected target and report coverage rather than silently changing the task.
5. Reserve prompt budget before slicing text. Use identical original-text windows across E1 and KA where possible, sized for the longest prompt. Use a deterministic overlapping window policy for long inputs. Retain sentence-relative offsets, unique token ownership for loss and a fixed stitching rule for B. Flag uncovered or boundary-split entities. Router targets remain sentence-level, with a documented long-input pooling strategy. No silent truncation.
6. Package split-specific datasets and collators. Use lazy KA expansion, dynamic padding, deterministic worker seeds and train-only shuffling. Persist local-to-parent mapping. Never route training examples using test labels. Provide B a fixture with expected alignment and a data-only smoke command.

**Exit** — Every original gold entity is traceable to an exact round trip or explicit exception. Show representability rates per view and type. Any unresolved meaning of the evaluation unit blocks comparison.

## 6. A → B interface · proposed v1

Freeze the wire format in `docs/protocol/data_contract.md`. These are internal fields, not assertions about upstream column names.

**Type indices** [Team labels, Plan order] — 0 FOOD, 1 TOOL, 2 DURATION, 3 QUANTITY, 4 ACTION_BY_CHEF, 5 ACTION_BY_CHEF_DISCONTINUOUS, 6 ACTION_BY_FOOD, 7 ACTION_BY_TOOL, 8 FOOD_STATE, 9 TOOL_STATE. Never rely on dictionary iteration. Joint O=0, B_j=2j+1, I_j=2j+2. KA O=0, B=1, I=2.

**Synthetic canonical sentence** · coordinates are zero-based, half-open Unicode code-point indices into the unmodified sentence. Add `sentence_start` to get parent coordinates. Each entity has one or more ordered nonempty segments. Compare each stored surface to its own slice.

```json
{
  "schema_version": "1.0",
  "source": "fixture",
  "revision": "v1",
  "recipe_id": "fixture:r1",
  "group_id": "g1",
  "sentence_id": "fixture:r1:s0",
  "split": "train",
  "text": "Add salt.",
  "sentence_start": 0,
  "sentence_end": 9,
  "annotation_status": "complete",
  "entities": [
    {"id":"e0","type":"ACTION_BY_CHEF","segments":[[0,3]],"surfaces":["Add"]},
    {"id":"e1","type":"FOOD","segments":[[4,8]],"surfaces":["salt"]}
  ],
  "presence": [1,0,0,0,1,0,0,0,0,0],
  "presence_mask": [1,1,1,1,1,1,1,1,1,1]
}
```

| Object | Required invariant |
|---|---|
| Recipe index | Unique namespaced ID, source revision, source pointer, raw SHA-256, normalized hash, duplicate group, partition and parent text reference |
| Processed row | Sentence ID, window ID, view, type ID for KA only, token IDs, attention mask, optional token type IDs, character offsets, text mask, ownership mask and labels where permitted |
| Joint/KA batch | int64 input_ids and attention_mask [B,L], int64 labels [B,L], optional int64 token_type_ids [B,L], KA type_id [B], offsets [B,L,2] with (-1,-1) for nontext, IDs retained as metadata |
| Router batch | Sentence inputs, float32 targets [B,10], boolean known mask [B,10]. No presence vector or gold-derived information enters prediction features. |
| Prediction written by B | run_id, recipe_id, sentence_id, selected_type_ids, predicted entities with type and ordered segments, optional calibrated scores. Keep gold separate until scoring. |
| Release manifest | schema_version, source/split/type-map/tokenizer/prompt/config hashes, code commit, counts, exception totals, shard paths and SHA-256 digests |

B denotes batch size and L padded sequence length. Store `data/processed/<release>/<split>/` with a manifest and separate protected gold sidecars. A loader must reject a stale schema, mismatched type order, altered split or unexpected prompt revision. B consumes the published manifest without resplitting, relabeling or fitting another preprocessing pipeline. Changing mapping, filtering, grouping, tokenization or windows increments the release and invalidates affected caches and comparisons.

## 7. A6–A8 · acceptance suite and release

Implement unit tests in `tests/data/` with synthetic examples plus a separate local integration suite against pinned data. Assertions below are targets, not passed tests.

| ID | Fixture or injected fault | Pass condition |
|---|---|---|
| A-01 | Missing source revision, corrupt file, unknown label, duplicate source ID | Deterministic failure or logged quarantine. No silent fallback. |
| A-02 | Empty entities vs null field vs partially annotated sentence | Complete empty gives ten known negatives. Missing labels cannot become all-O negatives. |
| A-03 | Repeated “salt”, ½, °C, emoji, CRLF, leading spaces, final punctuation | Correct occurrence and raw substring recovered. Out-of-range, reversed and mismatched spans rejected. |
| A-04 | Exact copies with changed IDs, near variants, shared title only, transitive duplicate chain | Confirmed family remains intact. Title-only match is reviewed. Review decisions replay identically. |
| A-05 | Shuffle input order, rerun same split seed, inject a duplicate across train/test | Same manifest hashes on valid rerun. Injected leak fails with offending group IDs. |
| A-06 | Silver/ERFG clone of val, augmented copy of test, unknown checkpoint ancestry | Affected records or weights blocked. No external example bypasses filtering. |
| A-07 | Change only held-out labels in a synthetic locked fixture | Training vocabulary, weights, frequencies, samples, prompts and fitted transforms remain identical. Development loader rejects test access. |
| A-08 | “Add salt.” example, two foods, adjacent entities and absent TOOL | Correct joint tags, two positive KA types and eight all-O text views for example. Repeated FOOD sets one bit. Adjacent spans restart B. |
| A-09 | Multi-piece word, prompt containing the target word, padding, special tokens | Text-only labels, correct B/I, all excluded positions -100. Exact decode on 100% of representable fixtures. |
| A-10 | Nested, multi-segment, same-type overlap and partial-token examples | Segment identity survives serialization. Unsupported cases logged and counted. No invented contiguous entity. |
| A-11 | Long sentence at the window edge and a span longer than capacity | Complete text coverage, no duplicate owned tokens, no silent lost span. Impossible case raises a recorded exception. |
| A-12 | EDA fixture with 0/2/10 types and a class absent from train | Counts reconcile, co-occurrence diagonal equals positive counts, fallback arithmetic correct, zero support explicit. |
| A-13 | Mixed-length batches, last short batch, all-masked example and modified label-map hash | Shapes/dtypes hold, masks respected, no supervised loss required from an all-unknown batch, incompatible release refused. |
| A-14 | Rebuild on a clean checkout from the same source revision | Stable IDs, counts, semantic hashes and split membership. Timing and retrieval timestamps excluded from equality. |

**A6** Run the suite and a 32–128-example training-partition data smoke test. Inspect a seeded sample of at least 5–10 examples by hand plus every exception category. Save expected vs reconstructed segments. B independently validates scoring on these fixtures.

**A7** Publish `data/processed/<release>/manifest.json`, audit reports, EDA, split hashes, label and prompt versions, dataset access notes, loader example and test log. Include counts of recipes, sentences, entities, windows, KA pairs, router examples, exclusions and unsupported spans. No restricted raw text in Git.

**A8** B loads all three views and confirms IDs, shapes, masks and offset round trips before optimization. Record acceptance in `docs/protocol/data_handoff.md` with release ID, commit, reviewer, date, exceptions and open blockers. If B finds a mismatch, fix it in A's pipeline and issue a new release. Never patch an experiment's data privately.

## 8. Member B · model, objective and experiment matrix

**[Team §§5–6]** Start with three inference paths. E1 processes the text once per window. E2 pairs it with each type description and runs a shared KA tagger. The proposed method runs a lightweight selector first, then sends only selected pairs through the same KA tagger. Merge predictions in original coordinates. Ten query instances can be batched in fewer than ten forward calls. Log both.

**Proposed two-stage implementation**

1. Fine-tune the same base encoder family separately for joint and KA token cross-entropy. Ignore -100 positions. Include KA negatives. Version prompts and BIO decoding. Freeze the chosen E2 checkpoint per seed and reuse it unchanged in E3–E7. The encoder, prompt, windowing, decoding and conflict policy remain identical.
2. Train an embedding plus one-layer BiGRU and ten sigmoid outputs, or a small MiniLM if justified by profiling. Use the same router family and initialization policy across learned variants. No gold types at inference except the explicitly isolated oracle.
3. For sentence i and type j let z be a logit, p=sigmoid(z), y the presence bit, M the known-label mask, and w the positive weight. A concrete differentiable implementation follows.

```text
L_presence = sum M * [w_j*y*softplus(-z) + (1-y)*softplus(z)] / sum M
L_cost     = mean_i [sum_j p_ij / K]
L_router   = alpha * L_presence + lambda * L_cost
S(x)       = {j where p_j >= tau_j}
if S(x) is empty, select argmax_j p_j with deterministic tie breaking
```

Use rows with known supervision for training. Skip all-unknown batches. Use stable BCE-with-logits. Start with alpha=1. For supported classes try clipped train negative/positive ratios, e.g. [1,20]. Log raw counts and cap. Never divide by zero or imply that an unseen class has learned positives. Flag zero-support types and predeclare a conservative always-query option applied consistently to learned variants. Include its cost.

Positive weighting is the false-negative pressure in this implementation. The mean probability is a smooth cost proxy, not the measured number of calls. The hard threshold receives no gradient. In two stages NER loss updates the extractor only, router loss updates the selector only. [Team alternative] Joint training would require documenting the gradient path for `L_NER + alpha*L_presence + lambda*L_cost`. Do not describe a joint objective as implemented if trained separately.

| ID | Fixed or changed component | Question and evidence |
|---|---|---|
| E1 | Joint 21-label BIO, one pass per window | Practical base. Does added complexity beat a cheap tagger at useful quality? |
| E2 | Shared full KA, all ten types | Reference for H1/H2. Record quality, batching, memory and time. |
| E3 | E2 restricted to globally frequent k types from train, e.g. k=1,3,5,7,10 | Nonlearned control. Select k on validation. At k=10 predictions must match E2. |
| E4 | E2 + learned unweighted BCE, w=1, lambda=0 | Value of learning vs frequency. Keep selection protocol comparable. |
| E5 | E2 + weighted BCE and positive cost coefficient | Main proposed model. Compare with E1–E4 at a locked operating point. |
| E6a | E5 with w=1, same positive lambda | Isolate positive weighting at matched cost. |
| E6b | E5 with lambda=0, same weights | Isolate cost pressure at matched recall. Removing both recovers E4. |
| E7 optional | E2 queried only for known gold-present types | Diagnostic perfect-presence oracle. No deployment claim, tuning or training. May remove false positives. It is not a mathematical upper bound on entity F1. |

**Budget and smoke gate.** [Team] Expected RTX 5050 Laptop, approximately 8 GB VRAM and 16 GB RAM. [Verify] Record actual GPU, driver, CUDA compatibility, available memory and wall time. Do not infer the training host from this checkout. Start Python 3.11, compatible PyTorch, transformers, datasets, pandas, NumPy, Matplotlib, pytest and YAML support. seqeval may be a secondary BIO check. Pin exact versions after a working install.

- [Team] Start with bert-base-uncased, max length 128 or 256 after A's audit, microbatch 4–8, accumulation, AMP where supported, AdamW and 3–5 epochs. Seeds 42, 43, optionally 44. Use DistilBERT across matched baselines if memory requires. Stream silver. Log effective batch size, supervised tokens, training examples, optimizer steps, time and trainable/total parameters.
- [Plan] Initial encoder LR 2e-5, fresh BiGRU LR 1e-3, weight decay 0.01, linear decay with 10% warmup, gradient clipping 1.0. Select best validation entity micro-F1 for E1/E2 with earlier epoch as tie break. For routers use the validation rule below. Fix epoch cap, patience, AMP dtype, optimizer groups and tuning budget in YAML. Explain choices and unequal KA expansion cost.
- Before a full run, B runs one epoch on 32–128 training examples, tests finite losses and nonzero intended gradients, checks frozen weights, reloads a checkpoint and compares deterministic predictions. Overfit a tiny fixture if learning fails. Verify higher positive weight increases pressure on a missed positive, cost gradients discourage high probabilities, lowering thresholds cannot remove selected types under fallback, and all-type routing reproduces E2. Record peak memory and projected wall time.
- Start gold-only. If extra supervision is justified, run matched data conditions for all affected methods and retain a gold-only control. Do not give E5 a stronger extractor or more training data without an explicit separate experiment.

## 9. B · selection, metrics and test lock

### Select the operating point without test access

[Plan] Agree on tolerances **before comparing outcomes**. Suggested pilot targets are ≥0.98 validation micro type-presence recall, ≤1.0 absolute percentage point micro-F1 loss against E2 and ≥10% lower median batch-1 latency. These are planning thresholds, not course requirements or observations. Define a rare-type guard with support counts before training. One option is ≤3 percentage points loss in pooled rare entity recall when at least 30 rare validation entities exist. Otherwise flag insufficient evidence and report counts. A micro constraint alone offers no individual-class guarantee.

1. Fit weights and E3 ranking on train. Predeclare a small cost grid such as 0.01, 0.05, 0.1 and global thresholds 0.05 through 0.95 in 0.05 increments plus all-types. Prefer a global threshold for small samples. Per-type thresholds require a minimum validation support rule and global fallback. Save the entire sweep.
2. Apply the same fallback and measurement conditions across learned variants. Search on validation for recall and F1 feasibility, then minimize measured latency among feasible candidates, breaking ties by higher F1 then fewer queries. Use identical tuning opportunity for controls and report matched-budget and matched-recall comparisons. Cached E2 predictions may accelerate quality sweeps. Time actual selective execution separately.
3. If no candidate meets all targets, present the frontier and failed targets. Predeclare a descriptive fallback point, e.g. highest validation F1 among recall-feasible candidates with latency as tie break. Do not move targets after seeing test. A validation constraint is not a guarantee on future recipes.

### Scoring contract

- **Primary quality ↑** — count one-to-one exact matches on (recipe ID, sentence ID, ordered segment tuple, type). Convert all views to identical coordinates. Deduplicate repeated window outputs deterministically. Do not credit partial spans, wrong types or unlinked segments as complete matches. Define any illegal I transition repair, e.g. start B when previous compatible tag is absent. Preserve cross-type overlap when allowed. Log conflicts.
- Micro P=TP/(TP+FP), R=TP/(TP+FN), F1=2TP/(2TP+FP+FN), after pooling counts. Report per-type P/R/F1 and support, and macro-F1 over types with gold support with the included type count. Show zero-support rows as undefined and retain their false positives in micro totals. For supported types with no predictions set F1 to zero. Token accuracy can hide missed entities.
- **Router recall ↑** — sum of selected true sentence–type pairs divided by all true pairs, plus per-type and macro views. Report zero-type sentence behavior, selected types per sentence and per recipe, and skipped gold entities. A missed type blocks all its spans. Presence recall weights a type once per sentence and cannot replace entity F1.
- **Hand checks** — perfect predictions give F1=1 on nonempty gold. A wrong type or boundary contributes one FP and one FN. One correct and one missed with no FP gives F1=2/3. Test empty sets, duplicate predictions, overlapping types, discontinuity and prompt leakage. Compare 5–10 hand-scored cases with A's fixture.
- **Hard cases** — freeze definitions in advance. Suggested bins are bottom three types by train positive sentence count with index tie break, sentences above train token p90, at least four distinct types, mixed action/state, empty sentences and multi-segment or overlapping annotations. Keep bins overlapping and report denominators. Gold-defined bins are scoring diagnostics only. No subgroup-specific test tuning.
- **Failures** — compare E2 and E5 on identical IDs. Separate selector misses, extractor misses despite selection, wrong type, boundary, false positive, stitching and annotation ambiguity. Report cases helped and harmed and choose examples by a recorded deterministic rule. Never remove difficult cases to improve metrics.
- **Variability** — use paired seeds and report individual values plus mean and dispersion when feasible. For uncertainty resample whole recipes or duplicate groups with replacement, pairing methods and recomputing pooled F1 differences, e.g. 1,000 draws and 95% percentile intervals. Report seed and unit. A single seed cannot establish training stability.

### Timing and memory

[Team] Primary efficiency ↓ is raw text to final spans on the same device, inputs, ordering, batch sizes 1 and 8, length mix, precision and decoding rules. Include tokenization, transfer, routing, prompt expansion, extraction, merge and synchronization. Exclude model loading and file I/O consistently. Avoid cached outputs. Give E2 a realistic batched implementation.

[Plan] Use evaluation and inference mode, 20 warmup batches then at least 100 timed batches where feasible, recording repetitions and unique inputs. Synchronize CUDA before starting and after work completes. Use a monotonic wall clock. Record raw times, median and p95 milliseconds **per batch**, throughput, peak allocated VRAM after resetting peak counters, optional reserved memory, router overhead, selected queries, actual encoder forwards, padding, parameter counts and training cost. Log hardware, power conditions and sequence lengths. Repeat timing rounds and alternate method order. If batch 8 fails, record OOM and compare a common feasible size.

Report `100*(1 − latency_E5/latency_E2)` and `100*(F1_E5 − F1_E2)` percentage points for fractional F1. Repeat against E1. Plot validation latency–F1 Pareto points and mark locked test configurations separately. Fewer queries with unchanged latency support only a query-count finding. If E1 dominates, state it.

### Final evaluation gate

B writes `docs/protocol/test_lock.md` and a machine-readable lock. Both review commit, release and split hashes, prompts, tokenizer, checkpoint digests, seeds, selected thresholds/k, loss coefficients, fallback, scorer, subsets, tolerances, timing plan and all scheduled comparisons. Fail closed on missing lock or drift. B runs one final evaluation campaign for the prespecified model/seed list. Log timestamps and IDs. Never select a seed or configuration from test outcomes. A replay verifies the same artifacts without tuning. Record any crash, partial output, justified rerun or contamination. If exposed outcomes influence redesign, disclose loss of independence and obtain a fresh untouched evaluation set before making confirmatory claims.

## 10. Execution and reproducibility

**[Repo]** These are CLI contracts to implement. No command below is certified runnable at this snapshot. Keep logic in src, commands in scripts and notebooks as consumers of saved artifacts. Run from repository root.

```bash
python -m venv .venv
# Activate .venv for the current shell and install the verified PyTorch build.
python -m pip install -r requirements.txt
python -m pip freeze > environment.txt
# On the NVIDIA training host
nvidia-smi

# A. Audit includes source parsing and duplicate grouping.
python -m scripts.audit_dataset --config configs/data.yaml
python -m scripts.prepare_data --config configs/data.yaml --stage split
python -m scripts.run_eda --config configs/data.yaml --split train
python -m scripts.prepare_data --config configs/data.yaml --stage encode
python -m pytest -q tests/data
python -m scripts.validate_data --config configs/data.yaml --smoke-size 32

# B. Example first seed after release acceptance
python -m pytest -q tests/evaluation tests/models
python -m scripts.train --config configs/joint.yaml --seed 42
python -m scripts.train --config configs/full_ka.yaml --seed 42
python -m scripts.train --config configs/router.yaml --seed 42
python -m scripts.evaluate --config configs/router.yaml --split val
python -m scripts.benchmark --run outputs/experiments/proposed/RUN_ID --batch-size 1
python -m scripts.benchmark --run outputs/experiments/proposed/RUN_ID --batch-size 8
python -m scripts.predict --config configs/router.yaml --text "Cook the onions for 5 minutes."
# Only B after both reviews. The lock enumerates all runs.
python -m scripts.evaluate --split test --lock docs/protocol/test_lock.json
python -m scripts.build_report_tables --lock docs/protocol/test_lock.json
```

[Plan] Define separate configs for E3, E4, E5, E6a, E6b and optional E7. Resolve RUN_ID and E2 checkpoint explicitly. E3 and E7 require no router training. Preserve the README default prepare command as an orchestration shortcut only when split and EDA prerequisites are satisfied. Record command line, working directory and configuration overrides.

**Run path** — `outputs/experiments/{baselines,proposed,ablations}/<run_id>/`. Never overwrite a completed run. Include experiment, seed and release in the run index.

| Files | Minimum content |
|---|---|
| config.yaml, environment.txt, provenance.json | Resolved settings, commit and dirty diff, Python/package lock, OS, CPU/GPU, driver, CUDA, model/tokenizer revisions, hashes and seeds |
| best_model.pt, training_history.csv | Model state or exact references, epoch, selection criterion, optimizer/scheduler and RNG state for resume, losses, validation metrics and runtime |
| metrics_val.json, threshold_sweep.csv, latency_benchmark.json | Counts, units, per-type support, operating points, raw timing reference, memory and measurement settings |
| metrics_test.json, predictions_test.jsonl, errors_by_type.csv | Created after lock only. Trace every scored example to its release, run and scorer. Protect licensed text. |
| run_index.csv, reproduction_log.md | Run IDs, command, success/failure, artifact checksums, table rows, reviewer and replay comparison |

Seed Python, NumPy, PyTorch, CUDA and workers. Record deterministic settings and unavoidable nondeterminism. Checkpoint hashes and input IDs must match on replay. Require identical discrete scores for saved predictions. Document numerical tolerances for fresh inference in advance and separate timing variation. B replays a checkpoint in a clean environment, A rebuilds data independently and witnesses the replay. Document data and weight retrieval with checksums, permitted storage and access instructions.

**Notebook order [Repo]** — A maintains notebooks/eda/01_dataset_overview.ipynb, 02_router_feasibility.ipynb and notebooks/demos/03_preprocessing_walkthrough.ipynb. B maintains 04_models_and_predictions.ipynb and 05_results_and_errors.ipynb in demos. Display the same inputs for E1/E2/E5 and include successes and failures from saved runs. No hand-entered results or duplicated training loops.

## 11. Schedule, risks and decision log

[Team §8, adapted ownership] Dates are milestones, not completion records. Catch up any unfinished 8 Dec items first.

| December 2026 | A | B | Gate |
|---|---|---|---|
| 8–9 | A0–A5, synthetic fixture, split and EDA, A6–A8 release | Lock RQ, implement scorer, model paths and small smoke run | D0 inventory and design. D1 valid loader and 32-example integration. |
| 10 | Review coverage and source exclusions, prepare paper tables | Train E1/E2, profile real time and memory, pilot E4 | D2 go/no-go by end of day |
| 11 | Freeze release, document hard bins, verify rebuild | E3–E6, validation sweep, repeated seeds where possible | D3 validation comparison, provisional conclusion |
| 12 | Review hashes, prepare dataset sections and figures | Lock, run final campaign, generate tables and failure analysis | D4 locked evidence and LNCS draft |
| 13 | Recheck data access, licenses, README and citations | Replay checkpoint, finalize claims and package weights | D5 both verify PDF and code before submission |

**10 Dec decision** — Continue if E1/E2 are correct, E2 overhead exceeds measurement noise, A finds routing headroom and the validation pilot suggests feasible recall with fewer queries. If a condition fails, report which one. Cut optional ERFG, silver, oracle, UI and wide sweeps first. Preserve E1, E2, the trained candidate and two component removals whenever feasible. If forced down to one clean baseline, explicitly record the missing comparison and narrow the claim. Never change the holdout to rescue results.

| Risk / trigger | Owner and response |
|---|---|
| Gold provenance, rights or recipe IDs unclear | A blocks affected data. Verify source or document inability to evaluate. |
| Contaminated teacher or task checkpoint | A traces exposure, B retrains from general weights. Omit unverifiable silver or weights. |
| Sparse classes, unstable thresholds or unsupported BIO | A reports coverage, B uses shared thresholds, counts and uncertainty. Limit conclusions. |
| Dense labels, slow router or fast E1 | B reports actual trade-off and negative evidence. Do not equate skipped pairs with time saved. |
| GPU OOM or late baseline | B reduces microbatch, uses accumulation and AMP, then matched smaller encoders. A validates any changed window policy. |
| Adjacent work already covers the mechanism | B documents overlap, states the narrow empirical question and identifies original implementation work. |
| Untraceable metrics or data drift | Both stop publication of affected rows, reconstruct from immutable artifacts or mark unavailable. |

**[Verify] Close before claiming completion** — actual source counts, label semantics, offset unit, grouping, overlap, licenses, teacher/checkpoint ancestry, supported hardware, real VRAM, runtime, EDA sparsity, model performance, novelty and submission time. For each open item maintain `date | owner | question | evidence path | decision | impacted release/runs | reviewer` in `docs/protocol/decisions.md`. Record failures as well as approvals.

## 12. Paper and submission checklist

[Course pp. 3–4, Team §§10–11] Use the [Springer LNCS template](https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj). Write the abstract last with measured values only.

- [ ] Abstract, Introduction and contributions, Related Work, Proposed Method, Experimental Setup, Results and Analysis, Limitations, Conclusion and References. Include appropriate AI assistance disclosure and attribution.
- [ ] Figure 1 compares three inference paths. Figure 2 shows quality vs measured latency. Tables cover related work, dataset attrition/splits/types, experiment matrix, E1–E6 quality/time/memory, ablations and hard cases with failures.
- [ ] A supplies reproducible data figures and audit evidence. B supplies model equations, training settings, timing, uncertainty, results and errors. Generate tables from logs under reports/tables and figures under reports/figures. Keep LaTeX and final PDF under reports/lncs.
- [ ] Every quantitative claim points to a source or a run ID, denominator, split, seed policy and measurement unit. Compare with both E1 and E2. Do not paste published results into the same leaderboard when splits differ.
- [ ] Explain small gold support, potential silver noise, language/domain limits, routing misses, threshold dependence, preprocessing loss and unavailable experiments. State exactly which hypotheses survived.
- [ ] Verify clean setup, dependency versions, original code, licensed reuse, data access, checksums, training/evaluation/prediction commands, checkpoints or retrieval paths and clean replay. Remove private credentials and restricted files from the package.
- [ ] Deliver both required items. A web demo is optional and cannot replace evidence.

**Final claim template** — “On [release and held-out recipe count], E5 changed median batch-1 latency by [measured change] relative to E2 and exact entity micro-F1 by [signed points]. Relative to E1, [measured comparison]. Rare-type recall was [value and support]. The result is limited to [hardware, data and protocol].” Replace every placeholder with verified evidence or state that the corresponding claim remains untested.
