# Evaluating Adaptive Routing for Recipe Entity Extraction

## Original objectives and decisions

Use ReciFineGold only. Preserve the release, recipe partition, prompt text, tokenizer, BIO projection and train-derived groups supplied by Member A. See [metric specification](metric_spec.md) and [historical plan](../../PLANNING.md). The title change leaves H1–H3 and the validation gates unchanged.

| Question | Evidence | Hypothesis |
| --- | --- | --- |
| RQ1. How accurately are typed spans recovered? | Joint E1 and full KA E2, exact counts, per-type and difficult subsets | H1 also asks about E2 overhead relative to E1 |
| RQ2. How much can routing skip while preserving quality? | Train-frequency E3, unweighted E4 and weighted cost-sensitive E5 | H2 |
| RQ3. How do weighting and cost affect the trade-off? | E5 vs E6a, E6b vs E4, E5 vs E6b and E6a vs E4 | H3 |
| RQ4. Do fewer queries reduce batched runtime? | Synchronized end-to-end comparisons on the same inputs | H1 and H2 |
| RQ5. Where does the pipeline fail? | Original spans, skipped mentions, structural constraints and rare categories | Limits of H2 and H3 |

For seed 42, validation requires type-presence recall at least 98%, at most 1 percentage point loss in entity micro-F1 against E2 and at most 3 points loss of pooled rare recall for support at least 30. The efficiency target is at least 10% lower median batch-1 latency against E2. Search the recorded global threshold and frequency grids. Screen quality with cached E2 outputs, then run actual selective inference. Select the fastest feasible point meeting the speed goal, breaking ties by F1 and query count. Otherwise use highest feasible F1 then latency. Screening and independent repeated timing are separate. No target was changed when E5 fell back to all types. See [original record](../../outputs/experiments/validation_seed42.md).

## Supplementary validation investigations

These analyses were designed after the initial validation findings. They cannot replace the primary result.

- Use E3 k=9 and 0.10 for each learned router. The latter was the highest original grid point passing the quality guards for E5 and E6b. Include failed quality guards for the other routers. Run seed 43 with the same settings and unchanged partition to measure descriptive variability. Report sample SD across two seeds separately from paired 1,000-draw recipe bootstrap intervals conditional on fitted models.
- Rank each sentence's types by router probability, breaking ties by label index. For E3, use the verified train ranking. Retain exactly 4, 5, 6 or 7 per sentence. This controls query count, not padding, router time or calibration. In a separate diagnostic keep argmax and take the highest global cutoff reaching 95%, 98% or 99% type recall, including all ties. Report actual recall. For E3 use the smallest k meeting the floor. These exploratory controls filter the cached all-type E2 stream. They do not estimate latency or constitute deployment thresholds.
- Time E1, E2, E5 and E6b at 1, 8, 16, 32 and 64 sentences with the same BF16 BERT pass, FP32 selector, fixed input order and cap of 640 pairs. Each size has two blocks of 20 warmups and 50 timed batches per method, reversing order. Model transfer, loading and file I/O are outside each timed region. Each method is resident alone with its own selector. Report peak allocated bytes and any OOM. E1 has zero type queries and one joint input per window. Timed counts include repeated sentences. Earlier timing results retain their original 80-pair cap.
- Profile E2 and E5 separately with CUDA synchronization at stage boundaries. Use five warmups and 20 measurements per combination of method, size and packing path. The router stage includes the model's internal tensor transfers and packed GRU. Selection includes sigmoid, fallback, copying choices to CPU and list building. Tensor preparation includes router input assembly, extractor collation, transfer, finite checks, argmax and returning tags. Decoding includes span stitching and result assembly. Median stages are descriptive and need not sum to the median total. Compare shared array packing against original collation and require identical predictions before using the new path. Instrumented measurements never enter the end-to-end table.
- Use the first qualifying validation row for each correct type and each E2-correct mention suppressed by E5 per type, plus first exact multi-type, overlap, wrong-type and spurious examples. Cases can overlap. An overlapping boundary is a disagreement with the reference, not proof that the annotation is wrong. Local row-level files retain the evidence. Published tables omit source passages. The demo passage is author-written and unlabeled.

## Scope and integrity

No test access is required for any of these analyses. [Final campaign](test_lock.md) documents review and failure handling. English-only extraction, single-device latency, two training seeds and validation selection restrict inference. AI assistance was used for implementation, orchestration, documentation, analysis and drafting. No closed model produced recipe labels or model predictions. Both authors must verify the final submission and attribution.
