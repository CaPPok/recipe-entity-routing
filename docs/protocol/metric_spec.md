# Entity scoring and validation selection

**Evaluating Adaptive Routing for Recipe Entity Extraction** · See [study design](study.md) and [held-out review](test_lock.md).

## Coordinates and matching

Use the canonical release gold sidecar for validation, with all original annotations, including projection exceptions. Each expected (recipe_id, sentence_id) must occur exactly once, including sentences without predictions. A match requires the same IDs, the same type and the same ordered list of half-open Unicode intervals in the sentence. Verify offsets against the original text. Deduplicate identical predictions. Different offsets for repeated mentions remain distinct. Overlap across types is allowed. ACTION_BY_CHEF_DISCONTINUOUS is a separate annotation.

Stitch owned text tokens in window order within each sentence and, for KA, each type. Ignore prompts, padding, nontext and nonowner tokens. Never use the gold loss mask to filter predictions. O ends a span. B always opens a new span. An I without an open span of the same type starts a new span. Use the first and last subtoken boundaries, leaving internal whitespace intact. Add sentence_start only for passage output.

## Reported metrics

Pool TP, FP and FN before computing micro precision, recall and F1. A wrong type or boundary produces one FP and one FN. Per-type precision is undefined when there are no predictions. Recall and F1 are undefined for zero gold support. Supported types with no predictions have F1 zero. Macro-F1 averages supported types. False positives on unsupported types still contribute to micro counts. Undefined values use JSON null.

The train-derived subsets in `outputs/eda/train/hard_case_definitions.json` may overlap. Each subset scores every entity in qualifying sentences. The separate rare_entities measure pools only the three rare types. Sentence length counts owned text subtokens before prompts and specials. For empty sentences report FP counts. The separate routing metric counts a type once per sentence and counts all skipped mentions. E1 has no selector.

## E1 protocol

- Use the reviewed B0 release, 300 training recipes and 100 validation recipes. Leave test locked. The training CLI uses train and validation only. Evaluation accepts only validation.
- Start E1 from the pinned general BERT-base uncased weights with a new 21-class head. Optimize token cross-entropy summed over known tokens and divided by the total supervised count in each accumulation group. Skip groups with no labels. AdamW excludes biases and layer normalization parameters from decay. Clip the global gradient norm before stepping. Apply linear warmup and decay.
- Select the highest validation entity micro-F1. On ties keep the earlier epoch. Stop after two consecutive non-improving epochs or five epochs. The primary seed is 42. Smoke runs initialize random weights and use 128 training windows for one epoch. Exclude them from research comparisons.
- For each run, reload the best checkpoint and require identical validation metrics and SHA-256 of the full ordered prediction records before marking it complete. Training and validation wall times exclude checkpoint writes. Peak memory is the PyTorch allocated peak across training and validation for that epoch. This timing does not measure end-to-end inference latency.

The two focused scorer checks cover hand-computed matches and full validation BIO reconstruction for both joint and KA. The latter passes projected labels through the decoder to check coordinates. It must retain 2,182 gold spans, including eight exceptions, and is never reported as model performance.
