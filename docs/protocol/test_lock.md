# Evaluating Adaptive Routing for Recipe Entity Extraction

## Single-use campaign on 13 December 2026

The [original lock](../../configs/test_lock.json) was verified against the working tree, checkpoint hashes and environment before test exposure. Member B confirmed review in chat and explicitly instructed that the campaign proceed without the two local sign-offs. The [review file](../../configs/test_reviews.json) remains pending for both roles. Independent sign-off by Member A is unverified. This is a deviation from the original review procedure.

The [dated amendment](../../configs/test_authorization.json) records this one-run decision. The [source diff](authorization.diff) changes authorization, status text and the start receipt. It preserves the original lock, data access checks, models, scorer, operating points and benchmark code. The execution digest pins these two revised source files along with the other 42 unchanged files and the remainder of the frozen state. The original digest remains the directory key to prevent a second run in the same checkout. Both checks precede data access. Preserve the recorded review file and the private output directory. Test is now exposed. Do not run this campaign again, even in a new checkout.

The registered seed is 42. The additional seed is a validation replication. The primary list contains E1, E2, E3 with k=10 and E4, E5, E6a, E6b with threshold 0.0. This reproduces the all-type fallback including selector overhead. A separate supplementary list includes E3 with k=9 and the four learned routers at 0.10. Never use test to choose between lists. Evaluate all 12 points, with independent exact quality and the original 80-pair cap, 20 warmups, 100 timed batches and three alternating rounds at batch 1 and 8. Input order, architecture, train priors, original packing, scoring, groups and thresholds are frozen. No tuning or extended profiling is scheduled on test.

## Original review procedure for the record

The procedure below documents the original design. The amendment above superseded the two local signatures for this single digest only. These commands are historical.

1. From the repository root inspect the candidate, current HEAD and working tree. The comparison was developed on an uncommitted tree. Match the recorded file digests, manifest, split, prompts, initialization, tokenizer, checkpoint hashes, environment, CUDA device, decoding policy, both lists and timing/quality budgets. Compare the recorded primary selection with the original selection artifact. Confirm prior test exposure has not influenced development.
2. Each member independently records their own full name or institutional identifier in their A or B entry, sets decision to `approved` only after review, retains the exact digest and supplies the actual ISO 8601 review time with zone in `reviewed_at`. Leave either entry pending if unresolved. Store the reviewed file privately. Do not substitute a chat acknowledgement or a request to implement experiments for consent.
3. In the same checkout and environment run the following commands. The first command checks both approvals and the frozen state without reading test shards. The second repeats all checks before allocating an exclusive campaign directory and reading test. Pending or stale review, hash mismatch and an existing campaign directory block execution.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.test_campaign check
if ($LASTEXITCODE -eq 0) { & $py -u -m scripts.test_campaign run }
```

The single-use output directory is `outputs/heldout/<digest>/`. Preserve started and completed metadata, predictions, diagnostics, metrics, quality, efficiency and raw timings. Keep them separate from validation. After any crash, preserve partial records and record the cause and affected points. Do not remove the marker or rerun automatically. Any recovery requires a documented joint decision and a new immutable campaign record. Never retune on exposed outcomes.

To reproduce preparation on a **fresh candidate** without a prior lock or review file, run `python -m scripts.test_campaign freeze`. This computes hashes and writes pending reviews. Existing records cannot be overwritten. The one-time `python -m scripts.test_campaign rehearse` exercises both lists on 16 validation sentences only, without timing or approving anything. Its directory is keyed by lock digest. A changed commit, evaluation code, dependency, config, device or checkpoint requires a separate reviewed freeze. Retain prior candidates and their review history.

## Reporting after completion

Use `python -m scripts.heldout_tables` after the campaign writes its matching test completion receipt. Rebuilding tables never reruns inference. The exporter reads aggregate outputs and records their hashes in `reports/tables/heldout/sources.json`. It excludes private reviewer identities, raw recipe text and predictions. The validation tables remain separate.

| File under `reports/tables/heldout/` | Interpretation |
| --- | --- |
| `extraction.csv` | Exact metrics, rare support, selection and mutually exclusive false negative counts per operating point. |
| `by_type.csv`, `difficult.csv` | Label support and quality on overlapping subsets. |
| `bootstrap.csv` | Paired 95% recipe bootstrap intervals for micro-F1 differences in percentage points. Supplementary comparisons reuse primary E1 and E2. |
| `efficiency.csv` | Timed batches only. Queries, pairs, forward calls and token counts are totals over three rounds. Median and p95 are milliseconds per batch. Peak allocation is in bytes. |
| `vs_full_ka.csv` | Differences against the primary E2 reference. Positive latency reduction denotes faster inference. Query savings are undefined for joint tagging. |

The two generated LaTeX tabular fragments are `reports/lncs/generated/heldout_primary.tex` and `heldout_supplementary.tex`. Include them in a separate held-out subsection only after review. F1, macro-F1, rare recall and type recall are percentages. Types is the mean number of selected labels per sentence on the full split. B1 and B8 report median batch latency in milliseconds. Keep all prespecified points and preserve the original validation decision.
