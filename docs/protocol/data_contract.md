# Member A → B data contract

**Evaluating Adaptive Routing for Recipe Entity Extraction**

Data schema version 1.0. Read the release and split digests from `data/processed/latest.json` and the selected manifest. Configuration and tokenizer versions are recorded in the manifest. `configs/types.json` fixes class order and the project-authored KA definitions. The KA baseline is a type-specific reimplementation of Ibrahim et al. Frame any architecture, data, context-format or protocol deviations explicitly.

The Python 3.14 environment uses release `0c1f18acee6a7e6b43e8`. Its six shard hashes match reference `65b0423badca8d5162a2`. A change in the runtime library `tokenizers` requires a separate encode and verification, even if the pinned vocabulary and prompts stay identical. See [B0 acceptance](b0_acceptance.md).

## Coordinates and supervision

- Each source row is one recipe from the pinned ReciFineGold JSONL. Each derived sentence has a stable `recipe_id`, `sentence_id`, `group_id` and the parent interval `[sentence_start, sentence_end)`. The segmentation rule uses sentence-final punctuation with following whitespace. It retains raw characters, including source line wraps without sentence-final punctuation. Source line counts are physical line counts.
- All coordinates are zero-based, half-open Python Unicode code-point offsets. Entity segments and token offsets are relative to the sentence. Add `sentence_start` to get recipe coordinates. Each retained source annotation has one `[start,end)` segment. `Discontinuous Action by Chef` is the label of a separate continuation span in the release. The source has no linkage field.
- Gold gaps, leading/trailing whitespace around an annotation and overlapping labels are preserved. BIO masks token positions when the exact span cannot be recovered. Joint additionally masks cross-type token collisions. KA only has collisions within the queried type. Keep all original gold in the exact-span scoring denominator.
- The established output order is FOOD, TOOL, DURATION, QUANTITY, ACTION_BY_CHEF, ACTION_BY_CHEF_DISCONTINUOUS, ACTION_BY_FOOD, ACTION_BY_TOOL, FOOD_STATE, TOOL_STATE. Joint IDs are O=0 and B/I=2j+1/2j+2. KA uses O/B/I=0/1/2. All covered subtokens are tagged. BERT special tokens, context prompt, duplicate overlap tokens, padding and unsupervised positions have label -100. Empty complete sentences have all ten negative presence targets. Partial or unknown rows cannot become known negatives.
- Vocabulary comes from the byte-pinned BERT tokenizer. Pair layout matches BERT's `[CLS] sentence [SEP] definition [SEP]` token and segment rules. Prompts are versioned. Context positions have offset (-1,-1). Every view shares the maximum-prompt text budget to preserve comparisons.
- Window placement depends on the raw sentence and tokenizer only. The midpoint of each overlap gives every text token a single supervision owner. If an exact gold entity would span owners, mask its tokens and log an exception. For E1/E2 inference, stitch tokens by `ownership_mask` in order, then decode the resulting tag sequence with B's documented illegal-I rule. Merge KA predictions by original span and type. A windows API is provided as `Encoder.inference_windows(text, type_id=None)`.
- Pool router window representations per sentence via `window_to_sentence` before producing the ten logits. A masked mean of per-window representations is one compatible pooling strategy. During prediction only input tensors and window metadata are needed.

## Loading

```python
from pathlib import Path

from src.data.io import config, file_hash, read_json
from src.data.release import DataRelease, make_loader

root = Path("data/processed")
latest = read_json(root / "latest.json")
manifest = root / latest["release_id"] / "manifest.json"
if file_hash(manifest) != latest["manifest_sha256"]:
    raise ValueError("Changed release manifest")
release = DataRelease(manifest, config("configs/data.yaml"))
for view in ("joint", "ka", "router"):
    batch = next(iter(make_loader(release, "train", view, batch_size=8)))
    print(view, batch["input_ids"].shape)
```

| View | Input and supervision |
| --- | --- |
| Joint | `input_ids`, `attention_mask`, `token_type_ids`, `labels` are int64 [B,L]. `offsets` is int64 [B,L,2]. `text_mask` and `ownership_mask` are bool [B,L]. IDs, window IDs and sentence starts are provided. |
| KA | Joint fields plus int64 `type_id` [B]. Every window exposes ten examples, including known negatives. Pair expansion is lazy. |
| Router | Input tensors are [W,L], with W windows for B sentences. `window_to_sentence` is int64 [W]. Targets are float32 [B,10] and `known_mask` is bool [B,10]. |
| Gold | `release.read("val", "gold")` gives canonical sentence spans. Test input shards carry only model inputs and offsets. Test gold is separate. Historical sidecars are tracked in Git, so the lock is a procedural control. |

This loader checks the release against live data config, implementation signatures and split artifacts. The test entry point requires a reviewed lock passed by B with `release_id`, `manifest_sha256`, `split_sha256` and `reviewed`. This check enforces the pipeline convention for held-out access. The dataloader returns targets as separate tensors. B's forward path should pass only model inputs.

The fixture `Add salt.` in `tests/data/fixtures.py` has FOOD [4,8) and ACTION_BY_CHEF [0,3), presence indices 0 and 4, and joint text labels [9,1,0]. `tests/data/test_pipeline.py` also exercises punctuation, Unicode, masks, overlap, repeated mentions and a long input.
