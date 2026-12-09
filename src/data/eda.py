"""Train-only descriptive evidence, thresholds, and plot generation."""
from collections import Counter, defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .encode import Encoder
from .dedup import TOKEN, normalized
from .io import ROOT, TYPES_FILE, TYPE_NAMES, file_hash, atomic_write, read_jsonl, value_hash, write_csv, write_json
from .pipeline import INTERIM, verified_split
from .silver import diagnostics, sample

OUT = ROOT / "outputs/eda"


def routing(counts):
    n = len(counts)
    k = len(TYPE_NAMES)
    if not n:
        raise ValueError("Routing EDA requires at least one fully labeled sentence")
    possible = n * k
    positive = sum(counts)
    with_fallback = sum(max(1, count) for count in counts)
    return {"sentences": n, "all_type_queries": possible, "gold_type_queries": positive,
            "gold_queries_top1_fallback": with_fallback,
            "avoidable_fraction": (possible - positive) / possible,
            "avoidable_fraction_top1_fallback": (possible - with_fallback) / possible,
            "mean_types": mean(counts), "median_types": float(np.median(counts)),
            "p95_types": float(np.percentile(counts, 95)), "zero_type_sentences": counts.count(0),
            "fraction_below_all_types": sum(count < k for count in counts) / n,
            "definition": "Perfect-information query counts; no learned recall or wall-clock timing."}


def distribution(values):
    return {**{f"p{p}": float(np.percentile(values, p)) for p in (50, 90, 95, 99)},
            "max": max(values), "mean": mean(values)}


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_eda(cfg, split_name="train", download_silver=False):
    if split_name not in ("train", "val"):
        raise PermissionError("EDA permits train and separate validation diagnostics")
    if download_silver and split_name != "train":
        raise ValueError("Run Silver diagnostics alongside train EDA")
    split = verified_split(cfg)
    rows = list(read_jsonl(INTERIM / f"{split_name}.jsonl"))
    encoder = Encoder(cfg)
    out = OUT / split_name
    labels = [row["presence"] for row in rows if row["annotation_status"] == "complete"]
    y = np.array(labels, dtype=np.int64)
    pair_counts = y.T @ y
    positive = y.sum(axis=0).tolist()
    entities = Counter(entity["type"] for row in rows for entity in row["entities"])
    by_recipe = defaultdict(list)
    for row in rows:
        by_recipe[row["recipe_id"]].append(row)
    recipe_texts = ["".join(row["text"] for row in group) for group in by_recipe.values()]
    recipe_types = [{entity["type"] for row in group for entity in row["entities"]} for group in by_recipe.values()]
    size_counts = y.sum(axis=1).tolist()
    opportunity = routing(size_counts)
    lengths = {}
    for unit, texts in (("recipe", recipe_texts), ("sentence", [row["text"] for row in rows])):
        lengths[unit] = {key: distribution(values) for key, values in {
            "characters": [len(text) for text in texts],
            "words": [len(text.split()) for text in texts],
            "subwords": [len(encoder.tokens(text).ids) for text in texts],
        }.items()}
    sentence_offsets = [encoder.tokens(row["text"]).offsets for row in rows]
    truncation = []
    views = [("joint", 2), *((name, len(encoder.prompts[i]) + 3) for i, name in enumerate(TYPE_NAMES))]
    for name, overhead in views:
        for limit in (128, 256):
            capacity = limit - overhead
            affected = [i for i, offsets in enumerate(sentence_offsets) if len(offsets) > capacity]
            clipped = 0
            for index in affected:
                offsets = sentence_offsets[index]
                end = offsets[capacity - 1][1]
                clipped += sum(any(b > end for _, b in entity["segments"]) for entity in rows[index]["entities"]
                               if name == "joint" or entity["type"] == name)
            truncation.append({"view": name, "limit": limit, "special_prompt_tokens": overhead,
                               "sentences": len(rows), "affected_sentences": len(affected),
                               "affected_fraction": len(affected) / len(rows), "affected_gold_spans": clipped})
    offsets_by_row = [len(offsets) for offsets in sentence_offsets]
    hist = Counter(size_counts)
    rows_by_type = [{"type_id": i, "type": name, "spans": entities[name],
                     "positive_sentences": positive[i], "negative_sentences": len(y) - positive[i],
                     "positive_recipes": sum(name in present for present in recipe_types),
                     "sentence_prevalence": positive[i] / len(y)}
                    for i, name in enumerate(TYPE_NAMES)]
    write_csv(out / "entity_type_counts.csv", tuple(rows_by_type[0]), rows_by_type)
    write_csv(out / "type_presence.csv", ("type_count","sentences","fraction"), [
        {"type_count": i, "sentences": hist[i], "fraction": hist[i] / len(y)} for i in range(len(TYPE_NAMES) + 1)])
    write_csv(out / "type_cooccurrence.csv", ("row_type","column_type","count","conditional_fraction"), [
        {"row_type": a, "column_type": b, "count": int(pair_counts[i,j]),
         "conditional_fraction": float(pair_counts[i,j] / positive[i]) if positive[i] else None}
        for i, a in enumerate(TYPE_NAMES) for j, b in enumerate(TYPE_NAMES)])
    write_csv(out / "truncation.csv", tuple(truncation[0]), truncation)
    write_json(out / "routing_opportunity.json", opportunity)
    write_json(out / "lengths.json", lengths)
    rare = sorted(range(len(TYPE_NAMES)), key=lambda i: (positive[i], i))[:3]
    rare_names = [TYPE_NAMES[i] for i in rare]
    p90 = lengths["sentence"]["subwords"]["p90"]
    if split_name == "train":
        hard_cases = {"basis": "train only", "split_sha256": split["manifest_sha256"],
                      "rare_types": rare_names, "long_sentence_subwords_gt": p90,
                      "multi_type_min": 4, "mixed_action_state": "Any ACTION_BY_* plus FOOD_STATE or TOOL_STATE",
                      "include_empty": True, "include_multi_segment_or_overlapping": True}
        write_json(out / "hard_case_definitions.json", hard_cases)
        atomic_write(out / "hard_case_definitions.md", lambda fp: fp.write(
            f"# Difficult-case definitions\n\nTrain split SHA-256 `{split['manifest_sha256']}`.\n\n"
            f"- Rare type present: {', '.join(rare_names)}.\n"
            f"- Long: more than {p90:g} text subwords.\n- Many types: at least four.\n"
            "- Mixed: an action plus a food or tool state.\n"
            "- Empty: complete annotation with no labels.\n- Structural: overlapping or multi-segment gold.\n"))
        write_json(out / "train_priors.json", {"frequency_rank_type_ids": sorted(range(len(positive)), key=lambda i: (-positive[i], i)),
                   "positive_sentence_counts": positive, "total_known_sentences": len(y),
                   "positive_weight_clipped_1_20": [max(1, min(20, (len(y) - p) / p)) if p else None for p in positive]})
    short_names = [name.replace("ACTION_BY_", "BY_").replace("DISCONTINUOUS", "CONT.") for name in TYPE_NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, values, name, color in ((axes[0], offsets_by_row, "Sentence", "#226b80"),
                                     (axes[1], [len(encoder.tokens(text).ids) for text in recipe_texts], "Recipe", "#537b52")):
        ax.hist(values, bins=24, color=color)
        if name == "Sentence":
            ax.axvline(encoder.capacity, color="#a84d39", linestyle="--", label="Shared text capacity")
            ax.legend(frameon=False)
        ax.set(xlabel=f"{name} length (BERT subwords)", ylabel=f"{name}s")
    save_figure(fig, out, "length_distribution.png")
    fig, ax = plt.subplots(figsize=(7,4))
    ax.barh(short_names, [entities[name] for name in TYPE_NAMES], color="#226b80")
    ax.invert_yaxis()
    ax.set_xlabel("Gold entity annotations")
    save_figure(fig, out, "entity_frequency.png")
    fig, ax = plt.subplots(figsize=(6.5,3.8))
    ax.bar(range(len(TYPE_NAMES)+1), [hist[i] for i in range(len(TYPE_NAMES)+1)], color="#226b80")
    ax.set(xlabel="Distinct gold types per sentence", ylabel="Sentences", xticks=range(len(TYPE_NAMES)+1))
    save_figure(fig, out, "types_per_sentence.png")
    if split_name == "train":
        from shutil import copyfile
        figures = ROOT / "reports/figures"
        figures.mkdir(parents=True, exist_ok=True)
        copyfile(out / "types_per_sentence.png", figures / "types_per_sentence.png")
    fig, ax = plt.subplots(figsize=(8,6.5))
    image = ax.imshow(pair_counts, cmap="Blues")
    ax.set_xticks(range(len(TYPE_NAMES)), short_names, rotation=48, ha="right")
    ax.set_yticks(range(len(TYPE_NAMES)), short_names)
    for i, j in np.ndindex(pair_counts.shape):
        color = "white" if pair_counts[i,j] > pair_counts.max() * .58 else "#132b35"
        ax.text(j, i, str(pair_counts[i,j]), ha="center", va="center", color=color, fontsize=7)
    fig.colorbar(image, ax=ax, label="Sentences")
    save_figure(fig, out, "type_cooccurrence.png")
    if split_name == "train":
        silver_rows, silver_meta = sample(download_silver)
        diagnostics(silver_rows, silver_meta, out, cfg["near_review"])
        if silver_rows:
            comparison = []
            for i, name in enumerate(TYPE_NAMES):
                npos = sum(bool(row["labels"][name]) for row in silver_rows)
                comparison.append({"type": name, "gold_train_recipes": len(recipe_texts),
                                   "gold_train_positive_recipes": rows_by_type[i]["positive_recipes"],
                                   "silver_sample_rows": len(silver_rows), "silver_positive_rows": npos,
                                   "silver_items": sum(len(row["labels"][name]) for row in silver_rows)})
            write_csv(out / "gold_silver_comparison.csv", tuple(comparison[0]), comparison)
            fig, ax = plt.subplots(figsize=(8,4.4))
            positions = np.arange(len(TYPE_NAMES))
            ax.barh(positions-.18, [row["gold_train_positive_recipes"]/len(recipe_texts) for row in comparison],
                    height=.35, label="Gold train", color="#226b80")
            ax.barh(positions+.18, [row["silver_positive_rows"]/len(silver_rows) for row in comparison],
                    height=.35, label="Silver prefix sample", color="#ba6945")
            ax.set(yticks=positions, yticklabels=short_names, xlabel="Fraction of recipes with a type")
            ax.invert_yaxis()
            ax.legend(frameon=False)
            save_figure(fig, out, "gold_silver_comparison.png")
            unmatched = 0
            for row in silver_rows:
                # A surface-list entry may be normalized or ambiguous across repeated occurrences.
                text = " ".join(TOKEN.findall(normalized(row["text"])))
                unmatched += sum(" ".join(TOKEN.findall(normalized(item))) not in text
                                 for items in row["labels"].values() for item in items)
            silver_meta["items_not_found_by_normalized_substring"] = unmatched
            silver_meta["gold_train_recipe_words"] = distribution([len(text.split()) for text in recipe_texts])
            silver_meta["silver_recipe_words"] = distribution([len(row["text"].split()) for row in silver_rows])
            silver_meta["gold_train_annotations_per_recipe"] = distribution(
                [sum(len(row["entities"]) for row in group) for group in by_recipe.values()])
            silver_meta["silver_items_per_row"] = distribution(
                [sum(len(items) for items in row["labels"].values()) for row in silver_rows])
            write_json(out / "silver_sample.json", silver_meta)
        else:
            for fname in ("gold_silver_comparison.csv", "gold_silver_comparison.png", "silver_gold_overlap.csv"):
                (out / fname).unlink(missing_ok=True)
    audit = split["audit"]["counts"]
    write_csv(out / "attrition.csv", ("measure","count"), [{"measure": key, "count": count} for key, count in audit.items()])
    summary = {"split": split_name, "type_sha256": file_hash(TYPES_FILE), "train_sha256": split["sentences_sha256"]["train"], "split_sha256": split["manifest_sha256"], "config_sha256": value_hash(cfg),
               "recipes": len(recipe_texts), "sentences": len(rows), "source_physical_lines": sum(
                   len(text.splitlines()) for text in recipe_texts), "spans": sum(entities.values()),
               "text_capacity": encoder.capacity, "routing": opportunity, "audit_corpus_counts": audit,
               "sentence_subwords": lengths["sentence"]["subwords"],
               "rare_types": rare_names if split_name == "train" else None}
    write_json(out / "summary.json", summary)
    return summary
