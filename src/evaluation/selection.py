"""Validation search using E2 predictions for quality and live execution for time."""
from src.data.io import TYPE_NAMES
from src.evaluation.exact_span import score
from src.evaluation.routing import routing_metrics
from src.models.router import choose


def quality(gold, predictions, bins, lengths):
    metrics = score(gold, predictions, bins=bins, lengths=lengths)
    if all("selected_type_ids" in p for p in predictions):
        metrics["routing"] = routing_metrics(gold, predictions)
    return metrics


def feasible(metrics, reference, plan):
    rare = reference["rare_entities"]
    return (metrics["routing"]["micro_recall"] >= plan["min_presence_recall"]
            and metrics["micro"]["f1"] >= reference["micro"]["f1"] - plan["max_f1_drop"]
            and (rare["support"] < plan["min_rare_support"]
                 or metrics["rare_entities"]["recall"] >= rare["recall"] - plan["max_rare_drop"]))


def filter_ka(all_types, selection):
    predictions = []
    for row, keep in zip(all_types, selection, strict=True):
        entities = [e for e in row["entities"] if TYPE_NAMES.index(e["type"]) in keep]
        predictions.append(dict(row, entities=entities, selected_type_ids=sorted(keep)))
    return predictions


def sweep(all_types, gold, bins, lengths, plan, rank, probabilities):
    reference = quality(gold, all_types, bins, lengths)
    results = []
    for name in ["E3", *plan["variants"]]:
        for value in plan["k" if name == "E3" else "thresholds"]:
            if name == "E3":
                selected = [rank[:value]] * len(all_types)
            else:
                mask = choose(probabilities[name], value).tolist()
                selected = [[j for j, flag in enumerate(row) if flag] for row in mask]
            predictions = filter_ka(all_types, selected)
            m = quality(gold, predictions, bins, lengths)
            if (name == "E3" and value == len(TYPE_NAMES)) or value == 0:
                if predictions != all_types:
                    raise ValueError("All-types selection changed E2 predictions")
            results.append({"experiment": name, "value": value, "f1": m["micro"]["f1"],
                            "macro_f1": m["macro_f1"], "presence_recall": m["routing"]["micro_recall"],
                            "rare_recall": m["rare_entities"]["recall"],
                            "queries": m["routing"]["selected_per_sentence"],
                            "skipped_entities": m["routing"]["skipped_entities"],
                            "quality_pass": feasible(m, reference, plan)})
    return results
