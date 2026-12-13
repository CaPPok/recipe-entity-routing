"""Return passage-level spans and per-sentence type selections for the demos."""
from src.data.io import TYPE_NAMES
from src.data.parse import sentence_ranges
from src.inference.selective import extract


def demonstrate(model, encoder, cfg, text, **options):
    sentences = [("demo", str(a), text[a:b]) for a, b in sentence_ranges(text)]
    rows, counters = extract(model, encoder, cfg, sentences, **options)
    output = []
    for row in rows:
        start = int(row["sentence_id"])
        selections = row.get("selected_type_ids")
        spans = []
        for entity in row["entities"]:
            a, b = entity["segments"][0]
            spans.append({"type": entity["type"], "start": start+a, "end": start+b,
                          "text": text[start+a:start+b]})
        output.append({"start": start, "selected": None if selections is None else
                       [TYPE_NAMES[i] for i in selections], "entities": spans})
    return {"text": text, "sentences": output, "work": counters}
