"""Parse the pinned gold JSONL schema and derive lossless sentence coordinates."""
import re

from .io import LABEL_MAP
from .schema import presence, validate_segments

# Split after terminal punctuation. Source newlines without terminal punctuation
# can wrap a single entity or sentence and are retained as ordinary whitespace.
BOUNDARY = re.compile(r"(?<!\b[A-Za-z])[.!?]+(?=[ \t\r\n]+)(?:[ \t]*(?:\r\n|[\r\n]))?")

def sentence_ranges(text):
    cuts = [0]
    segment_start = 0
    for boundary in BOUNDARY.finditer(text):
        end = boundary.end()
        if text[segment_start:end].strip():
            cuts.append(end)
            segment_start = end
    if text[cuts[-1]:].strip():
        cuts.append(len(text))
    elif len(cuts) > 1:
        cuts[-1] = len(text)
    return list(zip(cuts, cuts[1:]))


def parse_gold(raw, revision, line):
    if not isinstance(raw, dict):
        raise ValueError("invalid_record")
    source_id = raw.get("id")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("missing_recipe_id")
    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing_recipe_text")
    labels = raw.get("label")
    if not isinstance(labels, list):
        raise ValueError("missing_or_partial_labels")
    entities = []
    seen = set()
    for index, label in enumerate(labels):
        if not isinstance(label, dict):
            raise ValueError("invalid_label")
        start, end, original = label.get("start"), label.get("end"), label.get("tag")
        if not isinstance(original, str) or original not in LABEL_MAP:
            raise ValueError("unknown_label")
        validate_segments(text, [[start, end]])
        key = start, end, original
        if key in seen:
            raise ValueError("repeated_annotation")
        seen.add(key)
        entities.append({"id": f"e{index}", "type": LABEL_MAP[original], "source_label": original,
                         "segments": [[start, end]], "surfaces": [text[start:end]]})
    return {"source": "recifinegold", "revision": revision, "source_id": source_id,
            "recipe_id": f"recifinegold:{source_id}", "source_line": line,
            "text": text, "entities": entities, "annotation_status": "complete"}


def sentences(recipe):
    rows = []
    parent_entities = recipe["entities"]
    ranges = sentence_ranges(recipe["text"])
    for i, (start, end) in enumerate(ranges):
        entities = []
        for entity in parent_entities:
            segments = entity["segments"]
            left, right = segments[0][0], segments[-1][1]
            if left >= end or right <= start:
                continue
            if not start <= left < right <= end:
                raise ValueError("cross_sentence_annotation")
            entities.append({**entity, "segments": [[a - start, b - start] for a, b in segments]})
        targets, known = presence(entities, recipe["annotation_status"])
        rows.append({
            "schema_version": "1.0", "source": recipe["source"], "revision": recipe["revision"],
            "recipe_id": recipe["recipe_id"], "sentence_id": f"{recipe['recipe_id']}:s{i}",
            "text": recipe["text"][start:end], "sentence_start": start, "sentence_end": end,
            "entities": entities, "annotation_status": recipe["annotation_status"],
            "presence": targets, "presence_mask": known,
        })
    return rows
