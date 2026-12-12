"""Decode owned text tokens after stitching. No label-dependent masks."""
from collections import defaultdict

from src.data.io import TYPE_NAMES


def decode_bio(tokens, ka_type=None):
    """Tokens are (tag, start, end) triples in sentence order."""
    entities = []
    active = None
    for tag, start, end in tokens:
        if not 0 <= tag <= (2 if ka_type is not None else 2 * len(TYPE_NAMES)):
            raise ValueError(f"Invalid prediction tag {tag}")
        if tag == 0:
            active = None
            continue
        name = TYPE_NAMES[ka_type if ka_type is not None else (tag - 1) // 2]
        if tag % 2 or active != name:  # orphan or type-changing I becomes B
            entities.append({"type": name, "segments": [[start, end]]})
        else:
            entities[-1]["segments"][0][1] = end
        active = name
    return entities


class SpanCollector:
    def __init__(self):
        self.windows = defaultdict(dict)

    def add(self, batch, tags):
        keep = batch["text_mask"] & batch["ownership_mask"]
        if tags.shape != keep.shape:
            raise ValueError("Prediction and input shapes differ")
        for i, row in enumerate(tags.tolist()):
            key = (batch["recipe_id"][i], batch["sentence_id"][i],
                   int(batch["type_id"][i]) if "type_id" in batch else None)
            index = int(batch["window_id"][i])
            if index in self.windows[key]:
                raise ValueError("Duplicate prediction window")
            self.windows[key][index] = [
                (tag, a, b) for tag, (a, b), ok in
                zip(row, batch["offsets"][i].tolist(), keep[i].tolist(), strict=True) if ok
            ]

    def finish(self):
        merged = defaultdict(dict)
        for (recipe, sentence, type_id), parts in self.windows.items():
            tokens = (token for i in range(len(parts)) for token in parts[i])
            unique = merged[recipe, sentence]
            for entity in decode_bio(tokens, type_id):
                unique[(*entity["segments"][0], entity["type"])] = entity
        return [{"recipe_id": r, "sentence_id": s, "entities": [es[k] for k in sorted(es)]}
                for (r, s), es in merged.items()]
