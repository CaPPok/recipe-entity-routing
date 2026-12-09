"""Synthetic fixtures for the data and scorer handoff."""
from src.data.parse import parse_gold, sentences


def sentence(text="Add salt.", spans=((0, 3, "Action by chef"), (4, 8, "Food"))):
    recipe = parse_gold({"id": "r1", "text": text,
                         "label": [{"start": start, "end": end, "tag": label} for start, end, label in spans]},
                        "synthetic-v1", 1)
    return {**sentences(recipe)[0], "group_id": "r1", "split": "train"}
