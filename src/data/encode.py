"""Shared BERT windows, text-only BIO projection and sentence presence."""
from tokenizers import Tokenizer

from .io import IGNORE, TYPES, TYPE_NAMES
from .sources import acquire


class Encoder:
    def __init__(self, cfg):
        self.tokenizer = Tokenizer.from_file(str(acquire("tokenizer", cfg["tokenizer"])))
        self.cls, self.sep, self.pad = (self.tokenizer.token_to_id(token) for token in ("[CLS]", "[SEP]", "[PAD]"))
        if None in (self.cls, self.sep, self.pad):
            raise ValueError("Expected the pinned BERT tokenizer and special IDs")
        self.prompts = [self.tokens(row[2]).ids for row in TYPES]
        self.max_length = cfg["max_length"]
        self.capacity = self.max_length - max(map(len, self.prompts)) - 3
        self.overlap = cfg["window_overlap"]
        if not 0 <= self.overlap < self.capacity:
            raise ValueError("Window overlap must be smaller than text capacity")

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def content(self, text):
        enc = self.tokens(text)
        count = len(enc.ids)
        slices = []
        start = 0
        while True:
            end = min(start + self.capacity, count)
            slices.append((start, end))
            if end == count:
                break
            start = end - self.overlap
        # Ownership changes at the midpoint of each overlap. Text determines all cuts.
        cuts = [0, *((a[1] + b[0]) // 2 for a, b in zip(slices, slices[1:])), count]
        pieces = [
            {"ids": enc.ids[start:end], "offsets": enc.offsets[start:end],
             "owned": [cuts[i] <= j < cuts[i + 1] for j in range(start, end)], "token_start": start}
            for i, (start, end) in enumerate(slices)]
        return enc.offsets, pieces

    def inference_windows(self, text, type_id=None):
        _, windows = self.content(text)
        return [pack_window(piece, self.cls, self.sep, self.prompts[type_id] if type_id is not None else None)
                for piece in windows]


def pack_window(piece, cls, sep, prompt=None, labels=None):
    ids = [cls, *piece["ids"], sep]
    offsets = [[-1, -1], *piece["offsets"], [-1, -1]]
    owned = [False, *piece["owned"], False]
    token_types = [0] * len(ids)
    if prompt is not None:
        extra = len(prompt) + 1
        ids.extend([*prompt, sep])
        offsets.extend([[-1, -1]] * extra)
        owned.extend([False] * extra)
        token_types.extend([1] * extra)
    row = {
        "input_ids": ids, "attention_mask": [1] * len(ids), "token_type_ids": token_types,
        "offsets": offsets, "text_mask": [a >= 0 and b > a for a, b in offsets], "ownership_mask": owned,
    }
    if labels is not None:
        row["labels"] = [IGNORE, *labels, *([IGNORE] * (len(ids) - len(labels) - 1))]
    return row


def token_indices(offsets, segments):
    return [i for i, (a, b) in enumerate(offsets) if a < b and any(a < end and start < b for start, end in segments)]


def project(sentence, offsets, pieces, type_id=None):
    n = len(offsets)
    owners = [-1] * n
    for j, piece in enumerate(pieces):
        for i, owned in enumerate(piece["owned"], piece["token_start"]):
            if owned:
                owners[i] = j
    if -1 in owners:
        raise ValueError("Missing token owner")
    known = all(sentence["presence_mask"]) if type_id is None else sentence["presence_mask"][type_id]
    labels = [0 if known and a < b else IGNORE for a, b in offsets]
    spans = []
    occupancy = {}
    for entity in sentence["entities"]:
        j = TYPE_NAMES.index(entity["type"])
        if type_id is not None and j != type_id:
            continue
        indices = token_indices(offsets, entity["segments"])
        reason = None
        if len(entity["segments"]) != 1:
            reason = "multi_segment"
        elif not indices:
            reason = "no_token"
        elif [offsets[indices[0]][0], offsets[indices[-1]][1]] != list(entity["segments"][0]):
            reason = "partial_token_or_whitespace_edge"
        elif indices != list(range(indices[0], indices[-1] + 1)):
            reason = "noncontiguous_tokens"
        elif owners[indices[0]] != owners[indices[-1]]:
            reason = "ownership_boundary"
        for index in indices:
            occupancy[index] = occupancy.get(index, 0) + 1
        spans.append((entity, j, indices, reason))
    exceptions = {}
    for entity, j, indices, reason in spans:
        if any(occupancy[index] > 1 for index in indices):
            reason = reason or "overlapping_tokens"
        if reason:
            exceptions[entity["id"]] = reason
            for index in indices:
                labels[index] = IGNORE
        else:
            begin = 1 if type_id is not None else 2 * j + 1
            for pos, index in enumerate(indices):
                labels[index] = begin if pos == 0 else begin + 1
    per_window = [
        [labels[piece["token_start"] + i] if owned else IGNORE for i, owned in enumerate(piece["owned"])]
        for piece in pieces]
    return per_window, exceptions


def encoded_sentence(sentence, encoder, supervise):
    offsets, windows = encoder.content(sentence["text"])
    row = {"recipe_id": sentence["recipe_id"], "sentence_id": sentence["sentence_id"],
           "group_id": sentence["group_id"], "sentence_start": sentence["sentence_start"],
           "sentence_end": sentence["sentence_end"], "windows": windows}
    if not supervise:
        return row, {}
    row.update({key: sentence[key] for key in ("presence", "presence_mask")})
    joint, joint_exceptions = project(sentence, offsets, windows)
    ka = [project(sentence, offsets, windows, i) for i in range(len(TYPES))]
    for j, piece in enumerate(windows):
        piece["joint_labels"] = joint[j]
        piece["ka_labels"] = [mapping[0][j] for mapping in ka]
    return row, {"joint": joint_exceptions, "ka": {key: reason for _, errors in ka for key, reason in errors.items()}}


def reconstruct(labels, offsets, ka_type=None):
    """Read gold BIO back in source offsets for the alignment check."""
    spans = []
    previous = None
    for value, (start, end) in zip(labels, offsets, strict=True):
        if value <= 0:
            previous = None
            continue
        type_id = ka_type if ka_type is not None else (value - 1) // 2
        if value % 2 == 1:
            spans.append([TYPE_NAMES[type_id], start, end])
            previous = type_id
        elif previous == type_id:
            spans[-1][2] = end
        else:
            raise ValueError("Invalid continuation in projected gold")
    return spans
