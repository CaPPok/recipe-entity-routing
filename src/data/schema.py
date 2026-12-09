"""Authoritative character coordinates and annotation status."""
from .io import TYPE_NAMES


def validate_segments(text, segments, surfaces=None):
    previous = 0
    if not segments:
        raise ValueError("empty_segments")
    if surfaces is not None and len(surfaces) != len(segments):
        raise ValueError("surface_count")
    for i, (start, end) in enumerate(segments):
        if type(start) is not int or type(end) is not int or not previous <= start < end <= len(text):
            raise ValueError("invalid_offset")
        if surfaces is not None and text[start:end] != surfaces[i]:
            raise ValueError("surface_mismatch")
        previous = end


def presence(entities, status):
    positive = {entity["type"] for entity in entities}
    return ([int(name in positive) for name in TYPE_NAMES],
            [int(status == "complete" or name in positive) for name in TYPE_NAMES])
