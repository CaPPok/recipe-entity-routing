"""Recipe-level normalization, candidate scoring and connected components."""
import itertools
import re
import unicodedata

from .io import digest

TOKEN = re.compile(r"\w+|[^\w\s]")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def text_hash(text):
    return digest(normalized(text).encode("utf-8"))


def signatures(text):
    tokens = TOKEN.findall(normalized(text))
    width = min(5, len(tokens))
    return {tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)} if width else set()


def jaccard(left, right):
    if not left or not right:
        return 0.0
    shared = len(left & right)
    return shared / (len(left) + len(right) - shared)


def title_key(recipe):
    title = re.sub(r"_\d+$", "", recipe["source_id"]).replace("_", " ")
    return normalized(title)


def group_recipes(recipes, cfg, reviews):
    by_id = {recipe["recipe_id"]: recipe for recipe in recipes}
    ids = sorted(by_id)
    parent = {key: key for key in ids}
    grams = {key: signatures(by_id[key]["text"]) for key in ids}
    titles = {key: title_key(by_id[key]) for key in ids}
    audit = []
    excluded = {}

    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key

    for left, right in itertools.combinations(ids, 2):
        a, b = by_id[left], by_id[right]
        exact = a["normalized_hash"] == b["normalized_hash"]
        score = jaccard(grams[left], grams[right])
        if not exact and score < cfg["near_review"] and titles[left] != titles[right]:
            continue
        reason = ("exact_normalized" if exact else "strong_near" if score >= cfg["near_strong"]
                  else "borderline_near" if score >= cfg["near_review"] else "shared_title")
        review = reviews.get((left, right), {})
        status = review.get("decision", "group" if exact else "pending")
        if status not in {"group", "different", "pending"} or (exact and status != "group"):
            raise ValueError(f"invalid duplicate decision for {(left, right)}")
        if status != "pending" and not exact and not review.get("reviewer"):
            raise ValueError(f"duplicate decision requires reviewer for {(left, right)}")
        audit.append({"left": left, "right": right, "score": round(score, 6), "reason": reason,
                      "decision": status, "reviewer": review.get("reviewer", "exact_rule" if exact else ""),
                      "note": review.get("note", "")})
        if status == "group":
            lo, hi = sorted((root(left), root(right)))
            parent[hi] = lo
        if exact:
            a_sig = sorted((entity["type"], entity["segments"]) for entity in a["entities"])
            b_sig = sorted((entity["type"], entity["segments"]) for entity in b["entities"])
            if a["text"] == b["text"] and a_sig == b_sig:
                excluded.setdefault(right, left)
            elif not review.get("reviewer"):
                audit[-1]["decision"] = "pending"
                audit[-1]["note"] = "Exact match with different coordinate text or annotations"
    return {key: root(key) for key in ids}, audit, excluded
