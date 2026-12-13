"""Build held-out evidence from a completed campaign, without reading gold or rerunning models."""
from collections import Counter, defaultdict
from statistics import median

from src.data.io import ROOT, TYPE_NAMES, file_hash, read_json, read_jsonl, value_hash, write_json
from src.evaluation.reporting import FIGS, TEX, pct, read_csv, tex_table
from src.evaluation.study import scores, table


def extraction_tables(folder, schedule, receipt):
    metrics = read_json(folder / "metrics.json")
    rows, labels, subsets, intervals = [], [], [], []
    for role in ("primary", "supplementary"):
        diag = read_json(folder / f"diagnostics_{role}.json")
        # The diagnostic key is inherited from validation. The receipt identifies the split.
        bootstrap = diag["paired_validation_bootstrap"]
        for pair, (low, high) in bootstrap["micro_f1_delta_95_percentile"].items():
            intervals.append(dict(role=role, comparison=pair, lower_pp=100*low, upper_pp=100*high,
                                  draws=bootstrap["draws"], recipes=bootstrap["recipes"]))
        for model, setting in schedule[role].items():
            point = f"{role}_{model}"
            result = metrics[point]
            errors = diag["false_negative_categories"][model]
            if (result["sentences"] != receipt["sentences"] or
                    sum(errors.values()) != result["micro"]["fn"]):
                raise ValueError(f"Inconsistent counts for {point}")
            identity = dict(role=role, model=model, setting=setting)
            reasons = {k: errors.get(k, 0) for k in ("selector_skip", "wrong_type_same_span",
                       "same_type_boundary_overlap", "other_extractor_miss")}
            rows.append(dict(**identity, **scores(result), **reasons))
            for label, values in result["per_type"].items():
                route = result.get("routing", {}).get("per_type", {}).get(label, {})
                labels.append(dict(**identity, type=label, **values, presence=route.get("support"),
                                   presence_recall=route.get("recall")))
            for subset, values in result["subsets"].items():
                subsets.append(dict(**identity, subset=subset, **values))
    if len(rows) != receipt["points"] or len(metrics) != len(rows):
        raise ValueError("Incomplete point list")
    return dict(extraction=rows, by_type=labels, difficult=subsets, bootstrap=intervals)


def timing_table(folder, schedule, receipt):
    protocol = schedule["benchmark"]
    rounds = range(1, protocol["repetitions"] + 1)
    expected = {(f"{role}_{name}", size) for role in ("primary", "supplementary")
                for name in schedule[role] for size in protocol["batches"]}
    totals = defaultdict(Counter)
    latencies = defaultdict(list)
    raw = read_csv(folder / "timings.csv")
    for r in raw:
        key = r["label"], int(r["batch_size"])
        latencies[key, int(r["round"])].append(float(r["ms"]))
        totals[key].update({k:int(r[k]) for k in ("selected", "pairs", "forwards", "router_forwards",
                                                  "input_tokens", "padded_tokens")})
    if len(raw) != receipt["timings"] or {k:len(v) for k,v in latencies.items()} != {
            (key, i): protocol["timed_batches"] for key in expected for i in rounds}:
        raise ValueError("Incomplete timing rounds")
    rows = []
    for r in read_csv(folder / "efficiency.csv"):
        key = r["point"], int(r["batch_size"])
        expected.remove(key)
        if int(r["batches"]) != protocol["timed_batches"] * protocol["repetitions"]:
            raise ValueError("Unexpected number of batches")
        role, model = key[0].split("_")
        queries = totals[key].pop("selected")
        rows.append(dict(role=role, model=model, **r, type_queries=queries,
                         selected_types=queries / (key[1] * int(r["batches"])) if model != "E1" else None,
                         **totals[key]))
    if expected:
        raise ValueError("Missing efficiency records")
    return rows, [dict(point=label, batch_size=size, round=rep, batches=len(ms), median_ms=median(ms))
                  for ((label, size), rep), ms in sorted(latencies.items())]


def prediction_audit(folder, receipt):
    """Check whether changes to selected labels propagated to actual predicted spans."""
    def spans(row):
        return {(e["type"], tuple(map(tuple,e["segments"]))) for e in row["entities"]}

    points = ("primary_E2", "supplementary_E5", "supplementary_E6b")
    paths = [folder / f"predictions_{p}.jsonl" for p in points]
    counts = Counter(sentences=0, different_routes_E5_E6b=0, different_spans_E5_E6b=0,
                     different_spans_E2_E5=0, missing_predictions_vs_E2=0,
                     disagreements_with_filtered_E2=0)
    for full, cost, weighted in zip(*(read_jsonl(p) for p in paths), strict=True):
        if len({(r["recipe_id"], r["sentence_id"]) for r in (full,cost,weighted)}) != 1:
            raise ValueError("Mismatched prediction order")
        allowed = {TYPE_NAMES[i] for i in cost["selected_type_ids"]}
        base, routed = spans(full), spans(cost)
        counts["sentences"] += 1
        counts["different_routes_E5_E6b"] += cost["selected_type_ids"] != weighted["selected_type_ids"]
        counts["different_spans_E5_E6b"] += routed != spans(weighted)
        counts["different_spans_E2_E5"] += base != routed
        counts["missing_predictions_vs_E2"] += len(base-routed)
        counts["disagreements_with_filtered_E2"] += routed != {s for s in base if s[0] in allowed}
    if counts["sentences"] != receipt["sentences"]:
        raise ValueError("Incomplete prediction records")
    return dict(counts=counts, sha256={p.name:file_hash(p) for p in paths})


def comparisons(records):
    """Describe predeclared points against full KA. Never select a model here."""
    quality = records["extraction"]
    base = next(r for r in quality if r["model"] == "E2")
    timing = {(r["role"],r["model"],int(r["batch_size"])): float(r["median_ms"])
              for r in records["efficiency"]}
    deltas = []
    for r in quality:
        role, name = r["role"], r["model"]
        row = dict(role=role, model=name, setting=r["setting"])
        for key in ("f1", "macro_f1", "rare_recall"):
            row[key+"_delta_pp"] = (None if r[key] is None or base[key] is None
                                    else 100 * (r[key] - base[key]))
        row["query_reduction_pct"] = (None if r["queries"] is None else
                                      100 * (1 - r["queries"] / base["queries"]))
        for size in (1, 8):
            row[f"latency_reduction_b{size}_pct"] = 100 * (
                1 - timing[role,name,size] / timing["primary","E2",size])
        deltas.append(row)
    return deltas


def paired_figure(records):
    """Recipe bootstrap uncertainty conditional on the fitted seed-42 models."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    quality = {(r["role"], r["model"]): r["f1"] for r in records["extraction"]}
    estimates = []
    for r in records["bootstrap"]:
        role, pair = r["role"], r["comparison"]
        if (role == "primary") != (pair == "E2-E1"):
            continue  # all primary selectors reproduce E2 and the E2-E1 contrast is shared
        a,b = pair.split("-")
        def score(name):
            return quality[role if name not in ("E1","E2") else "primary",name]
        estimates.append((pair.replace("-", " − "), 100*(score(a)-score(b)), r["lower_pp"], r["upper_pp"]))
    fig, ax = plt.subplots(figsize=(7.4, 2.85))
    ax.axvline(0, color="#627586", ls="--", linewidth=1)
    for i, (_, delta, lo, hi) in enumerate(estimates):
        color = "#163248" if i == 0 else "#00796B"
        ax.plot([lo,hi], [i,i], color=color, lw=2, marker="|", markersize=8)
        ax.scatter(delta, i, color=color, s=40, zorder=3)
        ax.text(1.035, i, f"{delta:+.2f}  [{lo:+.2f}, {hi:+.2f}]", va="center",
                transform=ax.get_yaxis_transform(), fontsize=9, color=color)
    ax.set_yticks(range(len(estimates)), [v[0] for v in estimates], fontsize=9)
    ax.set_ylim(len(estimates)-0.5, -0.5)
    ax.set_xlabel("Difference in exact micro-F1 (percentage points)", fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe3ea", lw=.7)
    ax.spines[["left","right","top"]].set_visible(False)
    ax.tick_params(length=0, pad=7)
    fig.subplots_adjust(left=.16, right=.73, bottom=.23, top=.98)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "heldout_intervals.png", dpi=230, bbox_inches="tight")
    plt.close(fig)


def paper_tables(quality, timing):
    TEX.mkdir(parents=True, exist_ok=True)
    for role in ("primary", "supplementary"):
        models = {r["model"]:r for r in quality if r["role"] == role}
        speed = {(r["model"],int(r["batch_size"])): r for r in timing if r["role"] == role}
        tex_table("heldout_" + role, ["Model","F1","Macro","Rare R","Types","Type R","B1","B8"],
                  [[n, pct(r["f1"]), pct(r["macro_f1"]), pct(r["rare_recall"]),
                    "--" if r["queries"] is None else f'{r["queries"]:.2f}', pct(r["presence_recall"]),
                    *[f'{float(speed[n,b]["median_ms"]):.2f}' for b in (1,8)]]
                   for n,r in models.items()])


def export(audit_predictions=False):
    lock = read_json(ROOT / "configs/test_lock.json")
    digest = value_hash(lock["frozen"])
    if digest != lock["digest"]:
        raise ValueError("Lock digest mismatch")
    folder = ROOT / "outputs/heldout" / digest
    if not (folder / "completed.json").is_file():
        raise FileNotFoundError("No completed campaign for this lock. No tables written.")
    start, done = [read_json(folder / filename) for filename in ("started.json","completed.json")]
    if any(r["split"] != "test" or r["digest"] != digest for r in (start, done)):
        raise ValueError("Wrong split or campaign")
    reviews = start["reviews"]
    authorization = start.get("authorization")
    if authorization is not None:
        if (authorization != read_json(ROOT / "configs/test_authorization.json")
                or authorization["original_digest"] != digest
                or authorization["decision"] != "authorize_one_run"
                or authorization["recorded_at"] > start["start"]
                or reviews != read_json(ROOT / "configs/test_reviews.json")
                or authorization["review_file_sha256"] != file_hash(ROOT / "configs/test_reviews.json")):
            raise ValueError("Inconsistent pre-test amendment")
    elif any(reviews[k]["decision"] != "approved" or reviews[k]["digest"] != digest
             for k in ("A","B")):
        raise ValueError("Missing recorded approvals")
    schedule = lock["frozen"]["schedule"]
    records = extraction_tables(folder, schedule, done)
    records["efficiency"], records["rounds"] = timing_table(folder, schedule, done)
    records["vs_full_ka"] = comparisons(records)
    target = ROOT / "reports/tables/heldout"
    for name, rows in records.items():
        table(target / (name + ".csv"), rows)
    if audit_predictions:
        write_json(target / "prediction_audit.json", prediction_audit(folder, done))
    paper_tables(records["extraction"], records["efficiency"])
    paired_figure(records)
    files = ["started.json", "completed.json", "metrics.json", "diagnostics_primary.json",
             "diagnostics_supplementary.json", "timings.csv", "efficiency.csv"]
    write_json(target / "sources.json", dict(campaign=done, protocol_amendment=authorization,
               sha256={name:file_hash(folder / name) for name in files}))
    return target
