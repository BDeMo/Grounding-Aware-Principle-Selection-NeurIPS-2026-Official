"""Score GAP and Instruct using VLMEvalKit exact matching.

python score_main.py POPE --seed 42
python score_main.py POPE --seed 42 --route-mode parallel
python score_main.py POPE --aggregate --route-mode parallel
python score_main.py HallusionBench --seed 42 --conditions full
python score_main.py AMBER --aggregate
"""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

from prepare import CACHE, COUNTS, TSV_SHA256, sha, signature

BENCH = tuple(COUNTS)
METHODS = ("instruct", "full")
SEEDS = (42, 43, 44)
TRUTH = ("Yes", "No")
PRED = TRUTH + ("Unknown",)
AMBER_GROUPS = {
    "discriminative-attribute-state": "Attribute",
    "discriminative-attribute-number": "Attribute",
    "discriminative-attribute-action": "Attribute",
    "discriminative-hallucination": "Existence",
    "discriminative-relation": "Relation",
    "relation": "Relation",
}
POLICY = {
    "judge": "exact_matching",
    "unit": "percent",
    "matrix": "Rows: gold Yes/No. Columns: Yes/No/Unknown.",
    "unknown": "Incorrect for accuracy and strict absent recall. Non-Yes for native POPE F1.",
    "pope": "Every question counts once per listed subset. F1 uses pooled counts.",
    "R_prime": "Predicted No among all gold No, including unanswered examples in denominator.",
    "non_yes_on_absent": "1 - FPR. Unlike strict R_prime, this includes Unknown as non-Yes.",
    "hallusion": "aAcc, fAcc, qAcc and their arithmetic mean are reported separately.",
    "amber": "Avg ACC is the mean of category accuracies. Micro accuracy counts all items.",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dumps(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def atomic(path, contents):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8",
                                     newline="", delete=False) as f:
        f.write(contents)
    os.replace(f.name, path)


def save(path, obj):
    atomic(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def unique(pairs):
    d = dict(pairs)
    check(len(d) == len(pairs), "Duplicate JSON key")
    return d


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def prediction_config(source, bench, seed, meta, route_mode="joint"):
    config = read(source.with_suffix(".config"))
    check(config.get("route_mode", "joint") == route_mode,
          f"Prediction route mode does not match --route-mode {route_mode}: {source}")
    check(config["bench"] == bench and config["seed"] == seed and config["inputs"] == meta
          and config["limit"] == 0 and config["model"] and config["code"]
          and config["masks"] and config["images"], "Invalid run configuration")
    return config


def prediction_source(args, manifest, meta):
    base = args.root / "results"
    if args.route_mode == "parallel":
        base /= "parallel"
    source = (args.predictions or (args.results_root or base) / str(args.seed) / manifest.name).resolve()
    # External files without a sidecar have only the caller's declared mode.
    if args.predictions and not source.with_suffix(".config").exists():
        return source, None
    return source, prediction_config(source, args.bench, args.seed, meta, args.route_mode)


def score_dir(args, bench):
    return args.root / "scores" / ("main" if args.route_mode == "joint" else "parallel") / bench


def rows(path, bench, seed=None, conditions=(), config=None, route_mode="joint"):
    result = {}
    run_id = signature(config) if config is not None else None
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line, object_pairs_hook=unique)
            idx = str(r["index"])
            loc = f"{path}:{number} index {idx}"
            check(r["index"] is not None and idx.strip() and idx not in result, loc)
            if seed is None:
                result[idx] = r["question"]
                continue
            check(r["seed"] == seed and r.get("bench") == bench
                  and not r.get("error"), f"Seed, benchmark, or execution error at {loc}")
            check(r.get("route_mode", route_mode) == route_mode, f"Wrong route mode at {loc}")
            if config is not None:
                check(r.get("run") == run_id and r.get("model") == config["model"],
                      f"Wrong prediction configuration at {loc}")
            p = r["predictions"]
            check(isinstance(p, dict) and set(conditions) <= set(p), f"Missing method at {loc}")
            for name in conditions:
                v = p[name]
                check(isinstance(v, str) and v.strip()
                      and len(v.encode("utf-16-le")) <= 65534
                      and "failed to obtain answer via api" not in v.lower(),
                      f"Missing, failed or overlong answer for {name} at {loc}")
            result[idx] = {name: p[name] for name in conditions}
    return result


def inputs(root, bench):
    q = root / "data" / (bench + ".jsonl")
    meta = read(q.with_suffix(".meta"))
    tsv = Path(os.environ["LMUData"]) / (bench + ".tsv")
    check(meta["name"] == bench and meta["tsv"] == TSV_SHA256[bench] == sha(tsv) and meta["sha256"] == sha(q),
          f"Changed TSV or input manifest for {bench}")
    check(meta["n"] == COUNTS[bench], "Unexpected input size")
    return q, meta


def pct(num, den):
    return 100 * num / den if den else 0.0


def confusion(items):
    counts = Counter((r["answer"], r["extracted"]) for r in items)
    matrix = {t: {p: counts[t, p] for p in PRED} for t in TRUTH}
    y, n = matrix["Yes"], matrix["No"]
    pos, neg = sum(y.values()), sum(n.values())
    check(pos + neg == len(items) > 0, "Invalid answers or extractions")
    tp, tn, fp = y["Yes"], n["No"], n["Yes"]
    return dict(n=pos + neg, unknown=y["Unknown"] + n["Unknown"], matrix=matrix,
                accuracy=pct(tp + tn, pos + neg), precision=pct(tp, tp + fp),
                recall=pct(tp, pos), R_prime=pct(tn, neg),
                non_yes_on_absent=pct(neg - fp, neg), F1=pct(2 * tp, pos + tp + fp))


def groups(items, key):
    out = defaultdict(list)
    for x in items:
        out[key(x)].append(x)
    return out


def hallusion(items):
    def group_score(which):
        by = groups(items, lambda r: (r["l2-category"], r["index"].split("_")[3],
                                      r["index"].split("_")[which]))
        return pct(sum(all(x["correct"] for x in part) for part in by.values()), len(by))
    return dict(aAcc=pct(sum(x["correct"] for x in items), len(items)),
                fAcc=group_score(4), qAcc=group_score(5))


def agrees(actual, wanted, where):
    a = float(actual)
    check(math.isfinite(a) and 0 <= a <= 100 and abs(a - wanted) < 1e-6,
          f"Native score mismatch for {where}: {actual} vs {wanted}")


def audit(bench, items, native):
    """Recompute all native metrics from native extractions, preserving splits."""
    scores, diagnostics = {}, {}
    if bench == "POPE":
        sets = defaultdict(list)
        for item in items:
            parts = [c.strip() for c in item["category"].split(",")]
            check(len(set(parts)) == len(parts), "Duplicate POPE category")
            for c in parts:
                sets[c].append(item)
        check(set(sets) == {"random", "popular", "adversarial"}, "Unexpected POPE subsets")
        sets["Overall"] = [x for part in sets.values() for x in part]
        check(len(items) == 5127 and len(sets["Overall"]) == 9000, "POPE coverage failure")
        nrows = {r["split"]: r for r in native}
        check(set(nrows) == set(sets) and len(native) == len(sets), "Missing POPE splits")
        for key, part in sorted(sets.items()):
            diag = confusion(part)
            diagnostics[key] = diag
            target = 4500 if key == "Overall" else 1500
            check(all(sum(row.values()) == target for row in diag["matrix"].values()),
                  f"Unexpected POPE class counts in {key}")
            for k, col in [("F1", "Overall"), ("accuracy", "acc"),
                           ("precision", "precision"), ("recall", "recall")]:
                agrees(nrows[key][col], diag[k], key + "/" + col)
            for k in ("precision", "R_prime", "accuracy", "F1", "recall", "non_yes_on_absent"):
                scores[key + "/" + k] = diag[k]
    elif bench == "HallusionBench":
        sets = {"Overall": items}
        for field in ("category", "l2-category"):
            if field in items[0]:
                for key, part in groups(items, lambda r: r[field]).items():
                    sets[field + "/" + key] = part
        pending = list(native)
        for key, part in sorted(sets.items()):
            diagnostics[key] = confusion(part)
            values = hallusion(part)
            label = key.split("/", 1)[-1]
            match = next((row for row in pending if str(row["split"]) == label
                          and all(abs(float(row[k]) - v) < 1e-6 for k, v in values.items())), None)
            check(match is not None, f"Missing or inconsistent HallusionBench split {key}")
            pending.remove(match)
            for k, v in values.items():
                scores[key + "/" + k] = v
            scores[key + "/mean_a_f_q"] = statistics.mean(values.values())
        check(not pending, "Unexpected HallusionBench split")
    else:
        check(bench == "AMBER" and len(native) == 1, "Expected one AMBER row")
        sets = groups(items, lambda r: AMBER_GROUPS.get(r["category"], r["category"]))
        check(set(sets) == {"Attribute", "Existence", "Relation"}, "Unexpected AMBER categories")
        for key, part in sorted(sets.items()):
            diagnostics[key] = confusion(part)
            scores[key] = diagnostics[key]["accuracy"]
            agrees(native[0][key], scores[key], key)
        scores["Avg ACC"] = statistics.mean(scores.values())
        agrees(native[0]["Avg ACC"], scores["Avg ACC"], "Avg ACC")
        diagnostics["Overall"] = confusion(items)
        scores["micro_accuracy"] = diagnostics["Overall"]["accuracy"]
        for cat, part in groups(items, lambda r: r["category"]).items():
            diagnostics["raw/" + cat] = confusion(part)
    return scores, diagnostics


def evaluate_one(dataset, frame, bench, name, predictions, dest, extract):
    import pandas as pd
    table = frame.copy()
    table["prediction"] = [predictions[str(i)][name] for i in frame["index"]]
    xlsx = dest / (bench + ".xlsx")
    with pd.ExcelWriter(xlsx, engine="xlsxwriter", engine_kwargs={"options": {
            "strings_to_formulas": False, "strings_to_urls": False}}) as writer:
        table.to_excel(writer, index=False)
    dataset.evaluate(str(xlsx), model="exact_matching", nproc=1)
    native_file = dest / (bench + "_score.csv")
    aux_file = dest / (bench + "_auxmatch.xlsx")
    with native_file.open(encoding="utf-8-sig", newline="") as f:
        native = list(csv.DictReader(f))
    aux = pd.read_excel(aux_file, keep_default_na=False)
    by_id = {str(r["index"]): r for r in aux.to_dict("records")}
    check(len(by_id) == len(aux) == len(frame), "Duplicate or missing native extractions")
    items = []
    for src in table.to_dict("records"):
        idx = str(src["index"])
        a = by_id[idx]
        gold, pred = str(src["answer"]).strip().capitalize(), str(a["extracted"])
        check(gold in TRUTH and gold == str(a["answer"]).strip().capitalize(), "Gold label mismatch")
        check(pred in PRED and pred == extract(src["prediction"]), "Native extraction mismatch")
        check(str(a["score"]).lower() in (str(gold == pred).lower(), str(int(gold == pred))),
              "Native accuracy mismatch")
        entry = dict(index=idx, question=str(src["question"]), answer=gold,
                     prediction=src["prediction"], extracted=pred, correct=gold == pred)
        for col in ("category", "l2-category"):
            if col in src:
                entry[col] = str(src[col])
        items.append(entry)
    scores, diagnostics = audit(bench, items, native)
    failed = [r for r in items if r["extracted"] == "Unknown"]
    for filename, subset in (("items.jsonl", items), ("unknown.jsonl", failed)):
        atomic(dest / filename, "".join(dumps(r) + "\n" for r in subset))
    return dict(scores=scores, diagnostics=diagnostics, n=len(items), n_unknown=len(failed),
                native=native, artifact_dir=str(dest),
                artifacts={p.name: sha(p) for p in dest.iterdir() if p.is_file()})


def offline(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple):
        raise OSError("No network during scoring")
    if event == "socket.getaddrinfo" and args[0] not in (None, "localhost", "127.0.0.1", "::1"):
        raise OSError("No remote lookup during scoring")


def evaluate(args):
    bench, seed = args.bench, args.seed
    q, meta = inputs(args.root, bench)
    source, config = prediction_source(args, q, meta)
    fingerprint = sha(source)
    prompts = rows(q, bench)
    pred = rows(source, bench, seed, args.conditions, config, args.route_mode)
    check(len(prompts) == meta["n"] and prompts.keys() == pred.keys(), "Incomplete or extra predictions")
    sys.addaudithook(offline)
    from vlmeval.dataset import build_dataset, image_yorn
    from vlmeval.dataset.utils import yorn
    ds = build_dataset(bench)
    check(ds is not None, f"Unsupported dataset {bench}")
    frame = ds.data.drop(columns=["image"], errors="ignore").copy()
    check(len(frame) == meta["n"] and set(map(str, frame["index"])) == pred.keys(),
          "Native dataset indices differ from prepared manifest")
    out = score_dir(args, bench) / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.conditions:
        dest = Path(tempfile.mkdtemp(prefix=name + "-", dir=out))
        r = evaluate_one(ds, frame, bench, name, pred, dest, yorn.YOrN_Extraction)
        check(fingerprint == sha(source) and sha(q) == meta["sha256"], "Changed scoring inputs")
        r.update(seed=seed, method=name, bench=bench, route_mode=args.route_mode, meta=meta, policy=POLICY,
                 input_path=str(source), input_sha256=fingerprint, config=config,
                 code={s: sha(p) for s, p in [("score_main", __file__), ("image_yorn", image_yorn.__file__),
                                               ("yorn", yorn.__file__)]})
        save(out / (name + ".json"), r)
        print(bench, seed, name, "unknown", r["n_unknown"], "/", r["n"],
              {k:v for k,v in r["scores"].items() if "/" not in k or k.startswith("Overall/")}, flush=True)


def summarize(group):
    check(tuple(r["seed"] for r in group) == SEEDS, "Exactly three seeds required")
    first = group[0]
    for r in group:
        check(r.get("route_mode", "joint") == first.get("route_mode", "joint"),
              "Route mode differs across seeds")
        for k in ("method", "bench", "meta", "policy", "code", "n"):
            check(r[k] == first[k], f"Seed protocol mismatch in {k}")
        check(r.get("config") == first.get("config"), "Inference configuration differs across seeds")
        check(r["scores"].keys() == first["scores"].keys(), "Seed score keys differ")
    stats = {}
    for key in first["scores"]:
        vals = [r["scores"][key] for r in group]
        check(all(math.isfinite(v) and 0 <= v <= 100 for v in vals), "Invalid percentage")
        stats[key] = dict(values=vals, mean=statistics.mean(vals), sample_sd=statistics.stdev(vals))
    return stats


def aggregate(args, bench):
    _, meta = inputs(args.root, bench)
    out = score_dir(args, bench)
    digest = {}
    summary = {}
    buffer = io.StringIO()
    w = csv.writer(buffer)
    w.writerow(["benchmark", "method", "metric_pct", *SEEDS, "mean", "sample_sd", "distinct_item_files"])
    reference = None
    protocol = None
    for name in sorted(args.conditions):
        group = []
        for seed in SEEDS:
            f = out / str(seed) / (name + ".json")
            r = read(f)
            check(r.get("route_mode", "joint") == args.route_mode, f"Wrong route mode in report {f}")
            check((r["bench"], r["method"], r["seed"], r["n"]) == (bench, name, seed, meta["n"])
                  and r["meta"] == meta and r["policy"] == POLICY, f"Wrong report {f}")
            check(r["code"]["score_main"] == sha(__file__), "Scorer changed. Re-score all seeds.")
            reference = reference or r["code"]
            check(r["code"] == reference, "Evaluator changed across methods")
            p = Path(r["input_path"])
            if r["config"] is not None:
                check(r["config"] == prediction_config(p, bench, seed, meta, args.route_mode),
                      "Prediction configuration changed after scoring")
                r["config"] = {k: v for k, v in r["config"].items() if k != "seed"}
                r["config"].setdefault("route_mode", "joint")
            current = {"inference": r["config"]}
            protocol = protocol or current
            check(protocol == current, "Inference configuration differs across methods or seeds")
            if p not in digest:
                digest[p] = sha(p)
            check(r["input_sha256"] == digest[p], f"Predictions changed: {p}")
            for file, expected in r["artifacts"].items():
                check(sha(Path(r["artifact_dir"]) / file) == expected, f"Modified artifact: {file}")
            group.append(r)
        stats = summarize(group)
        distinct = len({r["artifacts"]["items.jsonl"] for r in group})
        summary[name] = dict(metrics=stats, unknown=[r["n_unknown"] for r in group],
                             distinct_item_files=distinct, seed_reports_sha256=[
                                 sha(out / str(seed) / (name + ".json")) for seed in SEEDS])
        for metric, stat in stats.items():
            w.writerow([bench, name, metric, *stat["values"], stat["mean"], stat["sample_sd"], distinct])
    stem = out / ("summary-" + "-".join(sorted(args.conditions)))
    atomic(stem.with_suffix(".csv"), buffer.getvalue())
    save(stem.with_suffix(".json"), dict(bench=bench, route_mode=args.route_mode, seeds=SEEDS,
                                        meta=meta, code=reference, policy=POLICY, methods=summary, **protocol))
    print(stem.with_suffix(".csv"))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument("bench", choices=BENCH)
    cli.add_argument("--route-mode", choices=("joint", "parallel"), default="joint",
                     help="Use results/ and scores/main/ (joint) or results/parallel/ and scores/parallel/")
    choose = cli.add_mutually_exclusive_group(required=True)
    choose.add_argument("--seed", type=int, choices=SEEDS)
    choose.add_argument("--aggregate", action="store_true")
    ov = cli.add_mutually_exclusive_group()
    ov.add_argument("--results-root", type=Path, help="Override the directory containing seed subdirectories")
    ov.add_argument("--predictions", type=Path,
                    help="Explicit JSONL file. Without a companion .config, the declared mode is unverified.")
    cli.add_argument("--conditions", nargs="+", choices=METHODS, default=METHODS)
    args = cli.parse_args()
    args.root = args.root.resolve()
    if len(set(args.conditions)) != len(args.conditions):
        cli.error("Duplicate method")
    os.environ["LMUData"] = str(CACHE)
    os.environ.update(PRED_FORMAT="xlsx", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1")
    if args.aggregate:
        if args.results_root or args.predictions:
            cli.error("Aggregate reads original prediction paths recorded at scoring time")
        aggregate(args, args.bench)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
