"""Run comparison and the camus10 adoption rule.

  python rag/compare_runs.py --base F [F ...] --cand F [F ...] [--base-fool F --cand-fool F]

Compares judge means and tells between two sets of probe_scores.jsonl runs and
applies the adoption rule: the guard holds unless voice, factuality or composite
falls by more than the noise band, and the candidate is more human-like when the
mean tell rate falls or the fool rate rises. The owner's blind A/B still decides.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tells  # noqa: E402

AXES = ("voice", "factuality", "engagement")
GUARD_AXES = ("voice", "factuality", "composite")
MEM_AXES = ("voice", "memory", "naturalness")
MEM_GUARD_AXES = ("memory", "naturalness", "composite")
FOOL_MIN_RISE = 0.05


def _load_all(paths):
    if isinstance(paths, str):
        paths = [paths]
    rows = []
    for path in paths or []:
        rows.extend(tells._load_rows(path))
    return rows


def _valid_scores(row, axes):
    scores = row.get("scores") if isinstance(row, dict) else None
    if not isinstance(scores, dict):
        return None
    try:
        return {k: float(scores[k]) for k in axes}
    except (KeyError, TypeError, ValueError):
        return None


def _means_for(paths, axes):
    n = 0
    sums = {k: 0.0 for k in axes}
    composite = 0.0
    for row in _load_all(paths):
        vals = _valid_scores(row, axes)
        if vals is None:
            continue
        n += 1
        for k, v in vals.items():
            sums[k] += v
        composite += sum(vals.values()) / len(axes)
    means = {k: (sums[k] / n if n else 0.0) for k in axes}
    means["composite"] = (composite / n if n else 0.0)
    return means, n


def _group_scores(paths, axes):
    rows = _load_all(paths)
    total = len(rows)
    unscored = 0
    groups = {}
    ids = set()
    for row in rows:
        if isinstance(row, dict) and row.get("id") is not None:
            ids.add(row.get("id"))
        vals = _valid_scores(row, axes)
        if vals is None:
            unscored += 1
            continue
        probe_id = row.get("id") if isinstance(row, dict) else None
        bucket = groups.setdefault(probe_id, {k: [] for k in tuple(axes) + ("composite",)})
        for k in axes:
            bucket[k].append(vals[k])
        bucket["composite"].append(sum(vals.values()) / len(axes))
    means = {pid: {k: sum(v) / len(v) for k, v in bucket.items()}
             for pid, bucket in groups.items()}
    return means, total, unscored, ids


def _bootstrap_ci(diffs, seed=0, draws=5000):
    if not diffs:
        return None, None
    rng = random.Random(seed)
    n = len(diffs)
    boot = []
    for _ in range(draws):
        boot.append(sum(rng.choice(diffs) for _ in range(n)) / n)
    boot.sort()
    lo = boot[int(0.025 * draws)]
    hi = boot[min(draws - 1, int(0.975 * draws))]
    return lo, hi


def _paired_stats(base_paths, cand_paths, axes):
    base_g, base_total, base_unscored, base_ids = _group_scores(base_paths, axes)
    cand_g, cand_total, cand_unscored, cand_ids = _group_scores(cand_paths, axes)
    shared = sorted(set(base_g) & set(cand_g), key=lambda x: (x is None, str(x)))
    base_means, cand_means, cis = {}, {}, {}
    for axis in tuple(axes) + ("composite",):
        if shared:
            base_means[axis] = sum(base_g[p][axis] for p in shared) / len(shared)
            cand_means[axis] = sum(cand_g[p][axis] for p in shared) / len(shared)
            diffs = [cand_g[p][axis] - base_g[p][axis] for p in shared]
            cis[axis] = _bootstrap_ci(diffs)
        else:
            base_means[axis] = cand_means[axis] = 0.0
            cis[axis] = (None, None)
    info = {
        "shared": shared,
        "base_total": base_total, "base_unscored": base_unscored,
        "base_scored": base_total - base_unscored,
        "cand_total": cand_total, "cand_unscored": cand_unscored,
        "cand_scored": cand_total - cand_unscored,
        "base_only": sorted(base_ids - cand_ids, key=str),
        "cand_only": sorted(cand_ids - base_ids, key=str),
        "base_groups": base_g, "cand_groups": cand_g,
    }
    return base_means, cand_means, cis, info


def _means(paths):
    return _means_for(paths, AXES)


def judge_means(paths):
    means, _ = _means(paths)
    return means


def memory_means(paths):
    means, _ = _means_for(paths, MEM_AXES)
    return means


def _tell_mean(report):
    rates = (report or {}).get("rates") or {}
    vals = [float(v) for v in rates.values() if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else 0.0


def verdict(base, cand, noise=0.1):
    bj = base.get("judge", {}) if isinstance(base, dict) else {}
    cj = cand.get("judge", {}) if isinstance(cand, dict) else {}
    reasons = []

    guard_ok = True
    for axis in GUARD_AXES:
        try:
            drop = float(bj.get(axis, 0.0)) - float(cj.get(axis, 0.0))
        except (TypeError, ValueError):
            drop = 0.0
        if round(drop, 9) > noise:
            guard_ok = False
            reasons.append(f"{axis} fell {drop:.3f} (> {noise})")

    bm = base.get("memory") if isinstance(base, dict) else None
    cm = cand.get("memory") if isinstance(cand, dict) else None
    if isinstance(bm, dict) and isinstance(cm, dict) and bm and cm:
        for axis in MEM_GUARD_AXES:
            try:
                drop = float(bm.get(axis, 0.0)) - float(cm.get(axis, 0.0))
            except (TypeError, ValueError):
                drop = 0.0
            if round(drop, 9) > noise:
                guard_ok = False
                reasons.append(f"memory {axis} fell {drop:.3f} (> {noise})")

    base_tells = _tell_mean(base.get("tells") if isinstance(base, dict) else None)
    cand_tells = _tell_mean(cand.get("tells") if isinstance(cand, dict) else None)
    base_fool = base.get("fool") if isinstance(base, dict) else None
    cand_fool = cand.get("fool") if isinstance(cand, dict) else None

    humanlike_better = False
    if cand_tells < base_tells:
        humanlike_better = True
        reasons.append(f"mean tell rate fell {base_tells:.3f} -> {cand_tells:.3f}")
    if base_fool is not None and cand_fool is not None:
        rise = round(float(cand_fool) - float(base_fool), 9)
        if rise >= FOOL_MIN_RISE:
            humanlike_better = True
            reasons.append(f"fool rate rose {float(base_fool):.3f} -> {float(cand_fool):.3f}")

    return {"guard_ok": guard_ok, "humanlike_better": humanlike_better,
            "reasons": reasons}


def _read_fool_file(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    value = data.get("overall", data.get("fool")) if isinstance(data, dict) else data
    return float(value)


def fool_value(spec):
    if spec is None:
        return None
    if os.path.exists(str(spec)):
        return _read_fool_file(str(spec))
    return float(spec)


def _fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def _table_row(name, base, cand, ci=None):
    delta = ""
    if base is not None and cand is not None:
        delta = f"{cand - base:+.3f}"
    row = f"{name:<12} {_fmt(base):>8} {_fmt(cand):>8} {delta:>8}"
    if ci is not None:
        lo, hi = ci
        ci_text = "" if lo is None else f"[{lo:+.3f}, {hi:+.3f}]"
        row += f" {ci_text:>20}"
    return row


def _mean_composite(means, ids):
    vals = [means[pid]["composite"] for pid in ids if pid in means]
    return sum(vals) / len(vals) if vals else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare two eval runs and apply the adoption rule.")
    ap.add_argument("--base", nargs="+", required=True, metavar="F",
                    help="probe_scores.jsonl file(s) for the base run")
    ap.add_argument("--cand", nargs="+", required=True, metavar="F",
                    help="probe_scores.jsonl file(s) for the candidate run")
    ap.add_argument("--base-fool", default=None, metavar="F",
                    help="base fool rate (number or fool_rate.json)")
    ap.add_argument("--cand-fool", default=None, metavar="F",
                    help="candidate fool rate (number or fool_rate.json)")
    ap.add_argument("--base-memory", nargs="+", default=None, metavar="F",
                    help="memory_scores.jsonl file(s) for the base run")
    ap.add_argument("--cand-memory", nargs="+", default=None, metavar="F",
                    help="memory_scores.jsonl file(s) for the candidate run")
    ap.add_argument("--overlap", default=None, metavar="F",
                    help="JSON list of probe ids whose prompts appear in training data")
    args = ap.parse_args(argv)

    base_judge, cand_judge, base_ci, base_info = _paired_stats(args.base, args.cand, AXES)
    base_tells = tells.report(_load_all(args.base))
    cand_tells = tells.report(_load_all(args.cand))
    base_fool = fool_value(args.base_fool)
    cand_fool = fool_value(args.cand_fool)
    base_mem = cand_mem = mem_ci = mem_info = None
    if args.base_memory and args.cand_memory:
        base_mem, cand_mem, mem_ci, mem_info = _paired_stats(
            args.base_memory, args.cand_memory, MEM_AXES)

    print(f"{'metric':<12} {'base':>8} {'cand':>8} {'delta':>8} {'95% CI':>20}")
    for axis in AXES + ("composite",):
        print(_table_row(axis, base_judge[axis], cand_judge[axis], base_ci[axis]))
    print(_table_row("tell_mean", _tell_mean(base_tells), _tell_mean(cand_tells), (None, None)))
    print(_table_row("fool", base_fool, cand_fool, (None, None)))
    if base_mem and cand_mem:
        labels = {"voice": "mem_voice", "memory": "mem_recall", "naturalness": "mem_nat", "composite": "mem_comp"}
        for axis in MEM_AXES + ("composite",):
            print(_table_row(labels[axis], base_mem[axis], cand_mem[axis], mem_ci[axis]))

    if args.overlap:
        with open(args.overlap, encoding="utf-8") as fh:
            overlap_ids = set(json.load(fh))
        shared = base_info["shared"]
        ov = [pid for pid in shared if pid in overlap_ids]
        clean = [pid for pid in shared if pid not in overlap_ids]
        print(f"overlap composite: base {_fmt(_mean_composite(base_info['base_groups'], ov))} (n={len(ov)}), "
              f"cand {_fmt(_mean_composite(base_info['cand_groups'], ov))} (n={len(ov)})")
        print(f"clean composite: base {_fmt(_mean_composite(base_info['base_groups'], clean))} (n={len(clean)}), "
              f"cand {_fmt(_mean_composite(base_info['cand_groups'], clean))} (n={len(clean)})")
        if base_mem and cand_mem:
            mshared = mem_info["shared"]
            mov = [pid for pid in mshared if pid in overlap_ids]
            mclean = [pid for pid in mshared if pid not in overlap_ids]
            print(f"overlap mem_comp: base {_fmt(_mean_composite(mem_info['base_groups'], mov))} (n={len(mov)}), "
                  f"cand {_fmt(_mean_composite(mem_info['cand_groups'], mov))} (n={len(mov)})")
            print(f"clean mem_comp: base {_fmt(_mean_composite(mem_info['base_groups'], mclean))} (n={len(mclean)}), "
                  f"cand {_fmt(_mean_composite(mem_info['cand_groups'], mclean))} (n={len(mclean)})")

    v = verdict({"judge": base_judge, "tells": base_tells, "fool": base_fool,
                 "memory": base_mem if base_mem and mem_info and mem_info["shared"] else None},
                {"judge": cand_judge, "tells": cand_tells, "fool": cand_fool,
                 "memory": cand_mem if cand_mem and mem_info and mem_info["shared"] else None})
    print()
    print(f"base: total rows {base_info['base_total']}, unscored rows {base_info['base_unscored']}, "
          f"probe ids present on one side only: {base_info['base_only']}")
    print(f"cand: total rows {base_info['cand_total']}, unscored rows {base_info['cand_unscored']}, "
          f"probe ids present on one side only: {base_info['cand_only']}")
    print(f"scored rows: base {base_info['base_scored']}, cand {base_info['cand_scored']}")
    reasons = []
    if not base_info["shared"]:
        reasons.append("no scored shared probes")
    if base_info["base_total"] and base_info["base_unscored"] / base_info["base_total"] > 0.10:
        reasons.append(f"base unscored {base_info['base_unscored']}/{base_info['base_total']} (>10%)")
    if base_info["cand_total"] and base_info["cand_unscored"] / base_info["cand_total"] > 0.10:
        reasons.append(f"cand unscored {base_info['cand_unscored']}/{base_info['cand_total']} (>10%)")
    if mem_info:
        if not mem_info["shared"]:
            reasons.append("memory no scored shared probes")
        if mem_info["base_total"] and mem_info["base_unscored"] / mem_info["base_total"] > 0.10:
            reasons.append(f"memory base unscored {mem_info['base_unscored']}/{mem_info['base_total']} (>10%)")
        if mem_info["cand_total"] and mem_info["cand_unscored"] / mem_info["cand_total"] > 0.10:
            reasons.append(f"memory cand unscored {mem_info['cand_unscored']}/{mem_info['cand_total']} (>10%)")
    if reasons:
        print(f"guard_ok: INVALID ({'; '.join(reasons)})")
        return 2
    print(f"guard_ok: {v['guard_ok']}")
    print(f"humanlike_better: {v['humanlike_better']}")
    print("reasons:")
    for reason in v["reasons"]:
        print(f"  - {reason}")
    print("owner's blind A/B decides adoption")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
