"""v3 command line.

  pilot    pick the pilot items (chosen manipulation blocks, their paired real items, other real items)
  extract  run the v3 calls (and, optionally, the matched repeated-single baseline) on a list of items
  score    cross-validated comparison: v3 vs single call vs repeated single call, overall and per block

Example (tuning items only; the final holdout is refused):
  python -m panoagent_v3.cli pilot --split splits/half_eval_seed42.json --partition train \
      --fake-blocks 1201 1576 0226 0676 1876 --other-reals 100 --output splits/v3_pilot.json
  python -m panoagent_v3.cli extract --dataset <data> --split splits/v3_pilot.json --partition pilot \
      --repeat-single --output runs/v3_pilot_features.jsonl
  python -m panoagent_v3.cli score --dataset <data> --features runs/v3_pilot_features.jsonl \
      --output-dir runs/v3_pilot_score
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import random
import threading
import time

from panoagent.dataset import PanoFNDDataset, load_split
from panoagent_v2.agents import StageCache
from panoagent_v2.client import OmniClient
from panoagent_v2.evaluation import bootstrap_ci, mcnemar
from panoagent_v2.media import MediaPreparer
from panoagent_v2.scorer import binary_metrics, cross_validated, cross_validated_threshold

from .agents import QAAgents
from .features import (INTEGRITY_FEATURES, MODALITY_FEATURES, QA_FEATURES, SINGLE, SINGLE_MEAN, V3_FEATURES,
                       build_features, localise, top_finding)

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "splits" / "manipulation_blocks_20261212.csv"
HOLDOUT = ROOT / "splits" / "final_holdout_clean_765_20261031.json"
V3 = "v3: single + masked QA + integrity"


def holdout_ids(path: str | Path = HOLDOUT) -> set[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(value) for part in payload["partitions"].values() for value in part}


def refuse_holdout(ids: list[str], what: str) -> None:
    """The 765-item holdout has been reported on; v3 may never touch it, whatever the file is called."""
    overlap = set(ids) & holdout_ids()
    if overlap:
        raise SystemExit(f"{what}: {len(overlap)} of {len(ids)} items are in the final holdout "
                         f"(e.g. {sorted(overlap)[:5]}); it has been used and is not available to v3")


# ---- manipulation blocks ---------------------------------------------------------------------

def load_blocks(path: str | Path = BLOCKS) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["start"], row["end"] = int(row["fake_id_start"]), int(row["fake_id_end"])
        row["offset"] = int(row["real_id_offset"]) if row["real_id_offset"].strip() else None
        row["name"] = f"{row['fake_id_start']} {row['combo']} / {row['manipulated_modality']}"
    return rows


def block_of(sample_id: str, blocks: list[dict]) -> dict | None:
    number = int(sample_id)
    return next((b for b in blocks if b["start"] <= number <= b["end"]), None)


def truth_sources(block: dict) -> set[str]:
    """Sources a correct localisation must name for this block (empty: not scored).

    Only blocks whose altered source is a single medium are scored. A text edit is not scored:
    every finding except a forged source names a written part by construction, so counting those
    as hits would make localisation on those blocks true by definition rather than by performance.
    """
    label = block["manipulated_modality"]
    return {label} if label in {"image", "audio", "video"} else set()


# ---- pilot -----------------------------------------------------------------------------------

def command_pilot(args: argparse.Namespace) -> None:
    allowed = set(load_split(args.split, args.partition))
    refuse_holdout(sorted(allowed), "pilot")
    blocks = load_blocks(args.blocks)
    wanted = {int(x) for x in args.fake_blocks}
    unknown = wanted - {b["start"] for b in blocks}
    if unknown:
        raise SystemExit(f"no manipulation block starts at {sorted(unknown)}")
    fakes, paired = [], set()
    for block in blocks:
        if block["start"] not in wanted:
            continue
        for number in range(block["start"], block["end"] + 1):
            sample_id = f"{number:04d}"
            if sample_id not in allowed:
                continue
            fakes.append(sample_id)
            if block["offset"] is not None and f"{number + block['offset']:04d}" in allowed:
                paired.add(f"{number + block['offset']:04d}")
    fake_ids = {f"{n:04d}" for b in blocks for n in range(b["start"], b["end"] + 1)}
    others = sorted(allowed - fake_ids - paired)
    random.Random(args.seed).shuffle(others)
    others = sorted(others[: args.other_reals])
    ids = sorted(set(fakes) | paired | set(others))
    payload = {"source_split": args.split, "source_partition": args.partition, "seed": args.seed,
               "fake_blocks": sorted(wanted), "counts": {"fake": len(fakes), "paired_real": len(paired),
                                                        "other_real": len(others)},
               "partitions": {"pilot": ids}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"pilot: {len(fakes)} fake + {len(paired)} paired real + {len(others)} other real = {len(ids)} -> {out}")


# ---- extract ---------------------------------------------------------------------------------

def _usage(records: list[dict | None]) -> dict[str, int]:
    total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for record in records:
        if not record or record.get("cached"):
            continue
        for key in total:
            total[key] += int((record.get("usage") or {}).get(key) or 0)
    return total


def _slim(record: dict | None) -> dict | None:
    if record is None:
        return None
    return {k: record.get(k) for k in ("stage", "source", "result", "error", "cached", "raw", "p_fake", "skipped")
            if k in record}


def _localisation_scope(blocks: list[dict]) -> str:
    scored = sorted({b["manipulated_modality"] for b in blocks if truth_sources(b)})
    return ", ".join(scored)


def command_extract(args: argparse.Namespace) -> None:
    ids = load_split(args.split, args.partition)
    refuse_holdout(ids, "extract")
    dataset = PanoFNDDataset(args.dataset)
    if args.limit:
        ids = ids[: args.limit]
    output = Path(args.output)
    done: set[str] = set()
    if output.is_file():
        for line in output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row.get("fatal_error"):
                done.add(row["id"])
    samples = [s for s in dataset.iter_ids(ids) if s.id not in done]
    preparer = MediaPreparer(args.media_cache, frame_count=args.frame_count)
    agents = QAAgents(OmniClient(args.model_id), StageCache(Path(args.cache) / args.model_id),
                      mode=args.mode, max_questions=args.max_questions, integrity=not args.no_integrity)
    lock = threading.Lock()
    print(f"{len(samples)} samples to process ({len(done)} already done), mode={args.mode}", flush=True)

    def run(sample):
        started = time.perf_counter()
        row = {"id": sample.id, "gold": sample.binary_label, "modality_key": sample.modality_key, "mode": args.mode}
        try:
            item = preparer.prepare(sample)
            single = agents.single_call(item)
            qa = agents.run(item)
            own = [single, qa["questions"], qa["compare"], *qa["answers"].values(), *qa["integrity"].values()]
            n_calls = sum(1 for c in own if c and not c.get("skipped"))
            # the budget-matched baseline gets as many calls as v3 itself used on this item
            repeats = agents.repeated_single(item, n_calls - 1) if args.repeat_single else []
            row.update({
                "modalities": list(item.modalities), "media_errors": item.media_errors,
                "single_call": _slim(single), "single_repeats": [_slim(r) for r in repeats],
                "qa": {"main_claim": qa["main_claim"], "questions": _slim(qa["questions"]),
                       "answers": {s: _slim(r) for s, r in qa["answers"].items()},
                       "integrity": {s: _slim(r) for s, r in qa["integrity"].items()},
                       "compare": _slim(qa["compare"]), "outcomes": qa["outcomes"], "same_event": qa["same_event"]},
                "features": build_features(item.modalities, single, qa, repeats),
                "findings": localise(qa),
                "n_calls": n_calls, "n_baseline_calls": 1 + len(repeats),
                "usage": _usage(own + repeats),
            })
        except Exception as exc:  # noqa: BLE001 - one bad item must not stop the run
            row["fatal_error"] = f"{type(exc).__name__}: {exc}"[:800]
        row["latency_seconds"] = round(time.perf_counter() - started, 2)
        with lock:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, s) for s in samples]):
            row = future.result()
            f = row.get("features") or {}
            print(f"{row['id']} {row['modality_key']:18} gold={row['gold']} p_single={f.get(SINGLE)} "
                  f"contradictions={f.get('n_contradiction')} unsupported={f.get('frac_main_unsupported')} "
                  f"manipulated={f.get('any_manipulated')} fatal={row.get('fatal_error')} "
                  f"{row['latency_seconds']}s", flush=True)


# ---- score -----------------------------------------------------------------------------------

def _load_rows(path: str) -> list[dict]:
    rows: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["id"]] = row
    return [rows[key] for key in sorted(rows)]


def _recall(gold: list[str], pred: list[str], idx: list[int]) -> dict:
    hit = sum(pred[i] == gold[i] for i in idx)
    return {"n": len(idx), "correct": hit, "recall": hit / len(idx) if idx else None}


def score_rows(rows: list[dict], groups: list[str], blocks: list[dict], with_modality: bool = False) -> dict:
    """Everything `score` reports, from extracted rows. Pure: no files, no model calls."""
    gold = [r["gold"] for r in rows]
    extra = MODALITY_FEATURES if with_modality else ()
    has_repeats = any(r.get("single_repeats") for r in rows)

    def fit(names):
        return cross_validated(rows, tuple(names) + tuple(extra), groups)

    full = fit(V3_FEATURES)
    systems = {V3: full["predictions"]}
    systems["single + integrity (no QA)"] = fit((SINGLE, *INTEGRITY_FEATURES, "failed_calls"))["predictions"]
    systems["single + masked QA (no integrity)"] = fit((SINGLE, *QA_FEATURES, "failed_calls"))["predictions"]
    if with_modality:  # the modality mix carries label information: give it to every system or to none
        systems["single call"] = fit((SINGLE,))["predictions"]
        if has_repeats:
            systems["repeated single call (mean)"] = fit((SINGLE_MEAN,))["predictions"]
    else:
        systems["single call"] = cross_validated_threshold(rows, lambda r: r["features"][SINGLE], groups)
        if has_repeats:
            systems["repeated single call (mean)"] = cross_validated_threshold(
                rows, lambda r: r["features"][SINGLE_MEAN], groups)

    # which rows belong to which manipulation block; a real item is filed under the block(s) it pairs with
    by_block: dict[str, dict[str, list[int]]] = {}
    index = {r["id"]: i for i, r in enumerate(rows)}
    for i, r in enumerate(rows):
        block = block_of(r["id"], blocks) if r["gold"] == "FAKE" else None
        if block:
            entry = by_block.setdefault(block["name"], {"fake": [], "paired_real": []})
            entry["fake"].append(i)
            if block["offset"] is not None:
                j = index.get(f"{int(r['id']) + block['offset']:04d}")
                if j is not None and j not in entry["paired_real"]:
                    entry["paired_real"].append(j)

    report: dict = {"n_scored": len(rows), "with_modality_features": with_modality, "systems": {},
                    "comparisons": {}, "by_block": {}, "localisation": {}}
    balanced = lambda g, p: binary_metrics(g, p)["balanced_accuracy"]  # noqa: E731
    for name, pred in systems.items():
        report["systems"][name] = {"overall": binary_metrics(gold, pred),
                                   "balanced_accuracy_ci95": bootstrap_ci(gold, pred, balanced)}
    for name in systems:
        if name != V3:
            report["comparisons"][f"{V3} vs {name}"] = mcnemar(gold, systems[V3], systems[name])
    for block, entry in sorted(by_block.items()):
        report["by_block"][block] = {
            name: {"fake": _recall(gold, pred, entry["fake"]), "paired_real": _recall(gold, pred, entry["paired_real"])}
            for name, pred in systems.items()}
        subset = entry["fake"] + entry["paired_real"]
        g = [gold[i] for i in subset]
        report["by_block"][block]["mcnemar v3 vs single call"] = mcnemar(
            g, [systems[V3][i] for i in subset], [systems["single call"][i] for i in subset])

    # localisation: on fake items v3 calls FAKE, does the finding that drove the score involve the altered source?
    tops = []
    for i, r in enumerate(rows):
        top = top_finding(r["features"], full["final_model"], r.get("findings") or [], r["id"])
        tops.append(top)
        block = block_of(r["id"], blocks) if r["gold"] == "FAKE" else None
        truth = truth_sources(block) if block else set()
        if not truth:
            continue
        entry = report["localisation"].setdefault(block["name"], {"fake": 0, "detected": 0, "located": 0, "no_finding": 0})
        entry["fake"] += 1
        if systems[V3][i] == "FAKE":
            entry["detected"] += 1
            if top is None:
                entry["no_finding"] += 1
            elif truth & set(top["sources"]):
                entry["located"] += 1
    report["final_model"] = full["final_model"]
    n = len(rows) or 1
    report["calls_per_item"] = {"v3": sum(r.get("n_calls", 0) for r in rows) / n,
                                "baseline": sum(r.get("n_baseline_calls", 1) for r in rows) / n}
    return {"report": report, "predictions": full["predictions"], "probabilities": full["probabilities"], "tops": tops}


def command_score(args: argparse.Namespace) -> None:
    samples = {s.id: s for s in PanoFNDDataset(args.dataset)}
    all_rows = _load_rows(args.features)
    rows = [r for r in all_rows if not r.get("fatal_error")]
    groups = [PanoFNDDataset.group_key(samples[r["id"]]) for r in rows]
    result = score_rows(rows, groups, load_blocks(args.blocks), args.with_modality)
    report = result["report"]
    report["n_fatal"] = len(all_rows) - len(rows)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for i, r in enumerate(rows):
            handle.write(json.dumps({"id": r["id"], "gold": r["gold"], "modality_key": r["modality_key"],
                                     "prediction": result["predictions"][i], "p_fake": result["probabilities"][i],
                                     "top_finding": result["tops"][i], "findings": r.get("findings") or []},
                                    ensure_ascii=False) + "\n")
    calls = report["calls_per_item"]
    print(f"scored {len(rows)} items ({report['n_fatal']} fatal); calls per item: "
          f"v3 {calls['v3']:.1f}, single-call baseline {calls['baseline']:.1f}")
    for name, value in report["systems"].items():
        m, ci = value["overall"], value["balanced_accuracy_ci95"]
        print(f"{name:40} BalAcc {m['balanced_accuracy']:.1%} [{ci[0]:.1%}, {ci[1]:.1%}] "
              f"REAL {m['real_recall']:.1%} FAKE {m['fake_recall']:.1%}")
    for name, value in report["comparisons"].items():
        print(f"McNemar {name}: {value}")
    print("\nfake recall / paired-real recall by manipulation block")
    for block, value in report["by_block"].items():
        cells = []
        for name in (V3, "single call", "repeated single call (mean)"):
            if name in value:
                f, p = value[name]["fake"], value[name]["paired_real"]
                cells.append(f"{name.split(':')[0]}: {f['correct']}/{f['n']} | {p['correct']}/{p['n']}")
        print(f"  {block:48} " + "   ".join(cells))
    print(f"\nlocalisation (only blocks whose altered source is a single medium: "
          f"{_localisation_scope(load_blocks(args.blocks))}; text edits are not scored)")
    for block, value in report["localisation"].items():
        print(f"  {block:48} located {value['located']}/{value['detected']} detected "
              f"({value['no_finding']} with no finding), {value['fake']} fake")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="panoagent_v3")
    sub = parser.add_subparsers(dest="command", required=True)
    pi = sub.add_parser("pilot")
    pi.add_argument("--split", required=True)
    pi.add_argument("--partition", required=True)
    pi.add_argument("--blocks", default=str(BLOCKS))
    pi.add_argument("--fake-blocks", nargs="+", required=True, help="first fake id of each block to include")
    pi.add_argument("--other-reals", type=int, default=100)
    pi.add_argument("--seed", type=int, default=42)
    pi.add_argument("--output", required=True)
    pi.set_defaults(func=command_pilot)
    ex = sub.add_parser("extract")
    ex.add_argument("--dataset", required=True)
    ex.add_argument("--split", required=True)
    ex.add_argument("--partition", required=True)
    ex.add_argument("--output", required=True)
    ex.add_argument("--model-id", default="qwen3.8-omni-flash")
    ex.add_argument("--cache", default="cache/v2_stages", help="shared with v2 so its single call is reused")
    ex.add_argument("--media-cache", default="cache/v2_media")
    ex.add_argument("--mode", choices=("masked", "direct"), default="masked",
                    help="direct = the one ablation: questions state the fact instead of withholding it")
    ex.add_argument("--max-questions", type=int, default=6)
    ex.add_argument("--repeat-single", action="store_true",
                    help="matched-budget baseline: repeat the single call until it has used as many "
                         "calls as v3 did on that item (at most 5 in all)")
    ex.add_argument("--no-integrity", action="store_true",
                    help="ablation: skip the per-source integrity call")
    ex.add_argument("--frame-count", type=int, default=8)
    ex.add_argument("--workers", type=int, default=4)
    ex.add_argument("--limit", type=int)
    ex.set_defaults(func=command_extract)
    sc = sub.add_parser("score")
    sc.add_argument("--dataset", required=True)
    sc.add_argument("--features", required=True)
    sc.add_argument("--output-dir", required=True)
    sc.add_argument("--blocks", default=str(BLOCKS))
    sc.add_argument("--with-modality", action="store_true",
                    help="add the modality one-hot to every system (never to only one)")
    sc.set_defaults(func=command_score)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
