"""v3 features and localisation. Fixed before any v3 result was seen."""

from __future__ import annotations

from typing import Any

from .agents import MEDIA, REPLIED

MODALITY_FEATURES = ("has_text", "has_image", "has_audio", "has_video")
QA_FEATURES = ("n_contradiction", "any_contradiction", "frac_main_unsupported", "frac_event_mismatch", "n_confirmed")
INTEGRITY_FEATURES = ("any_manipulated", "frac_integrity_uncertain")
SINGLE = "single_p_fake"
SINGLE_MEAN = "single_mean_p_fake"
V3_FEATURES = (SINGLE, *QA_FEATURES, *INTEGRITY_FEATURES, "failed_calls")
ALL_FEATURES = (*MODALITY_FEATURES, SINGLE, SINGLE_MEAN, *QA_FEATURES, *INTEGRITY_FEATURES, "has_qa", "failed_calls")

# Sources that normally carry an item's central claim. An image rarely states it, so an image that
# "does not mention" the claim is not evidence of anything.
STRONG = ("article", "audio", "video")

FINDING_FEATURES = {
    "forged_source": ("any_manipulated",),
    "contradiction": ("n_contradiction", "any_contradiction"),
    "unsupported_claim": ("frac_main_unsupported",),
    "different_event": ("frac_event_mismatch",),
}


def _p(record: dict | None) -> float | None:
    value = (record or {}).get("p_fake")
    return float(value) if isinstance(value, (int, float)) else None


def build_features(modalities: tuple[str, ...], single: dict | None, qa: dict,
                   repeats: list[dict] | None = None) -> dict[str, float]:
    """`repeats` only feeds single_mean_p_fake: the baseline must not change any v3 feature."""
    f = {name: 0.0 for name in ALL_FEATURES}
    for name in ("text", "image", "audio", "video"):
        f[f"has_{name}"] = float(name in modalities)
    p = _p(single)
    f[SINGLE] = 0.5 if p is None else p
    votes = [x for x in [p, *(_p(r) for r in repeats or [])] if x is not None]
    f[SINGLE_MEAN] = sum(votes) / len(votes) if votes else 0.5

    outcomes = qa.get("outcomes") or []
    replied = [o for o in outcomes if o["status"] in REPLIED]
    f["has_qa"] = float(bool(replied))
    different = sum(o["status"] == "different" for o in outcomes)
    f["n_contradiction"] = float(min(6, different))
    f["any_contradiction"] = float(different > 0)
    f["n_confirmed"] = float(min(6, sum(o["status"] == "same" for o in outcomes)))
    # "not mentioned" counts only for a central claim, and only when every source that would
    # normally carry it stays silent.
    main: dict[str, list[str]] = {}
    for o in replied:
        if o["main"] and o["source"] in STRONG:
            main.setdefault(o["id"], []).append(o["status"])
    if main:
        f["frac_main_unsupported"] = sum(all(s == "not_mentioned" for s in v) for v in main.values()) / len(main)
    events = [v for v in (qa.get("same_event") or {}).values() if v in {"yes", "no"}]
    if events:
        f["frac_event_mismatch"] = sum(v == "no" for v in events) / len(events)

    answers = qa.get("answers") or {}
    integrity = [(r.get("result") or {}).get("integrity") for r in (qa.get("integrity") or {}).values()
                 if r.get("result")]
    if integrity:
        f["any_manipulated"] = float(any(v == "manipulated" for v in integrity))
        f["frac_integrity_uncertain"] = sum(v == "uncertain" for v in integrity) / len(integrity)
    calls = [single, qa.get("questions"), qa.get("compare"), *answers.values(), *(qa.get("integrity") or {}).values()]
    f["failed_calls"] = float(sum(1 for c in calls if c and c.get("error")))
    return f


def localise(qa: dict) -> list[dict[str, Any]]:
    """Every suspicious finding with the sources it involves.

    A contradiction involves two sources and does not say which one was altered, so it is
    reported as a pair. Only a forged source points at a single modality.
    """
    findings: list[dict[str, Any]] = []
    for source, record in (qa.get("integrity") or {}).items():
        result = record.get("result") or {}
        if result.get("integrity") == "manipulated":
            findings.append({"type": "forged_source", "sources": [source], "cues": result.get("cues") or []})
    outcomes = qa.get("outcomes") or []
    for o in outcomes:
        if o["status"] == "different":
            findings.append({"type": "contradiction", "sources": [o["origin"], o["source"]],
                             "question": o["question"], "expected": o["expected"], "found": o["found"],
                             "evidence": o["evidence"]})
    main: dict[str, list[dict]] = {}
    for o in outcomes:
        if o["main"] and o["source"] in STRONG and o["status"] in REPLIED:
            main.setdefault(o["id"], []).append(o)
    for group in main.values():
        if all(o["status"] == "not_mentioned" for o in group):
            findings.append({"type": "unsupported_claim", "sources": [group[0]["origin"]],
                             "question": group[0]["question"], "expected": group[0]["expected"],
                             "silent_sources": [o["source"] for o in group]})
    for source, verdict in (qa.get("same_event") or {}).items():
        if verdict == "no":
            findings.append({"type": "different_event", "sources": ["title" if source == "article" else "text", source]})
    return findings


def top_finding(features: dict[str, float], final_model: dict, findings: list[dict],
                tie_break: str = "") -> dict | None:
    """The finding whose features push the scorer hardest towards FAKE (None if nothing does).

    Several findings of the winning kind are equally responsible for the score: the features count
    them, they do not rank them. Picking the first would score whichever source the pipeline happens
    to visit first, so the tie is broken by a hash of the item id instead.
    """
    import hashlib
    names = final_model["features"]
    push = {}
    for kind, group in FINDING_FEATURES.items():
        total = 0.0
        for name in group:
            if name in names:
                i = names.index(name)
                total += final_model["coef_standardized"][i] * (
                    (features[name] - final_model["scaler_mean"][i]) / (final_model["scaler_scale"][i] or 1.0))
        push[kind] = total
    for kind in sorted(push, key=lambda k: -push[k]):
        if push[kind] <= 0:
            break
        matching = [f for f in findings if f["type"] == kind]
        if matching:
            seed = int(hashlib.sha256(tie_break.encode("utf-8")).hexdigest(), 16) if tie_break else 0
            return {**matching[seed % len(matching)], "push": round(push[kind], 3),
                    "n_of_kind": len(matching)}
    return None
