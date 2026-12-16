"""v3 calls: questions (text only), one answer call per source, one comparison (text only)."""

from __future__ import annotations

import json
from typing import Any

from panoagent.parsing import extract_json_object
from panoagent_v2.agents import INTEGRITY, EvidenceAgents, StageCache, _fingerprint, p_fake_from_logprobs  # noqa: F401
from panoagent_v2.client import build_content
from panoagent_v2.media import PreparedItem, _budget
from panoagent_v2.prompts import MODALITY_NAMES

from . import prompts

MEDIA = ("image", "audio", "video")
FIELDS = {"number", "person", "organization", "location", "time", "quote", "event"}
MODES = ("masked", "direct")
# what one (question, source) pair can end up as
REPLIED = {"same", "different", "unclear", "not_mentioned"}


def written_parts(item: PreparedItem, max_chars: int = 12000) -> dict[str, str]:
    """Title and article as separate sources (v2 joins them into one text block)."""
    parts = {"title": item.sample.title.strip(), "article": _budget(item.sample.text.strip(), max_chars)}
    return {name: value for name, value in parts.items() if value}


def _text(value: Any, limit: int) -> str:
    return str(value or "").strip()[:limit]


def normalize_questions(data: dict, parts: dict[str, str], max_questions: int) -> dict:
    out = {"main_claim": _text(data.get("main_claim"), 400), "questions": []}
    raw = data.get("questions") if isinstance(data.get("questions"), list) else []
    fallback = next(iter(parts), "")
    for entry in raw:
        if not isinstance(entry, dict) or len(out["questions"]) >= max_questions:
            continue
        question, answer = _text(entry.get("question"), 300), _text(entry.get("answer"), 160)
        if not question or not answer:
            continue
        out["questions"].append({
            "id": f"q{len(out['questions']) + 1}",
            "source": entry.get("source") if entry.get("source") in parts else fallback,
            "main": entry.get("main") is True,
            "field": entry.get("field") if entry.get("field") in FIELDS else "event",
            "question": question,
            "answer": answer,
        })
    return out


def normalize_answer(data: dict, question_ids: list[str], mode: str, with_integrity: bool) -> dict:
    allowed = {"answered", "not_mentioned"} if mode == "masked" else {"supported", "contradicted", "not_mentioned"}
    out: dict[str, Any] = {"main_content": _text(data.get("main_content"), 500), "answers": {}}
    if with_integrity:
        out["integrity"] = data.get("integrity") if data.get("integrity") in INTEGRITY else "uncertain"
        out["cues"] = [_text(x, 200) for x in data.get("cues")][:3] if isinstance(data.get("cues"), list) else []
    replies = {}
    for entry in data.get("answers") if isinstance(data.get("answers"), list) else []:
        if isinstance(entry, dict) and entry.get("id") in question_ids:
            replies[entry["id"]] = entry
    for qid in question_ids:
        entry = replies.get(qid) or {}
        status = entry.get("status") if entry.get("status") in allowed else "no_reply"
        answer = _text(entry.get("answer"), 200)
        if status == "answered" and not answer:
            status = "no_reply"  # claims an answer but gives none: never counted as evidence
        out["answers"][qid] = {"status": status, "answer": answer, "evidence": _text(entry.get("evidence"), 300)}
    return out


def normalize_compare(data: dict, pairs: list[tuple[str, str]], sources: list[str]) -> dict:
    verdicts = {pair: "unclear" for pair in pairs}
    for entry in data.get("verdicts") if isinstance(data.get("verdicts"), list) else []:
        if isinstance(entry, dict):
            key = (entry.get("id"), entry.get("source"))
            if key in verdicts and entry.get("verdict") in {"same", "different", "unclear"}:
                verdicts[key] = entry["verdict"]
    same_event = {source: "unclear" for source in sources}
    for entry in data.get("same_event") if isinstance(data.get("same_event"), list) else []:
        if isinstance(entry, dict) and entry.get("source") in same_event and entry.get("verdict") in {"yes", "no", "unclear"}:
            same_event[entry["source"]] = entry["verdict"]
    return {"verdicts": [{"id": q, "source": s, "verdict": v} for (q, s), v in verdicts.items()],
            "same_event": same_event}


class QAAgents(EvidenceAgents):
    """Adds the v3 calls to the v2 agents; `single_call` is inherited unchanged."""

    def __init__(self, client, cache: StageCache, mode: str = "masked", max_questions: int = 6,
                 max_tokens: int = 900):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        super().__init__(client, cache, max_tokens)
        self.mode = mode
        self.max_questions = max_questions

    def _call(self, item: PreparedItem, stage: str, system: str, user: str, media: tuple[str, ...],
              text_blocks: list[tuple[str, str]], max_tokens: int | None = None) -> dict:
        max_tokens = max_tokens or self.max_tokens
        extra = {"json": True, "max_tokens": max_tokens, "text_blocks": text_blocks}
        fingerprint = _fingerprint(self.client.model_id, system, user, item, media, extra)
        cached = self.cache.load(item.sample.id, stage, fingerprint)
        if cached is not None and not cached.get("error"):
            cached["cached"] = True
            return cached
        sections = [(f"{MODALITY_NAMES[name].upper()}:", item.attachments[name]) for name in media]
        record: dict[str, Any] = {"stage": stage, "fingerprint": fingerprint, "modalities": list(media)}
        try:
            result = self.client.chat(system, build_content(user, sections, text_blocks), max_tokens, json_mode=True)
            record.update({"raw": result.text, "usage": result.usage, "model": result.model,
                           "request_id": result.request_id, "latency_seconds": result.latency_seconds,
                           "error": None, "data": extract_json_object(result.text)})
        except Exception as exc:  # noqa: BLE001 - recorded; features treat it as missing
            record["error"] = f"{type(exc).__name__}: {exc}"[:800]
        self.cache.save(item.sample.id, stage, record)
        record["cached"] = False
        return record

    # -- step 2 ---------------------------------------------------------------------------------
    def questions(self, item: PreparedItem) -> dict:
        parts = written_parts(item)
        user = prompts.QUESTION_USER.format(
            max_questions=self.max_questions,
            style_rule=prompts.MASKED_RULE if self.mode == "masked" else prompts.DIRECT_RULE)
        blocks = [(f"[{name.upper()}]", value) for name, value in parts.items()]
        record = self._call(item, f"v3_questions_{self.mode}", prompts.QUESTION_SYSTEM, user, (), blocks)
        if not record.get("error"):
            record["result"] = normalize_questions(record.get("data") or {}, parts, self.max_questions)
        return record

    # -- step 3 ---------------------------------------------------------------------------------
    def answer(self, item: PreparedItem, source: str, questions: list[dict]) -> dict:
        """`source` answers alone. It sees the questions, never the withheld answers or the other sources."""
        listing = "\n".join(f"{q['id']}: {q['question']}" for q in questions) or "(no questions)"
        is_media = source in MEDIA
        user = prompts.ANSWER_USER.format(
            source_name=prompts.SOURCE_NAMES[source],
            integrity_block=prompts.INTEGRITY_BLOCK if is_media else "",
            status_rule=prompts.MASKED_STATUS if self.mode == "masked" else prompts.DIRECT_STATUS,
            questions=listing)
        media = (source,) if is_media else ()
        blocks = [] if is_media else [("[ARTICLE]", written_parts(item)["article"])]
        record = self._call(item, f"v3_answer_{self.mode}_{source}", prompts.ANSWER_SYSTEM, user, media, blocks)
        record["source"] = source
        if not record.get("error"):
            record["result"] = normalize_answer(record.get("data") or {}, [q["id"] for q in questions],
                                                self.mode, with_integrity=is_media)
        return record

    # -- step 4 ---------------------------------------------------------------------------------
    def compare(self, item: PreparedItem, main_claim: str, questions: list[dict], answers: dict[str, dict]) -> dict:
        by_id = {q["id"]: q for q in questions}
        entries, contents = [], []
        for source, record in answers.items():
            result = record.get("result")
            if not result:
                continue
            if result["main_content"]:
                contents.append({"source": source, "content": result["main_content"]})
            for qid, reply in result["answers"].items():
                if reply["status"] == "answered":
                    entries.append({"id": qid, "source": source, "question": by_id[qid]["question"],
                                    "written_fact": by_id[qid]["answer"], "reply": reply["answer"]})
        if not entries and not (contents and main_claim):
            return {"stage": "v3_compare", "skipped": True, "error": None,
                    "result": {"verdicts": [], "same_event": {}}}
        user = prompts.COMPARE_USER.format(
            main_claim=main_claim or "(not available)",
            contents=json.dumps(contents, ensure_ascii=False, indent=1) if contents else "(none)",
            answers=json.dumps(entries, ensure_ascii=False, indent=1) if entries else "(none)")
        record = self._call(item, f"v3_compare_{self.mode}", prompts.COMPARE_SYSTEM, user, (), [])
        if not record.get("error"):
            record["result"] = normalize_compare(record.get("data") or {},
                                                 [(e["id"], e["source"]) for e in entries],
                                                 [c["source"] for c in contents])
        return record

    # -- whole item -----------------------------------------------------------------------------
    def answering_sources(self, item: PreparedItem, questions: list[dict]) -> list[str]:
        sources = [name for name in MEDIA if name in item.modalities]
        parts = written_parts(item)
        # the article can only be asked about facts taken from the title: it must not grade itself
        if "article" in parts and any(q["source"] == "title" for q in questions):
            sources.append("article")
        return sources

    def run(self, item: PreparedItem) -> dict:
        """All v3 calls for one item. Items with nothing to cross-check get an empty record."""
        out: dict[str, Any] = {"mode": self.mode, "questions": None, "answers": {}, "compare": None,
                               "main_claim": "", "outcomes": [], "same_event": {}}
        parts = written_parts(item)
        has_media = any(name in item.modalities for name in MEDIA)
        if not parts or not (has_media or len(parts) == 2):
            if has_media:  # media but no written part: integrity only
                for source in (name for name in MEDIA if name in item.modalities):
                    out["answers"][source] = self.answer(item, source, [])
            return out
        out["questions"] = self.questions(item)
        qset = (out["questions"].get("result") or {"main_claim": "", "questions": []})
        questions = qset["questions"]
        out["main_claim"] = qset["main_claim"]
        for source in self.answering_sources(item, questions):
            asked = [q for q in questions if q["source"] == "title"] if source == "article" else questions
            out["answers"][source] = self.answer(item, source, asked)
        out["compare"] = self.compare(item, qset["main_claim"], questions, out["answers"])
        compared = out["compare"].get("result") or {"verdicts": [], "same_event": {}}
        out["same_event"] = compared["same_event"]
        verdict = {(v["id"], v["source"]): v["verdict"] for v in compared["verdicts"]}
        direct = {"supported": "same", "contradicted": "different"}
        by_id = {q["id"]: q for q in questions}
        for source, record in out["answers"].items():
            for qid, reply in ((record.get("result") or {}).get("answers") or {}).items():
                status = reply["status"]
                if status == "answered":
                    status = verdict.get((qid, source), "unclear")
                status = direct.get(status, status)
                q = by_id[qid]
                out["outcomes"].append({
                    "id": qid, "origin": q["source"], "main": q["main"], "field": q["field"],
                    "question": q["question"], "expected": q["answer"], "source": source,
                    "status": status, "found": reply["answer"], "evidence": reply["evidence"]})
        return out

    # -- baseline with a matched number of calls --------------------------------------------------
    def repeated_single(self, item: PreparedItem, count: int) -> list[dict]:
        """`count` extra single calls on the same inputs, each with a fixed paraphrase of the v2 prompt."""
        records = []
        for index in range(min(count, len(prompts.SINGLE_PARAPHRASES))):
            user = prompts.SINGLE_PARAPHRASES[index].format(modalities="+".join(item.modalities))
            record = self._run(item, f"single_repeat_{index}", prompts.SINGLE_SYSTEM, user, item.modalities,
                               None, json_mode=False, logprobs=True, max_tokens=4)
            if not record.get("error"):
                record["p_fake"] = p_fake_from_logprobs(record.get("top_logprobs") or [], record.get("raw", ""))
            records.append(record)
        return records
