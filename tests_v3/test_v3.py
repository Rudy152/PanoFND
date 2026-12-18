from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from panoagent.schemas import NewsSample
from panoagent_v2.agents import StageCache
from panoagent_v2.client import ChatResult
from panoagent_v2.media import Attachment, PreparedItem
import panoagent_v2.prompts as v2_prompts
from panoagent_v3 import prompts
from panoagent_v3.agents import QAAgents, normalize_answer
from panoagent_v3.cli import (V3, build_parser, command_extract, command_pilot, holdout_ids, load_blocks,
                              refuse_holdout, score_rows, truth_sources)
from panoagent_v3.features import ALL_FEATURES, V3_FEATURES, build_features, localise, top_finding

TITLE = "Storm closes the harbour bridge"
ARTICLE = "Officials said the bridge closed on Sunday after the storm. About 4,744 homes lost power."


def sample(**kw) -> NewsSample:
    base = dict(id="9001", modalities=("text", "audio"), title=TITLE, text=ARTICLE, image_paths=(),
                video_paths=(), audio_paths=(), label="fake", source="https://x.test/a",
                publish_time="2025/01/01", description="LEAK description")
    base.update(kw)
    return NewsSample(**base)


def flat(content: list[dict]) -> str:
    return "\n".join(c["text"] for c in content if c["type"] == "text")


class FakeClient:
    """Answers by prompt type and records everything each call was shown."""

    model_id = "fake-model"

    def __init__(self, questions, answers, compare=None, integrity=None):
        self.questions, self.answers, self.compare = questions, answers, compare or {}
        self.integrity = integrity or {}
        self.seen: list[tuple[str, str]] = []

    def chat(self, system, content, max_tokens, json_mode=False, logprobs=False):
        text = flat(content)
        if system == prompts.QUESTION_SYSTEM:
            kind, reply = "questions", self.questions
        elif system == prompts.ANSWER_SYSTEM:
            source = next(s for s, name in prompts.SOURCE_NAMES.items() if f"({name})" in text)
            kind, reply = f"answer_{source}", self.answers[source]
        elif system == prompts.COMPARE_SYSTEM:
            kind, reply = "compare", self.compare
        elif system == v2_prompts.UNI_SYSTEM:
            source = next(s for s, name in v2_prompts.MODALITY_NAMES.items() if f"({name})" in text)
            kind = f"integrity_{source}"
            reply = self.integrity.get(source) or {"integrity": "intact", "internal_consistency": "consistent",
                                                   "cues": [], "summary": ""}
        else:
            self.seen.append(("single", text))
            return ChatResult(text="FALSE", first_token_logprobs=[
                {"token": "FALSE", "logprob": float(np.log(0.7))}, {"token": "TRUE", "logprob": float(np.log(0.3))}])
        self.seen.append((kind, text))
        return ChatResult(text=json.dumps(reply))

    def shown(self, kind: str) -> str:
        return next(text for k, text in self.seen if k == kind)


QUESTIONS = {"main_claim": "A storm closed the harbour bridge.", "questions": [
    {"id": "a", "source": "title", "main": True, "field": "event", "question": "What did the storm close?",
     "answer": "the harbour bridge"},
    {"id": "b", "source": "article", "main": False, "field": "time",
     "question": "On which day did the bridge close?", "answer": "Sunday"},
    {"id": "c", "source": "article", "main": False, "field": "number",
     "question": "How many homes lost power?", "answer": "4,744"},
]}


class V3Tests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.audio = Path(self.dir.name) / "a.mp3"
        self.audio.write_bytes(b"not really audio")

    def item(self, **kw) -> PreparedItem:
        s = sample(**kw)
        text = "\n".join(p for p in (f"TITLE: {s.title}" if s.title else "", f"ARTICLE: {s.text}" if s.text else "") if p)
        attachments = {"audio": [Attachment("[NEWS AUDIO PART 1/1]", "audio", self.audio, "digest")]} \
            if "audio" in s.modalities else {}
        mods = tuple(m for m in ("text", "audio") if (m == "text" and text) or m in attachments)
        return PreparedItem(s, text, mods, attachments)

    def agents(self, client, mode="masked") -> QAAgents:
        return QAAgents(client, StageCache(Path(self.dir.name) / "cache"), mode=mode)

    def audio_reply(self, **statuses):
        default = {"q1": ("answered", "the harbour bridge", "'the harbour bridge is shut'"),
                   "q2": ("answered", "Saturday", "'closed on Saturday'"), "q3": ("not_mentioned", "", "")}
        default.update(statuses)
        return {"main_content": "A storm shut a harbour bridge.",
                "answers": [{"id": k, "status": s, "answer": a, "evidence": e} for k, (s, a, e) in default.items()]}

    def run_item(self, audio=None, compare=None, mode="masked", integrity=None, **kw):
        article = {"main_content": "A bridge closed after a storm.",
                   "answers": [{"id": "q1", "status": "answered", "answer": "the harbour bridge", "evidence": "x"}]}
        compare = compare or {
            "verdicts": [{"id": "q1", "source": "audio", "verdict": "same"},
                         {"id": "q2", "source": "audio", "verdict": "different"},
                         {"id": "q1", "source": "article", "verdict": "same"}],
            "same_event": [{"source": "audio", "verdict": "yes"}, {"source": "article", "verdict": "yes"}]}
        client = FakeClient(QUESTIONS, {"audio": audio or self.audio_reply(), "article": article}, compare,
                            integrity)
        agents = self.agents(client, mode)
        item = self.item(**kw)
        return client, agents, item, agents.run(item)

    # -- blindness: the point of the design ------------------------------------------------------
    def test_answering_source_never_sees_the_withheld_answers_or_the_text(self):
        client, _, _, _ = self.run_item()
        shown = client.shown("answer_audio")
        self.assertIn("On which day did the bridge close?", shown)
        for hidden in ("Sunday", "4,744", TITLE, ARTICLE, "LEAK"):
            self.assertNotIn(hidden, shown)

    def test_article_answers_only_title_questions_and_never_sees_the_title(self):
        client, _, _, qa = self.run_item()
        shown = client.shown("answer_article")
        self.assertIn("What did the storm close?", shown)
        self.assertNotIn("On which day", shown)
        self.assertNotIn(TITLE, shown)
        self.assertEqual({o["id"] for o in qa["outcomes"] if o["source"] == "article"}, {"q1"})

    def test_question_writer_sees_no_media_and_compare_sees_only_statements(self):
        client, _, _, _ = self.run_item()
        self.assertNotIn("[NEWS AUDIO", client.shown("questions"))
        self.assertIn("Saturday", client.shown("compare"))
        self.assertNotIn(ARTICLE, client.shown("compare"))

    # -- outcomes, features, localisation ---------------------------------------------------------
    def test_integrity_is_a_separate_call_that_sees_nothing_from_the_text(self):
        client, _, _, qa = self.run_item()
        shown = client.shown("integrity_audio")
        self.assertNotIn("What did the storm close?", shown)  # no question derived from the written parts
        for hidden in (TITLE, ARTICLE, "Sunday", "LEAK"):
            self.assertNotIn(hidden, shown)
        self.assertIn("audio", qa["integrity"])
        self.assertNotIn("integrity", (qa["answers"]["audio"].get("result") or {}))

    def test_contradiction_becomes_a_feature_and_a_pair_finding(self):
        _, agents, item, qa = self.run_item()
        status = {(o["id"], o["source"]): o["status"] for o in qa["outcomes"]}
        self.assertEqual(status[("q2", "audio")], "different")
        self.assertEqual(status[("q3", "audio")], "not_mentioned")
        f = build_features(item.modalities, agents.single_call(item), qa)
        self.assertEqual(set(f), set(ALL_FEATURES))
        self.assertEqual((f["n_contradiction"], f["any_contradiction"], f["n_confirmed"]), (1.0, 1.0, 2.0))
        self.assertEqual(f["frac_main_unsupported"], 0.0)  # a silent detail is not evidence
        self.assertAlmostEqual(f["single_p_fake"], 0.7)
        finding = next(x for x in localise(qa) if x["type"] == "contradiction")
        self.assertEqual(finding["sources"], ["article", "audio"])  # a pair: it does not say which side is false
        self.assertEqual((finding["expected"], finding["found"]), ("Sunday", "Saturday"))

    def test_main_claim_counts_as_unsupported_only_when_every_strong_source_is_silent(self):
        silent = self.audio_reply(q1=("not_mentioned", "", ""))
        _, _, item, qa = self.run_item(audio=silent)  # the article still supports the title
        self.assertEqual(build_features(item.modalities, None, qa)["frac_main_unsupported"], 0.0)
        _, _, item, qa = self.run_item(audio=silent, text="")  # title + audio only, audio silent
        self.assertEqual(build_features(item.modalities, None, qa)["frac_main_unsupported"], 1.0)
        self.assertEqual(next(x for x in localise(qa) if x["type"] == "unsupported_claim")["sources"], ["title"])

    def test_forged_source_and_event_mismatch(self):
        compare = {"verdicts": [], "same_event": [{"source": "audio", "verdict": "no"}]}
        _, _, item, qa = self.run_item(compare=compare, text="",
                                       integrity={"audio": {"integrity": "manipulated", "cues": ["robotic voice"]}})
        f = build_features(item.modalities, None, qa)
        self.assertEqual((f["any_manipulated"], f["frac_event_mismatch"]), (1.0, 1.0))
        kinds = {x["type"]: x["sources"] for x in localise(qa)}
        self.assertEqual(kinds["forged_source"], ["audio"])
        self.assertEqual(kinds["different_event"], ["text", "audio"])

    def test_an_answer_without_content_is_never_evidence(self):
        out = normalize_answer({"answers": [{"id": "q1", "status": "answered", "answer": ""},
                                            {"id": "q2", "status": "probably"}]}, ["q1", "q2", "q3"], "masked")
        self.assertEqual([out["answers"][q]["status"] for q in ("q1", "q2", "q3")], ["no_reply"] * 3)

    def test_a_cut_off_reply_is_a_failed_call_not_an_answer(self):
        """A truncated JSON can still hold a complete inner object; it must never pass as a result."""
        class Cut(FakeClient):
            def chat(self, system, content, max_tokens, json_mode=False, logprobs=False):
                if system == prompts.ANSWER_SYSTEM:
                    self.seen.append(("answer", ""))
                    # outer object cut off, but the inner one parses: the trap this guard exists for
                    return ChatResult(text='{"main_content": "x", "answers": [{"id": "q1", "status": "answered",'
                                           ' "answer": "a bridge", "evidence": "e"}')
                return super().chat(system, content, max_tokens, json_mode, logprobs)

        client = Cut(QUESTIONS, {}, {"verdicts": [], "same_event": []})
        agents = self.agents(client)
        item = self.item()
        qa = agents.run(item)
        record = qa["answers"]["audio"]
        self.assertIsNone(record.get("result"))
        self.assertIn("cut off", record["error"])
        # both answering sources used the same cut-off reply, and both count as failures
        self.assertEqual(build_features(item.modalities, None, qa)["failed_calls"], 2.0)
        agents.run(item)  # a failed call is not cached: it is attempted again
        self.assertEqual(sum(1 for k, _ in client.seen if k == "answer"), 4)

    def test_direct_mode_maps_supported_and_contradicted(self):
        audio = self.audio_reply(q1=("supported", "", "x"), q2=("contradicted", "Saturday", "x"))
        _, _, _, qa = self.run_item(audio=audio, mode="direct", text="",
                                    compare={"verdicts": [], "same_event": []})
        status = {o["id"]: o["status"] for o in qa["outcomes"]}
        self.assertEqual((status["q1"], status["q2"], status["q3"]), ("same", "different", "not_mentioned"))

    def test_items_with_nothing_to_cross_check_make_no_qa_calls(self):
        client = FakeClient(QUESTIONS, {})
        qa = self.agents(client).run(self.item(modalities=("text",), title=""))
        self.assertEqual((client.seen, qa["outcomes"]), ([], []))
        f = build_features(("text",), {"p_fake": 0.2}, qa)
        self.assertEqual((f["has_qa"], f["single_p_fake"], f["single_mean_p_fake"]), (0.0, 0.2, 0.2))

    def test_a_question_with_no_usable_origin_is_dropped_so_the_article_never_grades_itself(self):
        questions = {"main_claim": "c", "questions": [
            {"id": "a", "source": "Article", "main": False, "field": "time", "question": "Which day?",
             "answer": "Sunday"},
            {"id": "b", "source": "headline", "main": False, "field": "event", "question": "What closed?",
             "answer": "a bridge"},
            {"id": "c", "source": "", "main": False, "field": "event", "question": "Where?", "answer": "here"}]}
        client = FakeClient(questions, {"audio": self.audio_reply(), "article": {"main_content": "", "answers": []}},
                            {"verdicts": [], "same_event": []})
        agents = self.agents(client)
        qa = agents.run(self.item())
        asked = (qa["questions"]["result"] or {})["questions"]
        self.assertEqual([(q["source"], q["main"]) for q in asked], [("article", False), ("title", True)])
        self.assertNotIn("Which day?", client.shown("answer_article"))  # only the title question reaches it

    def test_repeated_single_uses_distinct_fixed_prompts_and_never_touches_v3_features(self):
        client = FakeClient(QUESTIONS, {})
        agents, item = self.agents(client), self.item()
        repeats = agents.repeated_single(item, 4)
        self.assertEqual(len({text for _, text in client.seen}), 4)
        f = build_features(item.modalities, {"p_fake": 0.1}, {}, repeats)
        self.assertAlmostEqual(f["single_mean_p_fake"], (0.1 + 4 * 0.7) / 5)
        self.assertEqual(agents.repeated_single(item, 0), [])
        # a baseline call that fails must not change any feature the v3 systems use
        broken = [{"error": "boom"}] * 3
        base = build_features(item.modalities, {"p_fake": 0.1}, {})
        with_broken = build_features(item.modalities, {"p_fake": 0.1}, {}, broken)
        self.assertEqual(with_broken["failed_calls"], base["failed_calls"])
        self.assertEqual({k: v for k, v in with_broken.items() if k != "single_mean_p_fake"},
                         {k: v for k, v in base.items() if k != "single_mean_p_fake"})

    def test_prompts_have_no_prefilled_values_or_sample_patches(self):
        text = "".join(v for k, v in vars(prompts).items() if k.isupper() and isinstance(v, str))
        for forbidden in ("192%", "199%", "Sunday", "Saturday", "Mars", "blackout", "Diddy", "Id zero"):
            self.assertNotIn(forbidden, text)

    # -- scoring ------------------------------------------------------------------------------
    def rows(self):
        rng = np.random.default_rng(0)
        rows, groups = [], []
        for k in range(60):  # block 1201 (text+video, text edited, paired real = id - 150)
            for gold, number in (("FAKE", 1201 + k), ("REAL", 1051 + k)):
                f = {name: 0.0 for name in ALL_FEATURES}
                f["single_p_fake"] = f["single_mean_p_fake"] = float(rng.uniform(0.3, 0.6))
                caught = gold == "FAKE" and k % 4 != 0
                f["n_contradiction"] = f["any_contradiction"] = float(caught)
                findings = [{"type": "contradiction", "sources": ["article", "video"]}] if caught else []
                rows.append({"id": f"{number:04d}", "gold": gold, "modality_key": "text+video", "features": f,
                             "findings": findings, "n_calls": 4})
                groups.append(f"g{k}")
        return rows, groups

    def test_score_rows_reports_blocks_and_leaves_text_edits_out_of_localisation(self):
        rows, groups = self.rows()
        report = score_rows(rows, groups, load_blocks())["report"]
        v3, single = (report["systems"][n]["overall"]["balanced_accuracy"] for n in (V3, "single call"))
        self.assertGreater(v3, single + 0.15)
        block = next(k for k in report["by_block"] if k.startswith("1201"))
        self.assertEqual(report["by_block"][block][V3]["fake"]["n"], 60)
        self.assertEqual(report["by_block"][block][V3]["paired_real"]["n"], 60)
        # 1201 edits the text: a finding always names a written part, so it is not scored for localisation
        self.assertNotIn(block, report["localisation"])
        self.assertNotIn("has_text", report["final_model"]["features"])
        with_mod = score_rows(rows, groups, load_blocks(), with_modality=True)["report"]
        self.assertIn("has_text", with_mod["final_model"]["features"])

    def test_localisation_scores_media_blocks_and_only_counts_the_right_source(self):
        blocks = load_blocks()
        rows, groups = [], []
        for k in range(35):  # block 1426-1500: image+text with the image replaced; paired real = id - 150
            for gold, number, kind in (("FAKE", 1426 + k, "image"), ("FAKE", 1461 + k, "text"), ("REAL", 1276 + k, None)):
                f = {name: 0.0 for name in ALL_FEATURES}
                f["single_p_fake"] = f["single_mean_p_fake"] = 0.9 if gold == "FAKE" else 0.1
                findings = []
                if kind:
                    f["any_manipulated"] = 1.0
                    findings = [{"type": "forged_source", "sources": [kind]}]
                rows.append({"id": f"{number:04d}", "gold": gold, "modality_key": "image+text", "features": f,
                             "findings": findings, "n_calls": 4})
                groups.append(f"g{k}")
        report = score_rows(rows, groups, blocks)["report"]
        loc = report["localisation"][next(k for k in report["localisation"] if k.startswith("1426"))]
        self.assertEqual(loc["fake"], 70)
        self.assertEqual(loc["located"], 35)  # the 35 pointing at "text" are detected but not located

    def test_top_finding_does_not_favour_whichever_source_comes_first(self):
        model = {"features": list(V3_FEATURES), "coef_standardized": [0.0] * len(V3_FEATURES),
                 "scaler_mean": [0.0] * len(V3_FEATURES), "scaler_scale": [1.0] * len(V3_FEATURES)}
        model["coef_standardized"][V3_FEATURES.index("any_contradiction")] = 2.0
        f = {name: 0.0 for name in ALL_FEATURES}
        f["any_contradiction"] = f["n_contradiction"] = 1.0
        findings = [{"type": "contradiction", "sources": ["article", "image"]},
                    {"type": "contradiction", "sources": ["article", "audio"]}]
        picked = [top_finding(f, model, findings, f"{n:04d}")["sources"][1] for n in range(200)]
        self.assertGreater(min(picked.count("image"), picked.count("audio")), 60)
        self.assertEqual(top_finding(f, model, findings, "0001")["n_of_kind"], 2)

    def test_holdout_is_refused_by_ids_not_by_file_name(self):
        ids = sorted(holdout_ids())
        self.assertEqual(len(ids), 765)
        root = Path(__file__).resolve().parents[1]
        tuning = json.loads((root / "splits" / "half_eval_seed42.json").read_text(encoding="utf-8"))
        clean = [str(i) for i in tuning["partitions"]["train"][:2]]
        with self.assertRaises(SystemExit) as caught:
            refuse_holdout(clean + [ids[0]], "extract")
        self.assertIn("final holdout", str(caught.exception))
        refuse_holdout(clean, "extract")  # clean ids pass
        # train is clean; "test" in that same file contains all 765 holdout ids under another file name
        refuse_holdout([str(i) for i in tuning["partitions"]["train"]], "extract")
        others = {str(i) for i in tuning["partitions"]["test"]}
        self.assertTrue(set(ids) <= others)
        with self.assertRaises(SystemExit):
            refuse_holdout(sorted(others), "extract")

    def test_top_finding_needs_a_feature_that_pushes_towards_fake(self):
        model = {"features": list(V3_FEATURES), "coef_standardized": [0.0] * len(V3_FEATURES),
                 "scaler_mean": [0.0] * len(V3_FEATURES), "scaler_scale": [1.0] * len(V3_FEATURES)}
        f = {name: 0.0 for name in ALL_FEATURES}
        findings = [{"type": "forged_source", "sources": ["audio"]}]
        self.assertIsNone(top_finding(f, model, findings))
        model["coef_standardized"][V3_FEATURES.index("any_manipulated")] = 2.0
        f["any_manipulated"] = 1.0
        self.assertEqual(top_finding(f, model, findings)["sources"], ["audio"])

    def test_blocks_and_guards(self):
        blocks = load_blocks()
        self.assertEqual(len(blocks), 17)
        self.assertEqual(sum(b["end"] - b["start"] + 1 for b in blocks), 1275)
        self.assertEqual(truth_sources(next(b for b in blocks if b["start"] == 1426)), {"image"})
        for start in (1576, 976):  # a text edit and a standalone item: neither is scored for localisation
            self.assertEqual(truth_sources(next(b for b in blocks if b["start"] == start)), set())
        parser = build_parser()
        root = Path(__file__).resolve().parents[1]
        for split, partition in ((root / "splits" / "final_holdout_clean_765_20261031.json", "test"),
                                 (root / "splits" / "half_eval_seed42.json", "test")):  # same ids, other name
            with self.assertRaises(SystemExit):
                command_extract(parser.parse_args(["extract", "--dataset", "x", "--split", str(split),
                                                   "--partition", partition, "--output", "o"]))
            with self.assertRaises(SystemExit):
                command_pilot(parser.parse_args(["pilot", "--split", str(split), "--partition", partition,
                                                 "--fake-blocks", "1201", "--output", "o"]))

    def test_pilot_stays_inside_the_tuning_split(self):
        out = Path(self.dir.name) / "pilot.json"
        root = Path(__file__).resolve().parents[1]
        split = root / "splits" / "half_eval_seed42.json"
        command_pilot(build_parser().parse_args(["pilot", "--split", str(split), "--partition", "train",
                                                 "--fake-blocks", "1201", "1576", "--other-reals", "20",
                                                 "--output", str(out)]))
        payload = json.loads(out.read_text(encoding="utf-8"))
        allowed = set(json.loads(split.read_text(encoding="utf-8"))["partitions"]["train"])
        holdout = json.loads((root / "splits" / "final_holdout_clean_765_20261031.json").read_text(encoding="utf-8"))
        ids = set(payload["partitions"]["pilot"])
        self.assertTrue(ids <= {str(i) for i in allowed})
        self.assertFalse(ids & {str(i) for parts in holdout["partitions"].values() for i in parts})
        self.assertEqual(len(ids), sum(payload["counts"].values()))


if __name__ == "__main__":
    unittest.main()
