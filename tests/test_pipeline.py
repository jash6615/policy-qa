"""Run:  python -m unittest tests.test_pipeline -v   (uses a fake LLM, needs ./corpus but no Ollama)"""
import json
import os
import tempfile
import unittest
import re

from policyqa.llm import LLMError
from policyqa.pipeline import (NOT_ESTABLISHED, answer_question, build_resources, dumps_line,
                               interpret_reply, load_questions, quote_match, run, says_not_found, strip_unsupported_pages)
from policyqa.scope import resolve_scope, scoped_search
from policyqa.retrieval import chunk_page

CORPUS = os.environ.get("CORPUS_DIR", "./corpus")


class FakeClient:
    """Stands in for LLMClient. `replies` is a list of dicts or exceptions, used in order."""
    def __init__(self, replies):
        self.replies, self.calls, self.prompts = list(replies), 0, []

    def chat_json(self, system, user, max_tokens=800):
        self.calls += 1
        self.prompts.append(user)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def resources(client):
    return build_resources(CORPUS, client)


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


HITS = [
    {"doc": "A.pdf", "page": 3, "text": "The insurer must decide on a cashless request immediately and within one hour of receiving it."},
    {"doc": "B.pdf", "page": 7, "text": "Room rent is limited to one percent of the sum insured per day for this plan."},
]


class InterpretTests(unittest.TestCase):
    def reply(self, evidence, **extra):
        return {"answerable": True, "answer": "x", "evidence": evidence, **extra}

    def test_citation_comes_from_where_the_quote_is_found(self):
        _, c, ok, flags = interpret_reply(self.reply(["limited to one percent of the sum insured per day"]), HITS)
        self.assertEqual(c, [{"doc": "B.pdf", "page": 7}])        # not the top-ranked passage
        self.assertTrue(ok); self.assertFalse(flags["unverified"])

    def test_small_copying_slips_still_verify(self):
        _, c, _, flags = interpret_reply(self.reply(["must decide cashless request immediately within one hour"]), HITS)
        self.assertEqual(c, [{"doc": "A.pdf", "page": 3}]); self.assertFalse(flags["unverified"])

    def test_invented_quote_is_unverified_and_falls_back_to_best_passage(self):
        _, c, _, flags = interpret_reply(self.reply(["the claim settlement ratio of every insurer is ninety eight percent"]), HITS)
        self.assertEqual(c, [{"doc": "A.pdf", "page": 3}])
        self.assertTrue(flags["unverified"])

    def test_missing_or_tiny_evidence_is_unverified(self):
        self.assertTrue(interpret_reply({"answer": "x"}, HITS)[3]["unverified"])
        self.assertTrue(interpret_reply(self.reply(["one hour"]), HITS)[3]["unverified"])      # under 4 words

    def test_evidence_given_as_plain_string(self):
        _, c, _, flags = interpret_reply(self.reply("Room rent is limited to one percent of the sum insured"), HITS)
        self.assertEqual(c, [{"doc": "B.pdf", "page": 7}]); self.assertFalse(flags["unverified"])

    def test_same_text_in_two_editions_cites_both(self):
        hits = [{"doc": "v2.pdf", "page": 16, "text": "You may choose either Safeguard or Safeguard Plus at a given point in time."},
                {"doc": "v1.pdf", "page": 9, "text": "You may choose either Safeguard or Safeguard Plus at a given point in time."}]
        _, c, _, _ = interpret_reply(self.reply(["choose either Safeguard or Safeguard Plus at a given point in time"]), hits)
        self.assertEqual([x["doc"] for x in c], ["v2.pdf", "v1.pdf"])

    def test_same_page_cited_once_and_capped(self):
        text = "Room rent is limited to one percent of the sum insured per day."
        hits = [{"doc": f"D{i}.pdf", "page": 1, "text": text} for i in range(5)] + [{"doc": "D0.pdf", "page": 1, "text": text}]
        _, c, _, _ = interpret_reply(self.reply([text]), hits)
        self.assertEqual(len(c), 3)                                # MAX_CITATIONS
        self.assertEqual(len({(x["doc"], x["page"]) for x in c}), 3)

    def test_unanswerable_has_no_citations(self):
        _, c, ok, _ = interpret_reply({"answerable": "false", "answer": "cannot be established", "evidence": ["Room rent is limited to one percent"]}, HITS)
        self.assertEqual(c, []); self.assertFalse(ok)

    def test_empty_answer_is_an_error(self):
        with self.assertRaises(ValueError):
            interpret_reply({"answer": "  "}, HITS)

    def test_quote_match_scores(self):
        self.assertEqual(quote_match("totally unrelated words about something else", HITS[0]["text"]), 0.0)
        self.assertGreaterEqual(quote_match("decide on a cashless request immediately", HITS[0]["text"]), 0.99)

class NotFoundAndCaveatTests(unittest.TestCase):
    def test_says_not_found(self):
        yes = ["The document does not specify which insurer has the cheapest premium.",
               "The room rent limit is not explicitly stated in the provided passages. However, it says X.",
               "This question cannot be answered from the provided documents.",
               "There is no information about that."]
        no = ["30 days", "Yes. The policy does not cover dental care.", "An insurer must decide within one hour.",
              "The passages state that the premium is paid yearly."]
        for text in yes:
            self.assertTrue(says_not_found(text), text)
        for text in no:
            self.assertFalse(says_not_found(text), text)

    def test_not_found_answer_loses_its_citation(self):
        reply = {"answerable": True, "answer": "The document does not specify the cheapest insurer.", "evidence": ["Room rent is limited to one percent of the sum insured"]}
        a, c, ok, _ = interpret_reply(reply, HITS)
        self.assertEqual(c, []); self.assertFalse(ok)

    def test_caveat_added_when_policy_date_before_earliest_edition(self):
        fake = FakeClient([{"answerable": True, "answer": "Up to 36 months.", "evidence": []}])
        row, trace = answer_question({"id": "q", "question": "I bought Care Supreme in June 2021. What is the waiting period for pre-existing diseases?"}, resources(fake))
        self.assertTrue(row["answer"].startswith("Up to 36 months."))
        self.assertIn("could not be established", row["answer"])

    def test_caveat_when_no_date_and_two_editions(self):
        fake = FakeClient([{"answerable": True, "answer": "No.", "evidence": []}])
        row, _ = answer_question({"id": "q", "question": "Can I take both Safeguard and Safeguard+ on ReAssure 2.0?"}, resources(fake))
        self.assertIn("all 2 editions", row["answer"])

    def test_no_caveat_when_edition_is_clear(self):
        fake = FakeClient([{"answerable": True, "answer": "Fine.", "evidence": []}])
        row, _ = answer_question({"id": "q", "question": "I bought Care Supreme in June 2023. What is the room rent limit?"}, resources(fake))
        self.assertEqual(row["answer"], "Fine.")

class PageGuardTests(unittest.TestCase):
    def test_sentence_naming_an_uncited_page_is_dropped(self):
        text = "Room rent is 1% per day. This is on page 12. See also page 6."
        self.assertEqual(strip_unsupported_pages(text, {6}), "Room rent is 1% per day. See also page 6.")

    def test_never_returns_empty(self):
        self.assertEqual(strip_unsupported_pages("Stated on page 12.", {6}), "Stated on page 12.")

    def test_answers_without_pages_untouched(self):
        self.assertEqual(strip_unsupported_pages("No. You can pick either one.", set()), "No. You can pick either one.")


class EmptyAnswerRetryTests(unittest.TestCase):
    Q = {"id": "q1", "question": "How long is the free look period?"}

    def test_retries_once_then_succeeds(self):
        fake = FakeClient([{"answerable": True, "answer": "", "evidence": []},
                           {"answerable": True, "answer": "30 days.", "evidence": []}])
        row, trace = answer_question(self.Q, resources(fake))
        self.assertEqual(fake.calls, 2)
        self.assertEqual(row["answer"], "30 days.")
        self.assertIn("empty", fake.prompts[1])

    def test_two_empty_replies_is_an_error_with_raw_reply_in_trace(self):
        fake = FakeClient([{"answer": ""}, {"answer": "  ", "note": "x"}])
        row, trace = answer_question(self.Q, resources(fake))
        self.assertTrue(row.get("error"))
        self.assertEqual(trace["raw_reply"], {"answer": "  ", "note": "x"})


class AmountNoteTests(unittest.TestCase):
    def test_lakh_and_crore_to_rupees(self):
        from policyqa.scope import amount_notes, inr
        self.assertEqual(inr(500000), "5,00,000"); self.assertEqual(inr(15000000), "1,50,00,000"); self.assertEqual(inr(950), "950")
        self.assertIn("Rs 5,00,000", amount_notes("a 5 lakh sum insured")[0])
        self.assertIn("Rs 1,50,00,000", amount_notes("sum insured of 1.5 crore")[0])
        self.assertEqual(amount_notes("no amounts here, only 30 days"), [])

class ChunkTests(unittest.TestCase):
    def test_clauses_are_not_merged(self):
        text = ("15) Approval for Cashless facility:\n"
                "b. Insurer shall decide on the request for cashless authorization immediately\n"
                "but not more than one hour of receipt of request. Necessary systems shall be put\n"
                "in place by the Insurer immediately and not later than 31st July, 2024.\n"
                "16) Final authorization for Discharge from the hospital:\n"
                "a. Insurer shall grant final authorization within three hours of the request.\n")
        chunks = chunk_page(text, min_chars=100)
        self.assertEqual(len(chunks), 2)
        self.assertIn("one hour", chunks[0]); self.assertNotIn("three hours", chunks[0])
        self.assertIn("three hours", chunks[1])

    def test_no_line_is_split_and_no_text_lost(self):
        lines = [f"line number {i} with some words in it to take space up" for i in range(40)]
        chunks = chunk_page("\n".join(lines))
        self.assertTrue(all(len(c) <= 1100 for c in chunks))
        self.assertEqual("\n".join(chunks).split("\n"), lines)

    def test_short_and_empty_text(self):
        self.assertEqual(chunk_page("short page"), ["short page"])
        self.assertEqual(chunk_page(""), [])

class DecisiveTextReachesModelTests(unittest.TestCase):
    """Regression tests: the sentence that settles a question must be in the text sent to the model.
    (Page-level checks are too coarse: an earlier chunking change kept the right page but lost the sentence.)"""
    @classmethod
    def setUpClass(cls):
        cls.res = resources(None)

    def passages(self, question):
        return scoped_search(self.res.retriever, resolve_scope(question, self.res.catalog), question)

    def test_either_safeguard_note_reaches_model_for_both_editions(self):
        hits = self.passages("Can I take both Safeguard and Safeguard+ on my Niva Bupa ReAssure 2.0 policy?")
        for edition in ("_v1_", "_v2_"):
            self.assertTrue(any(edition in h["doc"] and re.search(r"either\s+choose\s+Safeguard\s+or\s+Safeguard\+", h["text"])
                                for h in hits), f"decisive note missing for {edition}")

    def test_one_hour_rule_is_not_mixed_with_three_hour_rule(self):
        hits = self.passages("How quickly does an insurer have to approve or reject a cashless request once the hospital sends it?")
        chunk = next(h for h in hits if re.search(r"not more than one hour", h["text"]))
        self.assertNotIn("three hours", chunk["text"])

    def test_room_rent_table_row_reaches_model(self):
        hits = self.passages("I have Star Health Assure with a 5 lakh sum insured. What kind of hospital room am I allowed?")
        self.assertTrue(any(re.search(r"Up to 1%\s+of\s+Sum\s+Insured", h["text"], re.I) for h in hits))

class SearchTrimTests(unittest.TestCase):
    def test_weak_irdai_passages_dropped_when_product_known(self):
        res = resources(None)
        q = "I have Star Health Assure with a 5 lakh sum insured. What kind of hospital room am I allowed?"
        hits = scoped_search(res.retriever, resolve_scope(q, res.catalog), q)
        self.assertLessEqual(sum(h["doc"].startswith("IRDAI") for h in hits), 2)
        self.assertTrue(hits[0]["doc"].startswith("StarHealth_Assure"))

    def test_irdai_only_question_keeps_all_irdai_hits(self):
        res = resources(None)
        q = "How long is the free look period?"
        hits = scoped_search(res.retriever, resolve_scope(q, res.catalog), q)
        self.assertTrue(len(hits) >= 2 and all(h["doc"].startswith("IRDAI") for h in hits))


class LoadQuestionTests(unittest.TestCase):
    def test_bad_lines_become_errors_and_order_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "q.jsonl")
            write(p, '\ufeff{"id": "q1", "question": "a?"}\r\n\r\nnot json\r\n[1,2]\r\n{"id": "q4"}\r\n{"question": "no id"}\r\n')
            got = load_questions(p)
        self.assertEqual([g["id"] for g in got], ["q1", "line_3", "line_4", "q4", "line_6"])  # blank line skipped, BOM ok
        self.assertNotIn("error", got[0])
        self.assertTrue(all("error" in g for g in got[1:4]))
        self.assertEqual(got[4]["question"], "no id")


class AnswerTests(unittest.TestCase):
    def test_happy_path_with_edition_note_in_prompt(self):
        fake = FakeClient([{"answerable": True, "answer": "Room rent is capped.", "sources": [1]}])
        row, trace = answer_question({"id": "q1", "question": "I bought Care Supreme in June 2023. What is the room rent limit?"}, resources(fake))
        self.assertEqual(fake.calls, 1)
        self.assertIn("CHIHLIP23128V012223", fake.prompts[0])           # v1 edition chosen and told to the model
        self.assertNotIn("CHIHLIP25047V022425", fake.prompts[0])        # v2 text never shown
        self.assertEqual(row["citations"][0]["doc"], trace["passages"][0]["doc"])
        self.assertTrue(row["citations"][0]["doc"].startswith("CareHealth_CareSupreme_policy-wording_v1"))
        self.assertEqual(set(row), {"id", "answer", "citations", "answerable"})

    def test_llm_failure_gives_error_answer_but_keeps_trace(self):
        fake = FakeClient([LLMError("Could not reach Ollama")])
        row, trace = answer_question({"id": "q2", "question": "How long is the free look period?"}, resources(fake))
        self.assertIn("Could not reach Ollama", row["answer"])
        self.assertEqual(row["citations"], [])
        self.assertGreater(len(trace["passages"]), 0)

    def test_no_matching_text_skips_the_model(self):
        fake = FakeClient([])
        row, trace = answer_question({"id": "q3", "question": "zzzqqq xxyyzz"}, resources(fake))
        self.assertEqual(fake.calls, 0)
        self.assertEqual(row["answer"], NOT_ESTABLISHED)
        self.assertEqual(trace["passages"], [])


class RunTests(unittest.TestCase):
    def test_full_run_order_errors_and_unicode(self):
        fake = FakeClient([
            {"answerable": True, "answer": "Limit is ₹5,00,000 \u2028 और अस्पताल", "sources": [1]},
            LLMError("boom"),
            {"answerable": False, "answer": "This cannot be established from the provided documents.", "sources": []},
        ])
        with tempfile.TemporaryDirectory() as d:
            q, a, t = (os.path.join(d, n) for n in ("q.jsonl", "a.jsonl", "t.jsonl"))
            write(q, "\n".join(json.dumps(x, ensure_ascii=False) for x in [
                {"id": "q01", "question": "How long is the free look period?"},
                {"id": "q02", "question": "How quickly must a cashless request be decided?"},
                {"id": "q03", "question": "Which insurer has the best claim settlement ratio?"},
            ]) + "\nthis line is broken\n")
            total, failed = run(CORPUS, q, a, t, fake)
            with open(a, encoding="utf-8") as fa, open(t, encoding="utf-8") as ft:
                raw, raw_t = fa.read(), ft.read()
            answers = [json.loads(l) for l in raw.split("\n") if l]
            traces = [json.loads(l) for l in raw_t.split("\n") if l]
        self.assertEqual((total, failed), (4, 2))
        self.assertEqual([r["id"] for r in answers], ["q01", "q02", "q03", "line_4"])
        self.assertEqual([r["id"] for r in traces], ["q01", "q02", "q03", "line_4"])
        self.assertIn("₹5,00,000", answers[0]["answer"]); self.assertIn("अस्पताल", answers[0]["answer"])
        self.assertEqual(len(raw.splitlines()), 4)                       # U+2028 did not split a line
        self.assertTrue(answers[1]["answer"].startswith("Could not answer"))
        self.assertTrue(answers[3]["answer"].startswith("Could not answer"))
        self.assertEqual(answers[2]["citations"], [])


class DumpsTests(unittest.TestCase):
    def test_line_separators_escaped(self):
        self.assertNotIn("\u2028", dumps_line({"a": "x\u2028y\u2029z"}))


if __name__ == "__main__":
    unittest.main()