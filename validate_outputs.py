"""Checks answers.jsonl and trace.jsonl against the assignment's rules.

  python validate_outputs.py --corpus ./corpus --questions ./questions.jsonl --answers ./answers.jsonl --trace ./trace.jsonl

It checks FORMAT and CITATION INTEGRITY (not whether the answers are right): one line per question in the
same order, real filenames, real page numbers, and that every citation was actually retrieved.
"""
import argparse
import json
import sys
from collections import Counter

from policyqa.loader import load_corpus
from policyqa.pipeline import load_questions


def read_jsonl(path):
    with open(path, "rb") as f:
        raw = f.read()
    problems = []
    if raw.startswith(b"\xef\xbb\xbf"):
        problems.append(f"{path}: starts with a BOM")
    rows = []
    for n, line in enumerate(raw.decode("utf-8").split("\n"), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                problems.append(f"{path} line {n}: invalid JSON ({e.msg})")
    return rows, problems


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for name in ("corpus", "questions", "answers", "trace"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()

    pages = Counter(r["doc"] for r in load_corpus(args.corpus))      # doc -> number of pages
    expected_ids = [e["id"] for e in load_questions(args.questions)]
    answers, problems = read_jsonl(args.answers)
    traces, p2 = read_jsonl(args.trace)
    problems += p2

    if [a.get("id") for a in answers] != expected_ids:
        problems.append(f"answers ids {[a.get('id') for a in answers]} != question ids {expected_ids}")
    if [t.get("id") for t in traces] != expected_ids:
        problems.append("trace ids differ from question ids (or order)")

    failed = 0
    for a, t in zip(answers, traces):
        qid = a.get("id")
        if not isinstance(a.get("answer"), str) or not a["answer"].strip():
            problems.append(f"{qid}: empty or missing answer")
        if not isinstance(a.get("citations"), list):
            problems.append(f"{qid}: citations is not a list"); continue
        failed += bool(a.get("error"))
        retrieved = set()
        for p in t.get("passages", []):
            if not {"doc", "page", "text"} <= set(p):
                problems.append(f"{qid}: trace passage missing doc/page/text")
            retrieved.add((p.get("doc"), p.get("page")))
        for c in a["citations"]:
            doc, page = c.get("doc"), c.get("page")
            if doc not in pages:
                problems.append(f"{qid}: cited document {doc!r} is not in the corpus")
            elif not isinstance(page, int) or not 1 <= page <= pages[doc]:
                problems.append(f"{qid}: cited page {page!r} is outside 1..{pages[doc]} for {doc}")
            elif (doc, page) not in retrieved:
                problems.append(f"{qid}: cited {doc} p{page} is not among the traced passages")
        for p in t.get("passages", []):
            if p.get("doc") not in pages:
                problems.append(f"{qid}: traced document {p.get('doc')!r} is not in the corpus")

    print(f"{len(expected_ids)} question(s) | {len(answers)} answer line(s) | {len(traces)} trace line(s) | "
          f"{failed} error answer(s) | citations: {sum(len(a.get('citations', [])) for a in answers)}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        return 1
    print("PASS: format and citation integrity are fine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
    