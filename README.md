# Policy Q&A assistant

Answers health-insurance policy questions using only the supplied PDFs, with document and page citations and a trace of the passages used.

**Run** (Python 3.12, Windows; no `.python-version` needed):

```
pip install -r requirements.txt
$env:LLM_BASE_URL = "http://localhost:11434"; $env:LLM_MODEL = "<gemma model>"
python run.py --corpus ./corpus --questions ./questions.jsonl --out ./answers.jsonl --trace ./trace.jsonl
```

Everything is built from `--corpus` on every run (about 1 s, no cache files). `pypdf` and `cryptography` are only used if a text file is missing (two Care Health PDFs are encrypted). Tests: `python -m unittest discover -s tests -t .` (needs the corpus in `./corpus`).

**Models:** built and tested with `gemma3:1b` and `gemma3:4b` through Ollama, on a CPU-only laptop.

**Main choices and why**
- **Rules in code, not in the LLM.** The UIN gives version and filing year; the edition in use is the latest one whose filing year had started by the purchase/renewal date. IRDAI effective dates (Regulations 1 Apr 2024, Master Circular 29 May 2024) plus the first renewal after them decide whether a regulation overrides the wording. Small models get these wrong, and code can be unit-tested. Questions are taken as asked on 1 Dec 2026.
- **Simple retrieval.** The supplied text files (page numbers checked against all 10 PDFs; PDF parsing as fallback), clause-aware chunks of up to 1000 characters, plain BM25. Search is limited to the customer's edition plus at most 2 IRDAI passages. Fast on CPU and easy to explain.
- **Citations are built by code.** The model must copy supporting quotes; we cite only retrieved passages that really contain them, so it cannot invent a file or page. "Not found" answers carry no citation. A failed question gets an answer saying what went wrong, and order is preserved.
- **Assumptions:** an edition starts on 1 April of its filing year; policies renew yearly; numeric dates are day-first; a date before the earliest edition adds a caveat to the answer.

**Results, honestly.** On the 6 practice questions (also used while developing, so not an unbiased estimate): `gemma3:4b` got 4 right, 1 partly right (found 1% of sum insured for room rent but did not compute Rs 5,000) and 1 wrong (said "Yes" to taking both Safeguard and Safeguard+ even while quoting "either ... or"). `gemma3:1b` got 2 right. Small models misread flattened tables and "either/or" wording.

**Model calls and time.** Usually 1 call per question (2 to 3 if the reply is invalid JSON or empty, 0 if nothing is retrieved). On my laptop: roughly 10-30 s per question with 1b and 25-110 s with 4b.

**With more time:** table-aware PDF extraction (rate tables come out flattened); hybrid or embedding retrieval (word matching misses "both" vs "either"); LLM-assisted product and date extraction; a second verification pass; "not found" detection beyond English; testing on a larger question set.

**Time spent:** about 4.5 hours.