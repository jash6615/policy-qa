"""Policy Q&A assistant.

  python run.py --corpus ./corpus --questions ./questions.jsonl --out ./answers.jsonl --trace ./trace.jsonl

Model settings come from the environment:  LLM_BASE_URL (default http://localhost:11434) and LLM_MODEL.
"""
import argparse
import sys

from policyqa.llm import LLMClient, LLMConfig, LLMError
from policyqa.pipeline import run


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")        # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description="Answer health-insurance policy questions with citations.")
    parser.add_argument("--corpus", required=True, help="folder containing pdf/ (and optionally text/)")
    parser.add_argument("--questions", required=True, help="questions JSONL file")
    parser.add_argument("--out", required=True, help="answers JSONL file to write")
    parser.add_argument("--trace", required=True, help="trace JSONL file to write")
    args = parser.parse_args()

    try:
        client = LLMClient(LLMConfig.from_env())
        print(f"Model: {client.config.model} at {client.config.base_url}", file=sys.stderr)
        total, failed = run(args.corpus, args.questions, args.out, args.trace, client)
    except (LLMError, OSError) as e:             # configuration problems: no point continuing
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"Done: {total} question(s), {failed} failed. Wrote {args.out} and {args.trace}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())