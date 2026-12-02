"""Writes two test question files with explicit UTF-8 (so the console's code page cannot garble Hindi).

  python make_edge_cases.py
creates edge_cases.jsonl and edge_cases_bom.jsonl in the current folder.
"""
import json

LINES = [
    json.dumps({"id": "e01", "question": "How long is the free look period under IRDAI rules?"}),
    json.dumps({"id": "e02", "question": "मेरी Star Health Assure पॉलिसी में ₹5,00,000 की बीमा राशि है। कमरे का किराया कितना मिलता है?"}, ensure_ascii=False),
    "",                                                     # blank line: skipped, not a question
    "this line is not JSON",                                # -> id line_4
    json.dumps({"id": "e05"}),                              # no question text
    "[1, 2, 3]",                                            # JSON but not an object -> id line_6
    json.dumps({"id": "e07", "question": "Which insurer has the cheapest premium for a 35 year old?"}),
    json.dumps({"id": "e08", "question": "I bought Care Supreme in June 2021. What is the waiting period for pre-existing diseases?"}),
    json.dumps({"id": "e09", "question": "I bought Care Supreme in June 2023. What is the room rent limit?"}),
    json.dumps({"id": "e10", "question": "I renewed my Care Supreme policy in January 2026. What is the room rent limit?"}),
    json.dumps({"id": "e11", "question": "asdkjh qwe zxc"}),
    json.dumps({"id": "e12", "question": "   "}),
]
with open("edge_cases.jsonl", "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(LINES) + "\n")

# Windows editors (Notepad, PowerShell 5 Set-Content -Encoding UTF8) add a BOM and CRLF line endings.
with open("edge_cases_bom.jsonl", "w", encoding="utf-8-sig", newline="") as f:
    f.write("\r\n".join(LINES[:2] + LINES[6:8]) + "\r\n")
print("wrote edge_cases.jsonl (12 lines, 11 non-blank) and edge_cases_bom.jsonl (4 lines, BOM + CRLF)")