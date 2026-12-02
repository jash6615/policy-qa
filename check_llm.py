"""Stage 5 check (needs Ollama running):  python check_llm.py"""
import sys
import time
sys.stdout.reconfigure(encoding="utf-8")
from policyqa.llm import LLMClient, LLMConfig, LLMError

try:
    cfg = LLMConfig.from_env()
    client = LLMClient(cfg)
    print(f"Model: {cfg.model}  |  Server: {cfg.base_url}  |  context: {cfg.num_ctx} tokens\n")

    t0 = time.time()
    out = client.chat_json(
        "You answer with one JSON object only.",
        'What is 2 + 2? Reply exactly as {"answer": <number>}.',
    )
    print(f"Test 1 (JSON reply) in {time.time() - t0:.1f}s -> {out}")

    t0 = time.time()
    out = client.chat_json(
        "You answer with one JSON object only.",
        'Copy this text into the "text" field: ₹5,00,000 और अस्पताल. Reply as {"text": "..."}.',
    )
    print(f"Test 2 (Unicode)    in {time.time() - t0:.1f}s -> {out}")
    print("\nOK: the client works. (A small model may not copy the text perfectly; that is a model matter.)")
except LLMError as e:
    print(f"\nFAILED: {e}")
    sys.exit(1)