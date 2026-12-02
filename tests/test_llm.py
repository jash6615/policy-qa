"""Run:  python -m unittest tests.test_llm -v
Uses a fake local HTTP server that imitates Ollama's /api/chat, so it needs no model."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from policyqa.llm import LLMClient, LLMConfig, LLMError, parse_json


class FakeOllama(BaseHTTPRequestHandler):
    script = []      # list of (status, body_dict) returned in order
    received = []    # request payloads seen

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        FakeOllama.received.append(payload)
        status, body = FakeOllama.script.pop(0)
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def reply(text):
    return 200, {"message": {"role": "assistant", "content": text}}


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeOllama.received.clear()
        self.client = LLMClient(LLMConfig(self.url, "fake-model", timeout=5), retries=3, backoff=0)

    def test_request_shape_and_unicode(self):
        FakeOllama.script = [reply('{"answer": "₹5,00,000 और अस्पताल"}')]
        out = self.client.chat_json("sys", "सवाल: ₹5,00,000?")
        self.assertEqual(out["answer"], "₹5,00,000 और अस्पताल")          # Hindi + rupee survive the round trip
        sent = FakeOllama.received[0]
        self.assertEqual(sent["model"], "fake-model")
        self.assertEqual(sent["format"], "json")
        self.assertFalse(sent["stream"])
        self.assertEqual(sent["options"]["temperature"], 0)
        self.assertEqual(sent["options"]["num_ctx"], 8192)
        self.assertEqual(sent["messages"][1]["content"], "सवाल: ₹5,00,000?")

    def test_model_not_found(self):
        FakeOllama.script = [(404, {"error": "model 'fake-model' not found"})]
        with self.assertRaises(LLMError) as cm:
            self.client.chat("s", "u")
        self.assertIn("ollama pull fake-model", str(cm.exception))

    def test_retries_server_errors_then_succeeds(self):
        FakeOllama.script = [(500, {"error": "busy"}), (503, {"error": "busy"}), reply('{"ok": true}')]
        self.assertEqual(self.client.chat_json("s", "u"), {"ok": True})
        self.assertEqual(len(FakeOllama.received), 3)

    def test_gives_up_after_retries(self):
        FakeOllama.script = [(500, {"error": "x"})] * 3
        with self.assertRaises(LLMError):
            self.client.chat("s", "u")

    def test_bad_json_gets_one_repair_attempt(self):
        FakeOllama.script = [reply("not json at all"), reply('{"ok": 1}')]
        self.assertEqual(self.client.chat_json("s", "u"), {"ok": 1})
        self.assertIn("ONLY one valid JSON", FakeOllama.received[1]["messages"][1]["content"])

    def test_bad_json_twice_raises(self):
        FakeOllama.script = [reply("nope"), reply("still nope")]
        with self.assertRaises(LLMError):
            self.client.chat_json("s", "u")

    def test_unreachable_server(self):
        dead = LLMClient(LLMConfig("http://127.0.0.1:9", "m", timeout=2), retries=2, backoff=0)
        with self.assertRaises(LLMError) as cm:
            dead.chat("s", "u")
        self.assertIn("Is Ollama running", str(cm.exception))


class ConfigAndParseTests(unittest.TestCase):
    def test_env_config(self):
        env = {"LLM_BASE_URL": "http://host:1234/v1/", "LLM_MODEL": " gemma3:1b "}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = LLMConfig.from_env()
        self.assertEqual((cfg.base_url, cfg.model), ("http://host:1234", "gemma3:1b"))

    def test_default_url_and_missing_model(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMError) as cm:
                LLMConfig.from_env()
        self.assertIn("LLM_MODEL", str(cm.exception))
        with mock.patch.dict(os.environ, {"LLM_MODEL": "m"}, clear=True):
            self.assertEqual(LLMConfig.from_env().base_url, "http://localhost:11434")

    def test_parse_json_variants(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json('Sure! {"a": 1} hope that helps'), {"a": 1})
        with self.assertRaises(LLMError):
            parse_json("[1, 2]")


if __name__ == "__main__":
    unittest.main()