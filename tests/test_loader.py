"""Run:  python -m unittest tests.test_loader -v   (no corpus needed)"""
import contextlib
import io
import os
import tempfile
import unittest

from policyqa.loader import clean_text, load_corpus, split_pages


class CleanTextTests(unittest.TestCase):
    def test_ligatures_and_spaces_are_normalised(self):
        self.assertEqual(clean_text("De\ufb01nitions\u00a0of  terms\r\n\r\n\r\n\r\nnext"), "Definitions of terms\n\nnext")

    def test_rupee_and_hindi_survive(self):
        self.assertEqual(clean_text("₹5,00,000 और अस्पताल"), "₹5,00,000 और अस्पताल")


class SplitPagesTests(unittest.TestCase):
    def test_pages_numbered_from_marker_with_crlf(self):
        raw = "--- page 1 ---\r\nfirst page\r\n--- page 2 ---\r\nsecond page\r\n--- page 3 ---\r\n"
        self.assertEqual(split_pages(raw), [(1, "first page"), (2, "second page"), (3, "")])

    def test_no_markers_gives_no_pages(self):
        self.assertEqual(split_pages("just text"), [])


class LoadCorpusTests(unittest.TestCase):
    def make(self, root, pdfs, texts):
        os.makedirs(os.path.join(root, "pdf")); os.makedirs(os.path.join(root, "text"))
        for name in pdfs:
            with open(os.path.join(root, "pdf", name + ".pdf"), "wb") as f:
                f.write(b"not a real pdf")
        for name, content in texts.items():
            with open(os.path.join(root, "text", name + ".txt"), "w", encoding="utf-8", newline="") as f:
                f.write(content)

    def test_reads_utf8_text_files_and_keeps_page_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            self.make(d, ["A_x"], {"A_x": "--- page 1 ---\nRoom rent ₹5,000\n--- page 2 ---\nहिंदी पाठ\n"})
            recs = load_corpus(d)
        self.assertEqual([(r["doc"], r["page"]) for r in recs], [("A_x.pdf", 1), ("A_x.pdf", 2)])
        self.assertIn("₹5,000", recs[0]["text"]); self.assertIn("हिंदी", recs[1]["text"])

    def test_unreadable_pdf_is_skipped_with_a_warning(self):
        with tempfile.TemporaryDirectory() as d:
            self.make(d, ["bad", "good"], {"good": "--- page 1 ---\nhello\n"})
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                recs = load_corpus(d)
        self.assertEqual([r["doc"] for r in recs], ["good.pdf"])
        self.assertIn("could not read bad.pdf", err.getvalue())

    def test_nothing_readable_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            self.make(d, ["bad"], {})
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    load_corpus(d)

    def test_missing_pdf_folder_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                load_corpus(d)


if __name__ == "__main__":
    unittest.main()