"""Run:  python -m unittest tests.test_rules -v   (needs ./corpus/pdf for the filenames)"""
import os
import unittest
from datetime import date

from policyqa.catalog import Catalog, parse_uin_tail
from policyqa.dates import DateRange, find_dates, policy_date
from policyqa.scope import first_renewal_on_or_after, resolve_scope, regulation_status

CORPUS = os.environ.get("CORPUS_DIR", "./corpus")
CAT = Catalog.from_filenames(os.listdir(os.path.join(CORPUS, "pdf")))
CARE, NIVA = "CareHealth_CareSupreme", "NivaBupa_ReAssure2.0"


class UinTests(unittest.TestCase):
    def test_example_from_assignment(self):
        self.assertEqual(parse_uin_tail("CHIHLIP23128V012223"), (1, 2022))   # version 1, FY 2022-23

    def test_v2_and_hdfc_version_6(self):
        self.assertEqual(parse_uin_tail("NBHHLIP26042V022526"), (2, 2025))
        self.assertEqual(parse_uin_tail("HDFHLIP25041V062425"), (6, 2024))

    def test_bad_uin(self):
        self.assertIsNone(parse_uin_tail("NOPE"))
        self.assertIsNone(parse_uin_tail("X1V012299"))  # years not consecutive


class CatalogTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len([d for d in CAT.docs if d.kind == "policy"]), 8)
        self.assertEqual(len(CAT.regulations), 2)
        self.assertEqual(len(CAT.products[CARE]), 2)
        self.assertEqual(len(CAT.products[NIVA]), 2)

    def test_editions_sorted_oldest_first(self):
        self.assertEqual([d.version for d in CAT.products[CARE]], [1, 2])

    def test_product_detection(self):
        f = CAT.detect_products
        self.assertEqual(f("I have Star Health Assure with 5 lakh"), ["StarHealth_Assure"])
        self.assertEqual(f("Niva Bupa ReAssure 2.0 Safeguard"), [NIVA])          # not Star Assure
        self.assertEqual(f("my Care Supreme plan"), [CARE])
        self.assertEqual(f("my Digit Supreme Care plan"), ["GoDigit_SupremeCare"])  # not Care Supreme
        self.assertEqual(f("Star Super Star room rent"), ["StarHealth_SuperStar"])
        self.assertEqual(f("HDFC ERGO my Optima Secure"), ["HDFCERGO_myOptimaSecure"])
        self.assertEqual(f("Which insurer is best?"), [])

    def test_edition_selection(self):
        self.assertEqual(CAT.edition_on(CARE, date(2023, 3, 10)).version, 1)
        self.assertEqual(CAT.edition_on(CARE, date(2024, 3, 31)).version, 1)   # still FY 2023-24
        self.assertEqual(CAT.edition_on(CARE, date(2024, 4, 1)).version, 2)
        self.assertIsNone(CAT.edition_on(CARE, date(2021, 5, 1)))             # before any edition
        self.assertEqual(CAT.edition_on(NIVA, date(2025, 3, 31)).version, 1)
        self.assertEqual(CAT.edition_on(NIVA, date(2025, 4, 1)).version, 2)


class DateTests(unittest.TestCase):
    def one(self, text):
        d, _ = policy_date(text); return d

    def test_formats(self):
        self.assertEqual(self.one("I bought it on 15 May 2024").start, date(2024, 5, 15))
        self.assertEqual(self.one("bought it on May 15, 2024").start, date(2024, 5, 15))
        self.assertEqual(self.one("I bought it in March 2023").end, date(2023, 3, 31))
        self.assertEqual(self.one("purchased on 12/03/2023").start, date(2023, 3, 12))   # day first
        self.assertEqual(self.one("bought in FY 2023-24").start, date(2023, 4, 1))
        self.assertEqual(self.one("renewed in 2025").end, date(2025, 12, 31))

    def test_latest_renewal_wins(self):
        self.assertEqual(self.one("I bought it in 2022 and last renewed in June 2025").start, date(2025, 6, 1))

    def test_claim_date_ignored(self):
        d = self.one("I bought it in March 2023. I was admitted in January 2026, is it covered?")
        self.assertEqual(d.start, date(2023, 3, 1))
        d = self.one("I bought it in 2023, and was admitted in January 2026")
        self.assertEqual(d.start, date(2023, 1, 1))

    def test_amount_is_not_a_year(self):
        self.assertEqual(find_dates("sum insured Rs 2020 only"), [])

    def test_no_date(self):
        self.assertIsNone(self.one("Can I take both Safeguard and Safeguard+?"))


class RegulationTests(unittest.TestCase):
    def test_first_renewal(self):
        eff = date(2024, 4, 1)
        self.assertEqual(first_renewal_on_or_after(date(2022, 6, 10), eff), date(2024, 6, 10))
        self.assertEqual(first_renewal_on_or_after(date(2023, 2, 5), eff), date(2025, 2, 5))
        self.assertEqual(first_renewal_on_or_after(date(2024, 4, 1), eff), date(2024, 4, 1))
        self.assertEqual(first_renewal_on_or_after(date(2025, 1, 1), eff), date(2025, 1, 1))

    def test_status_text(self):
        reg = CAT.regulations[0]  # Regulations 2024, effective 1 Apr 2024
        d = DateRange(date(2024, 1, 15), date(2024, 1, 15), "15 January 2024")
        self.assertIn("OVERRIDES", regulation_status(reg, d, today=date(2026, 12, 1)))
        self.assertIn("does NOT yet", regulation_status(reg, d, today=date(2024, 12, 1)))  # renewal 15 Jan 2025
        self.assertIn("not known", regulation_status(reg, None))
        month = DateRange(date(2023, 6, 1), date(2023, 6, 30), "June 2023")      # whole month, same outcome
        self.assertIn("OVERRIDES", regulation_status(reg, month, today=date(2026, 12, 1)))
        wide = DateRange(date(2024, 1, 1), date(2024, 12, 31), "2024")           # renewals fall on 31 Dec 2024 or 1 Jan 2025
        self.assertIn("approximately", regulation_status(reg, wide, today=date(2024, 12, 31)))


class ScopeTests(unittest.TestCase):
    def test_edition_picked_by_date(self):
        s = resolve_scope("I bought Care Supreme in June 2023. Is X covered?", CAT)
        self.assertEqual([d.version for d in s.policy_docs], [1])
        s = resolve_scope("I renewed my Care Supreme in 2026. Is X covered?", CAT)
        self.assertEqual([d.version for d in s.policy_docs], [2])

    def test_no_date_means_all_editions(self):
        s = resolve_scope("Can I take both Safeguard and Safeguard+ on ReAssure 2.0?", CAT)
        self.assertEqual(len(s.policy_docs), 2)

    def test_year_straddling_two_editions(self):
        s = resolve_scope("I bought Care Supreme in 2024", CAT)   # Jan-Mar 2024 is v1, Apr-Dec is v2
        self.assertEqual(len(s.policy_docs), 2)

    def test_before_earliest_edition(self):
        s = resolve_scope("I bought Care Supreme in 2021", CAT)
        self.assertTrue(any("cannot be established" in n for n in s.notes))

    def test_no_product(self):
        s = resolve_scope("How long is the free look period?", CAT)
        self.assertEqual(s.policy_docs, [])
        self.assertEqual(len(s.regulation_docs), 2)


if __name__ == "__main__":
    unittest.main()