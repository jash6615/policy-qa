"""Document catalog: what each PDF is, which product/edition it belongs to, and how to find it.

Everything is derived from the PDF filenames in corpus/pdf/, e.g.
  CareHealth_CareSupreme_policy-wording_v2_CHIHLIP25047V022425.pdf
  insurer=CareHealth, product=CareSupreme, UIN=CHIHLIP25047V022425
The last 6 characters of a UIN are V + version(2 digits) + FY start(2) + FY end(2):
  V022425 -> version 2, filed in financial year 2024-25.
"""
import re
from dataclasses import dataclass, field
from datetime import date

UIN_TAIL = re.compile(r"V(\d{2})(\d{2})(\d{2})$")

# When each IRDAI document took effect. These dates come from the documents themselves:
#  - Regulations 2024, Regulation 1(2): "come into force from the date of its publication in the
#    Official Gazette (22 March 2024) or 1st April 2024, whichever is later" -> 1 April 2024.
#  - Master Circular, "Effective date": "with immediate effect" from its date, 29 May 2024.
REGULATION_EFFECTIVE = {
    "IRDAI_Insurance-Products-Regulations-2024": date(2024, 4, 1),
    "IRDAI_Master-Circular-Health-Insurance-Business": date(2024, 5, 29),
}


def parse_uin_tail(uin: str):
    """'...V012223' -> (version=1, fy_start_year=2022). Returns None if it doesn't fit the pattern."""
    m = UIN_TAIL.search(uin)
    if not m:
        return None
    version, y1, y2 = int(m.group(1)), 2000 + int(m.group(2)), 2000 + int(m.group(3))
    if y2 != y1 + 1:  # e.g. 2223 must be consecutive years
        return None
    return version, y1


def _name_tokens(name: str) -> list[str]:
    """'myOptimaSecure' -> ['my','optima','secure'];  'ReAssure2.0' -> ['re','assure','2.0']."""
    return [t.lower() for t in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+(?:\.\d+)?", name)]


def _alias_patterns(product: str) -> list[re.Pattern]:
    """Regexes that recognise the product name in a customer question (word-boundary safe,
    so 'Assure' does not match inside 'ReAssure')."""
    tokens = _name_tokens(product)
    variants = [tokens]
    if tokens and re.fullmatch(r"\d+(\.\d+)?", tokens[-1]):   # 'ReAssure 2.0' also written 'ReAssure'
        variants.append(tokens[:-1])
    if tokens and tokens[0] == "my" and len(tokens) > 2:      # 'myOptima Secure' also 'Optima Secure'
        variants.append(tokens[1:])
    pats = []
    for v in variants:
        body = r"[\s\-]*".join(re.escape(t) for t in v)
        pats.append(re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])", re.IGNORECASE))
    return pats


@dataclass(frozen=True)
class Doc:
    filename: str
    kind: str                      # "policy" or "regulation"
    insurer: str = ""
    product: str = ""
    uin: str = ""
    version: int | None = None
    fy_start: int | None = None    # e.g. 2022 for FY 2022-23
    effective: date | None = None  # regulations only

    @property
    def product_key(self) -> str:
        return f"{self.insurer}_{self.product}"

    @property
    def edition_start(self) -> date | None:
        """Assumption: an edition is in use from 1 April of the financial year it was filed in."""
        return date(self.fy_start, 4, 1) if self.fy_start else None

    @property
    def fy_label(self) -> str:
        return f"{self.fy_start}-{str(self.fy_start + 1)[2:]}" if self.fy_start else "unknown"


def parse_filename(filename: str) -> Doc:
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename
    if stem.startswith("IRDAI_"):
        eff = next((d for prefix, d in REGULATION_EFFECTIVE.items() if stem.startswith(prefix)), None)
        return Doc(filename=filename, kind="regulation", effective=eff)
    parts = stem.split("_")
    uin = parts[-1]
    parsed = parse_uin_tail(uin)
    return Doc(
        filename=filename, kind="policy", insurer=parts[0], product=parts[1], uin=uin,
        version=parsed[0] if parsed else None, fy_start=parsed[1] if parsed else None,
    )


@dataclass
class Catalog:
    docs: list[Doc]
    products: dict[str, list[Doc]] = field(default_factory=dict)   # product_key -> editions, oldest first
    _aliases: dict[str, list[re.Pattern]] = field(default_factory=dict)

    @classmethod
    def from_filenames(cls, filenames: list[str]) -> "Catalog":
        docs = [parse_filename(f) for f in sorted(filenames)]
        cat = cls(docs=docs)
        for d in docs:
            if d.kind == "policy":
                cat.products.setdefault(d.product_key, []).append(d)
        for key, editions in cat.products.items():
            editions.sort(key=lambda d: (d.fy_start or 0, d.version or 0))
            cat._aliases[key] = _alias_patterns(editions[0].product)
        return cat

    @property
    def regulations(self) -> list[Doc]:
        return [d for d in self.docs if d.kind == "regulation"]

    def detect_products(self, question: str) -> list[str]:
        return [k for k, pats in self._aliases.items() if any(p.search(question) for p in pats)]

    def edition_on(self, product_key: str, on: date) -> Doc | None:
        """Latest edition whose filing financial year had started by `on`."""
        live = [d for d in self.products[product_key] if d.edition_start and d.edition_start <= on]
        return live[-1] if live else None