"""Decide WHICH documents a question may use, and what rules the LLM must be told about.

Steps: detect product(s) -> find bought/renewed date -> pick edition(s) -> work out whether each
IRDAI regulation already applies to this customer -> search only inside that scope.
All of this is plain Python (no LLM), so it is fast and predictable.
"""
import math
import re
from dataclasses import dataclass, field
from datetime import date

from .catalog import Catalog, Doc
from .dates import DateRange, policy_date

TODAY = date(2026, 12, 1)  # the assignment says every question is asked on 1 December 2026


def _add_years(d: date, n: int) -> date:
    try:
        return d.replace(year=d.year + n)
    except ValueError:  # 29 Feb -> 1 Mar
        return date(d.year + n, 3, 1)


def first_renewal_on_or_after(anchor: date, effect: date) -> date:
    """Assuming yearly policies renewing on the anniversary of `anchor`:
    the first renewal that falls on/after `effect` (the anchor itself if it is already later)."""
    if anchor >= effect:
        return anchor
    n = effect.year - anchor.year
    while _add_years(anchor, n) < effect:
        n += 1
    while n > 0 and _add_years(anchor, n - 1) >= effect:
        n -= 1
    return _add_years(anchor, n)


def regulation_status(reg: Doc, when: DateRange | None, today: date = TODAY) -> str:
    """One sentence for the LLM about whether this regulation applies to this customer yet."""
    name = f"{reg.filename} (took effect {reg.effective:%d %B %Y})"
    if reg.effective is None:
        return f"{name}: effective date unknown; if it conflicts with the policy wording, say so."
    if when is None:
        return (f"{name}: the customer's purchase/renewal date is not known, so it cannot be established "
                f"whether their first renewal after {reg.effective:%d %B %Y} has happened. If the policy wording "
                f"and this regulation differ, state both and say it depends on that renewal date.")
    firsts = sorted({first_renewal_on_or_after(a, reg.effective) for a in (when.start, when.end)})
    applies = {f <= today for f in firsts}
    span = f"{firsts[0]:%d %B %Y}" if len(firsts) == 1 else f"between {firsts[0]:%d %B %Y} and {firsts[-1]:%d %B %Y}"
    if len(applies) > 1:
        return (f"{name}: the customer's date is only approximately known ({when.label}), so it cannot be "
                f"established whether their first renewal after the effective date has happened by "
                f"{today:%d %B %Y}. If wording and regulation differ, state both.")
    if applies == {True}:
        return (f"{name}: for this customer it applies from their first renewal after it took effect "
                f"({span}), so as of {today:%d %B %Y} the regulation OVERRIDES any conflicting policy wording.")
    return (f"{name}: this customer's first renewal after it took effect is {span}, which is after "
            f"{today:%d %B %Y}, so the regulation does NOT yet override conflicting policy wording for them.")


@dataclass
class Scope:
    products: list[str] = field(default_factory=list)
    policy_docs: list[Doc] = field(default_factory=list)
    regulation_docs: list[Doc] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)   # facts/rules to hand to the LLM
    caveats: list[str] = field(default_factory=list) # sentences the code appends to the answer itself
    date_range: DateRange | None = None

_UNITS = {"lakh": 100_000, "lac": 100_000, "crore": 10_000_000}
_AMOUNT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(lakh|lac|crore)s?\b", re.IGNORECASE)


def inr(n: int) -> str:
    """5000000 -> '50,00,000' (Indian digit grouping)."""
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(groups + [tail])


def amount_notes(question: str) -> list[str]:
    """'5 lakh' -> a plain-rupee note, so the model does not have to convert units before doing sums."""
    notes = []
    for m in _AMOUNT.finditer(question):
        value = round(float(m.group(1)) * _UNITS[m.group(2).lower()])
        notes.append(f"The question says {m.group(0)}, which is Rs {inr(value)} ({value}).")
    return notes

def resolve_scope(question: str, catalog: Catalog, today: date = TODAY) -> Scope:
    scope = Scope(regulation_docs=catalog.regulations)
    scope.notes.extend(amount_notes(question))
    scope.products = catalog.detect_products(question)
    if not scope.products:
        scope.notes.append("No specific product was identified in the question. Do not assume which "
                           "insurer's policy the customer holds; answer from IRDAI documents if they cover it, "
                           "otherwise say which product is needed.")
        return scope

    when, how = policy_date(question)
    scope.date_range = when
    for key in scope.products:
        editions = catalog.products[key]
        if len(editions) == 1:
            scope.policy_docs.append(editions[0])
            continue
        if when is None:
            scope.policy_docs.extend(editions)
            scope.notes.append(f"{key}: has {len(editions)} editions and the question does not say when the policy "
                               f"was bought or renewed. Answer for each edition separately, naming the edition "
                               f"(filing year) each answer comes from.")
            scope.caveats.append(f"Note: the question does not say when the policy was bought or renewed, so the "
                                 f"wording of all {len(editions)} editions of {editions[0].product} was considered.")
            continue
        picked = {catalog.edition_on(key, when.start), catalog.edition_on(key, when.end)} - {None}
        picked = sorted(picked, key=lambda d: d.fy_start)
        if not picked:
            scope.policy_docs.append(editions[0])
            scope.notes.append(f"{key}: the policy date ({when.label}) is before the earliest edition available "
                               f"(filed {editions[0].fy_label}), so the customer's edition cannot be established "
                               f"from the documents.")
            scope.caveats.append(f"Note: the policy date ({when.label}) is earlier than the earliest {editions[0].product} "
                                 f"edition in the documents (filed FY {editions[0].fy_label}), so the customer's edition "
                                 f"could not be established; this answer uses that earliest edition and may not apply.")
        elif len(picked) > 1:
            scope.policy_docs.extend(picked)
            scope.notes.append(f"{key}: the date ({when.label}) is only approximate and fits more than one edition. "
                               f"Answer for each edition separately.")
            scope.caveats.append(f"Note: the date ({when.label}) fits more than one edition of {editions[0].product}, "
                                 f"so the wording of each was considered.")
        else:
            ed = picked[0]
            scope.policy_docs.append(ed)
            scope.notes.append(f"{key}: the customer is on the edition with UIN {ed.uin} (filed in FY {ed.fy_label}, "
                               f"version {ed.version}) because the policy was bought/renewed on {when.label}"
                               f"{' - ' + how if how else ''}. Use only that edition's wording.")
    if scope.date_range is None:       # one short note instead of one long note per regulation
        scope.notes.append("The customer's purchase or renewal date is not known, so it cannot be established "
                           "whether a newer IRDAI regulation already applies to them. If the policy wording and "
                           "an IRDAI regulation differ, state both.")
    else:
        for reg in scope.regulation_docs:
            scope.notes.append(regulation_status(reg, scope.date_range, today))
    return scope


def scoped_search(retriever, scope: Scope, question: str, k_policy: int = 5, k_reg: int = 4,
                  k_reg_with_product: int = 2, reg_min_ratio: float = 0.4) -> list[dict]:
    """Search inside the scope only; results from all scoped groups are merged best-first.
    When a product is in scope, only `k_reg_with_product` IRDAI passages are kept, and only if they
    score at least `reg_min_ratio` x the best policy passage: extra regulation text distracts a small
    model. With no product in scope, the IRDAI documents are the whole search space (`k_reg`)."""
    groups: list[tuple[set[str], int]] = []
    if scope.policy_docs:
        n = len(scope.policy_docs)
        per_doc = k_policy if n == 1 else (math.ceil(k_policy / 2) if n <= 3 else 2)  # keep every edition represented
        groups += [({d.filename}, per_doc) for d in scope.policy_docs]
    groups.append(({d.filename for d in scope.regulation_docs}, k_reg_with_product if scope.policy_docs else k_reg))

    seen, merged = set(), []
    for docs, k in groups:
        for hit in retriever.search(question, k=k, docs=docs):
            key = (hit["doc"], hit["page"], hit["text"][:80])
            if key not in seen:
                seen.add(key)
                merged.append(hit)
    merged.sort(key=lambda h: -h["score"])
    policy_names = {d.filename for d in scope.policy_docs}
    if policy_names:
        best = max((h["score"] for h in merged if h["doc"] in policy_names), default=0.0)
        merged = [h for h in merged if h["doc"] in policy_names or h["score"] >= reg_min_ratio * best]
    return merged