"""Evaluate explicit monetary thresholds using cited source text and question premises."""

import re
from dataclasses import dataclass
from decimal import Decimal

from .calculator import NUMBER, UNIT_NAMES, UNITS, decimal_number
from .query import STOP_WORDS, contains_phrase, lexical
from .retrieval import SearchHit


SCALE = {"nghin": 1000, "ngan": 1000, "trieu": 1000000, "ti": 1000000000, "ty": 1000000000}
AMOUNT = rf"{NUMBER}(?:\s+(?:nghìn|ngàn|triệu|tỉ|tỷ)(?:\s+đồng)?|\s+đồng)"
MONEY = re.compile(rf"(?<![\w.,]){AMOUNT}(?!\w)", re.I)
BOUND = re.compile(
    rf"\b(?:(?P<start>từ|trên)\s+(?P<low>{AMOUNT})\s+đến\s+(?P<exclusive>dưới\s+)?"
    rf"(?P<high>{AMOUNT})|(?P<minimum>{AMOUNT})\s+trở lên)(?!\w)", re.I,
)
OUTCOME = re.compile(r"\bthì\s+(?:bị|được|phải|áp dụng|chịu)\b", re.I)
ASSUMPTION = re.compile(r"\b(?:gia su|gia dinh|assuming)\b.*\b(?:khong|no)\b", re.I)
REQUEST = re.compile(r"\b(?:so sanh|doi chieu|thuoc|xep vao|muc nao|hinh phat nao|xac dinh|compare|determine|which tier)\b")
NEGATED_PREMISE = re.compile(r"\b(?:không|chưa|chẳng|not|never)\b[^,;:.!?]{0,48}$", re.I)
QUANTITY = rf"(?:{AMOUNT}|[−-]?{NUMBER}\s*(?:°[CF]|%|(?:million\s+)?credits?|{UNIT_NAMES})?)"
CONDITIONAL_BOUNDS = re.compile(
    rf"(?P<subject>[^,;:]+?)\s+(?P<lower>từ|trên|from|over|above)\s+(?P<first>{QUANTITY})\s+"
    rf"(?:đến|to|through)\s+(?P<exclusive>dưới\s+|under\s+|below\s+)?(?P<last>{QUANTITY})(?!\w|[.,]\d)",
    re.I,
)
RULE_CONSEQUENCE = re.compile(r"\b(?:thì|then)\b", re.I)


@dataclass(frozen=True)
class MonetaryRule:
    key: str
    threshold: str
    outcome: str
    low: Decimal
    high: Decimal | None
    low_closed: bool
    high_closed: bool

    def contains(self, value: Decimal) -> bool:
        above = value >= self.low if self.low_closed else value > self.low
        below = self.high is None or (value <= self.high if self.high_closed else value < self.high)
        return above and below


@dataclass(frozen=True)
class MonetaryDecision:
    premise: str
    rule: MonetaryRule


def monetary_value(literal: str) -> Decimal:
    number = re.match(NUMBER, literal)
    if number is None:
        raise ValueError("Monetary amount has no number")
    units = lexical(literal[number.end():])
    return decimal_number(number.group()) * (SCALE.get(units[0], 1) if units else 1)


def _quantity(literal: str) -> tuple[Decimal, str]:
    if MONEY.fullmatch(literal):
        return monetary_value(literal), "vnd"
    number = re.match(rf"[−-]?{NUMBER}", literal)
    value = decimal_number(number.group().replace("−", "-"))
    unit = literal[number.end():].strip().casefold()
    if unit in UNITS:
        dimension, _, factor = UNITS[unit]
        return value * factor.numerator / factor.denominator, dimension
    if unit in {"million credit", "million credits"}:
        return value * 1_000_000, "credits"
    return value, "credits" if unit == "credit" else unit


def inapplicable_range(question: str, conclusion: str, quote: str) -> str | None:
    """Reject an applied outcome whose cited range excludes the stated premise."""
    consequence = RULE_CONSEQUENCE.search(quote)
    if consequence is None or re.search(r"\b(?:cannot|not eligible|not required|does not (?:apply|qualify)|outside|"
                                        r"khong (?:du|dat|thuoc|ap dung|duoc))\b", " ".join(lexical(conclusion))):
        return None
    normalized = " ".join(lexical(question))
    original_words = list(re.finditer(r"[^\W_]+", question))
    outcomes = []
    for condition in CONDITIONAL_BOUNDS.finditer(quote[:consequence.start()]):
        low, low_unit = _quantity(condition["first"])
        high, unit = _quantity(condition["last"])
        if low_unit and low_unit != unit:
            continue
        subject = lexical(condition["subject"])
        metric = next((" ".join(subject[-width:]) for width in (4, 3, 2)
                       if len(subject) >= width and contains_phrase(question, subject[-width:])), "")
        if not metric or contains_phrase(conclusion, condition.group().strip()):
            continue
        range_text = f"{condition['lower']} {condition['first']} đến {condition['exclusive'] or ''}{condition['last']}"
        if contains_phrase(conclusion, range_text) or (
            contains_phrase(conclusion, condition["first"]) and contains_phrase(conclusion, condition["last"])
        ):
            continue
        # Only bind a value immediately following the same measure. Numbers
        # attached to another branch or appearing in the outcome are irrelevant.
        for premise in re.finditer(rf"(?P<label>(?<!\w){re.escape(metric)})(?!\w)", normalized):
            word_index = len(normalized[:premise.end()].split()) - 1
            if word_index >= len(original_words):
                continue
            after = question[original_words[word_index].end():].lstrip(" :=")
            literal = re.match(rf"{QUANTITY}(?!\w|[.,]\d)", after, flags=re.I)
            if not literal or NEGATED_PREMISE.search(question[:original_words[word_index].start()]):
                continue
            value, value_unit = _quantity(literal.group().strip())
            if value_unit == unit:
                matches = low <= value <= high and not (
                    (value == high and condition["exclusive"])
                    or (value == low and lexical(condition["lower"])[0] in {"tren", "over", "above"})
                )
                outcomes.append((matches, condition.group().strip()))
    if re.search(r"\b(?:hoặc|or)\b", quote[:consequence.start()], re.I) and any(ok for ok, _ in outcomes):
        return None
    return next((text for ok, text in outcomes if not ok), None)


def _scope_strength(question: tuple[str, ...], hits: list[tuple[str, SearchHit]]) -> int:
    texts = [lexical(f"{hit.chunk.document_name}\n{hit.chunk.text}") for _, hit in hits]
    for length in range(min(8, len(question)), 2, -1):
        for index in range(len(question) - length + 1):
            phrase = question[index:index + length]
            if phrase[0] not in STOP_WORDS and phrase[-1] not in STOP_WORDS and any(
                contains_phrase(text, phrase) for text in texts
            ):
                return length
    return 0


def _matching_rules(hits: list[tuple[str, SearchHit]], question_prefix: tuple[str, ...],
                    assumed: bool) -> set[MonetaryRule]:
    rules = set()
    for key, hit in hits:
        outcome = ""
        alternatives = False
        for paragraph in (hit.chunk.body or hit.chunk.text).splitlines():
            for line in re.split(r"(?<=[.!?])\s+(?=\w)", paragraph):
                if result := OUTCOME.search(line):
                    outcome = line[result.end():].strip(" :.;")
                    conditions = line[:result.start()]
                    alternatives = bool(line.endswith(":") and re.search(
                        r"\b(?:mot trong|one of|any of)\b", " ".join(lexical(conditions)),
                    ))
                else:
                    conditions = line
                for bound in BOUND.finditer(conditions):
                    prefix = conditions[:bound.start()].strip()
                    label = prefix.rstrip(":").strip() if prefix.endswith(":") else ""
                    measure = lexical(prefix)
                    same_measure = any(
                        len(measure) >= length and contains_phrase(question_prefix, measure[-length:])
                        for length in (4, 3)
                    )
                    # A narrative rule can include conditions in addition to the numeric range.
                    # Apply only the numeric branch under the question's explicit assumptions.
                    if label and not outcome:
                        consequence = label
                    elif outcome and same_measure and (assumed or (
                        alternatives and re.match(r"^(?:[a-zđ]\)|\d+[.)]|[-*])\s", line, re.I)
                    )):
                        consequence = outcome
                    else:
                        continue
                    low = monetary_value(bound["minimum"] or bound["low"])
                    high = monetary_value(bound["high"]) if bound["high"] else None
                    threshold = bound.group()
                    if consequence == outcome:
                        last_words = " ".join(prefix.split()[-4:])
                        if last_words and f"{last_words} {threshold}" in conditions:
                            threshold = f"{last_words} {threshold}"
                    rules.add(MonetaryRule(
                        key, threshold, consequence, low, high,
                        (bound["start"] or "").casefold() != "trên", not bound["exclusive"],
                    ))
    return rules


def monetary_decisions(question: str, context: dict[str, SearchHit]) -> list[MonetaryDecision]:
    mentions = list(MONEY.finditer(question))
    query = lexical(question)
    normalized = " ".join(query)
    if not 1 <= len(mentions) <= 2 or not REQUEST.search(normalized):
        return []
    if any(NEGATED_PREMISE.search(question[:mention.start()]) for mention in mentions):
        return []
    scopes = {}
    for key, hit in context.items():
        chunk = hit.chunk
        scopes.setdefault((chunk.document_id, chunk.heading_path), []).append((key, hit))
    prefix = lexical(question[:mentions[0].start()])
    assumed = bool(ASSUMPTION.search(normalized))
    ranked = sorted(
        ((_scope_strength(query, hits), rules) for hits in scopes.values()
         if (rules := _matching_rules(hits, prefix, assumed))),
        key=lambda item: item[0], reverse=True,
    )
    if not ranked or ranked[0][0] < 3 or (len(ranked) > 1 and ranked[0][0] <= ranked[1][0] + 1):
        return []
    rules = ranked[0][1]
    decisions = []
    for mention in mentions:
        matches = {(rule.threshold, rule.outcome, rule.low, rule.high, rule.low_closed, rule.high_closed): rule
                   for rule in rules if rule.contains(monetary_value(mention.group()))}
        if len(matches) != 1:
            return []
        decisions.append(MonetaryDecision(mention.group(), next(iter(matches.values()))))
    return decisions
