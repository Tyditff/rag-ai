"""Language-neutral retrieval signals and bounded query analysis."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

from .documents import normalized_label

STOP_WORDS = set(
    "what which where does did the a an of for is and or in that about "
    "nao gi o dau the nao bao nhieu ve cho cua cac nhung mot va hoac voi "
    "tai trong duoc quy dinh giao ap dung lieu hoi can co do".split()
)
SCOPE_MARKER = re.compile(
    r"(?:\b(?:đối với|dành cho|áp dụng (?:cho|với)|applies to|applicable to)"
    r"|(?:^|(?<=[,;.!?])|(?<=\band )|(?<=\bor ))\s*for(?!\s+(?:example|instance|each)\b)"
    r"|(?:^|(?<=[,;!?]))\s*(?:cho(?!\s+(?:biết|hỏi|thấy)\b)|với(?!\s+(?:điều kiện|mục đích|ví dụ)\b)))\s+",
    re.IGNORECASE,
)
SCOPE_PUNCTUATION = re.compile(
    r"\b(?:TS|ThS|PGS|GS|BS|KS|Dr|Prof|Mr|Mrs|Ms)\.(?=\s)|(?<=\d)[.,](?=\d)|(?P<end>[,;?!.])",
    re.IGNORECASE,
)
SCOPE_TRAILING = re.compile(r"(?:^|\s)(?:(?:and|or|of|và|hoặc|only)(?:\s+|$))+$", re.IGNORECASE)
QUOTED = re.compile(r'"([^"\n]{2,90})"|“([^”\n]{2,90})”|«([^»\n]{2,90})»|‘([^’\n]{2,90})’')
EXACT_IDENTIFIER = re.compile(r"\b(?:[A-Z]{2,}(?:-[A-Z0-9]+)+|[A-Z]{2,}\d+[A-Z0-9]*)\b")
NUMBER_VALUE = re.compile(r"[+−-]?\d+(?::[0-5]\d|(?:[.,]\d+)*)")
NUMBERS = re.compile(
    rf"(?<!\w){NUMBER_VALUE.pattern}"
    r"(?:\s*(?:(?:nghìn|ngàn|triệu|tỉ|tỷ|thousand|million|billion)(?:\s+(?:đồng|VNĐ|VND))?"
    r"|(?:ngày|tháng|năm)(?!\s*\d)|đồng|VNĐ|VND|giây|phút|giờ|tuần|tín chỉ|điểm|lần|buổi"
    r"|seconds?|minutes?|hours?|(?:working\s+|business\s+)?days?|weeks?|months?|years?"
    r"|credits?|points?|times?|sessions?|k|kg|km|MB|%|°\s*\w+))?(?!\w)",
    re.IGNORECASE,
)
UNIT_ALIASES = {
    alias: family for family, *aliases in (
        ("second", "giay", "seconds"), ("minute", "phut", "minutes"), ("hour", "gio", "hours"),
        ("day", "ngay", "days", "working day", "working days", "business day", "business days"),
        ("week", "tuan", "weeks"), ("month", "thang", "months"), ("year", "nam", "years"),
        ("thousand", "nghin", "ngan"), ("million", "trieu"), ("billion", "ti", "ty"), ("vnd", "dong"),
        ("credit", "tin chi", "credits"), ("point", "diem", "points"),
        ("time", "lan", "times"), ("session", "buoi", "sessions"),
    ) for alias in aliases
}
FACET_LIMITS = dict(entities=4, actors=3, actions=4, conditions=4, subqueries=4, expansions=2, needs=4, given_facts=4,
                    outputs=6)
SCOPE_QUOTE_LIMIT = 96
ScopeLabel = Literal["different", "same", "unclear"]


@dataclass(frozen=True)
class Need:
    question: Annotated[str, Field(min_length=8, max_length=160)]
    role: Literal["rule", "condition", "exception", "procedure"]
    output: Annotated[int | None, Field(ge=1, le=6)] = None


@dataclass(frozen=True)
class RequestedOutput:
    request: Annotated[str, Field(min_length=3, max_length=240)]
    intent: Literal["lookup", "extract", "summarize", "explain", "compare", "apply", "arithmetic", "time",
                    "synthesize", "procedure", "conflict", "check_premise"]
    depends_on: tuple[int, ...] = ()


@dataclass(frozen=True)
class QueryPlan:
    entities: tuple[str, ...] = ()
    actors: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    numbers: tuple[str, ...] = ()
    subqueries: tuple[str, ...] = ()
    expansions: tuple[str, ...] = ()
    analyzed: bool = False
    needs: tuple[Need, ...] = ()
    given_facts: tuple[str, ...] = ()
    outputs: tuple[RequestedOutput, ...] = ()


class Facets(BaseModel):
    entities: list[str] = Field(default_factory=list, max_length=FACET_LIMITS["entities"])
    actors: list[str] = Field(default_factory=list, max_length=FACET_LIMITS["actors"])
    actions: list[str] = Field(default_factory=list, max_length=FACET_LIMITS["actions"])
    conditions: list[str] = Field(default_factory=list, max_length=FACET_LIMITS["conditions"])
    subqueries: list[str] = Field(default_factory=list, max_length=FACET_LIMITS["subqueries"])
    expansions: list[str] = Field(default_factory=list, max_length=FACET_LIMITS["expansions"])
    needs: list[Need] = Field(default_factory=list, max_length=FACET_LIMITS["needs"])
    given_facts: list[str] = Field(default_factory=list, max_length=FACET_LIMITS["given_facts"])
    outputs: list[RequestedOutput] = Field(default_factory=list, max_length=FACET_LIMITS["outputs"])

    @field_validator("*", mode="before")
    @classmethod
    def limit_lists(cls, value: object, info: ValidationInfo) -> object:
        return value[:FACET_LIMITS[info.field_name]] if isinstance(value, (list, tuple)) else value


class ScopeRelation(BaseModel):
    label: ScopeLabel


class ScopeEvidence(BaseModel):
    quote: str = Field(max_length=SCOPE_QUOTE_LIMIT)
    label: ScopeLabel

    @field_validator("quote", mode="before")
    @classmethod
    def limit_quote(cls, value: object) -> object:
        if isinstance(value, str) and len(value) > SCOPE_QUOTE_LIMIT:
            return re.split(r"\s+\S*$", value[:SCOPE_QUOTE_LIMIT + 1], maxsplit=1)[0][:SCOPE_QUOTE_LIMIT]
        return value


def lexical(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", normalized_label(text)))


def contains_phrase(text: str | tuple[str, ...], phrase: str | tuple[str, ...]) -> bool:
    haystack = lexical(text) if isinstance(text, str) else text
    needles = lexical(phrase) if isinstance(phrase, str) else phrase
    return bool(needles and f" {' '.join(needles)} " in f" {' '.join(haystack)} ")


def _unique_phrases(values: Iterable[str]) -> tuple[str, ...]:
    by_key = {}
    for value in values:
        if key := lexical(value):
            by_key.setdefault(key, value)
    return tuple(by_key.values())


def surface_plan(question: str, subqueries: Iterable[str] = ()) -> QueryPlan:
    quoted = (next(group for group in match.groups() if group is not None) for match in QUOTED.finditer(question))
    markers = list(SCOPE_MARKER.finditer(question))
    actors = []
    for i, marker in enumerate(markers):
        next_marker = markers[i + 1].start() if i + 1 < len(markers) else len(question)
        value = question[marker.end():next_marker]
        end = next((part.start() for part in SCOPE_PUNCTUATION.finditer(value) if part["end"]), len(value))
        if candidate := SCOPE_TRAILING.sub("", " ".join(value[:end].split()[:8])):
            actors.append(candidate)
    return QueryPlan(_unique_phrases(quoted)[:4], _unique_phrases(actors)[:3],
                     numbers=tuple(NUMBERS.findall(question)[:6]), subqueries=_unique_phrases(subqueries))


def compound_question(question: str) -> bool:
    return bool(re.search(r"\b(?:so sanh|so voi|doi chieu|khac nhau|khac biet|compare|contrast|both|vs|versus|"
                          r"difference between|giua .+ va \w+|co duoc .+ khong|neu .+ thi|truong hop|dong thoi|"
                          r"vua .+ vua \w+|dieu kien .+ va \w+|sau khi|if .+ then|eligible|in case|after)\b",
                          " ".join(lexical(question))))


def _stated_facts(question: str, values: Iterable[str]) -> tuple[str, ...]:
    clauses = []
    start = 0
    for punctuation in SCOPE_PUNCTUATION.finditer(question):
        if punctuation["end"]:
            clauses.append(question[start:punctuation.start()].strip())
            start = punctuation.end()
    clauses.append(question[start:].strip())
    found = []
    for value in values:
        if len(value.strip()) < 4:
            continue
        literal = r"\s+".join(map(re.escape, value.split()))
        if match := re.search(rf"(?<!\w){literal}(?!\w)", question, re.IGNORECASE):
            found.append(match[0])
        elif quantities := _number_units(value):
            # Recover a verbatim premise when the model expands an abbreviation or adds linking words.
            topic = set(lexical(NUMBERS.sub("", value))) - STOP_WORDS
            matches = [clause for clause in clauses if _number_units(clause) == quantities
                       and topic.intersection(lexical(NUMBERS.sub("", clause)))]
            if len(matches) == 1:
                found.append(matches[0])
    return _unique_phrases(found)


def _number_units(text: str) -> dict[str, set[str]]:
    numbers: dict[str, set[str]] = {}
    for mention in NUMBERS.findall(text):
        value = NUMBER_VALUE.match(mention)[0]
        unit = normalized_label(mention[len(value):]).removesuffix(" dong").removesuffix(" vnd")
        if unit.startswith("°"):
            unit = unit.replace(" ", "")
        numbers.setdefault(value.replace("−", "-"), set()).add(UNIT_ALIASES.get(unit, unit))
    return numbers


def _named_terms(question: str, phrases: tuple[str, ...], quoted: tuple[str, ...]) -> tuple[str, ...]:
    phrase_tokens = [lexical(phrase) for phrase in phrases]
    phrase_words = {word for phrase in phrase_tokens for word in phrase}
    explicit = {word for phrase in quoted for word in lexical(phrase)}
    explicit.update(phrase[0] for phrase in phrase_tokens if len(phrase) == 1)
    words = re.findall(r"\b[^\W\d_][\w-]*\b", question)
    names = []
    for index, word in enumerate(words):
        tokens = lexical(word)
        if not word[0].isupper() or tokens[0] in STOP_WORDS or not phrase_words.issuperset(tokens):
            continue
        if index == 0 and word[1:].islower() and tokens[0] not in explicit:
            if len(words) < 2 or not words[1][0].isupper() or not phrase_words.issuperset(lexical(words[1])):
                continue
        names.append(word)
    return _unique_phrases(names)


def _complete_needs(needs: tuple[Need, ...], actors: tuple[str, ...],
                    actions: tuple[str, ...], facts: tuple[str, ...]) -> tuple[Need, ...]:
    terms = _unique_phrases(" ".join(NUMBERS.sub("", fact).split()) for fact in facts if NUMBERS.search(fact))
    if len(terms) < 2 or not (needs or actions):
        return needs
    rule = next((need.question for need in needs if need.role == "rule"), needs[0].question if needs else actions[0])
    lookup_cues = r"\b(?:quy dinh|quy tac|dieu kien|tieu chi|nguong|xac dinh|phan loai|rule|criteria|threshold|classification|policy)\b"
    if any(need.question != rule and re.search(lookup_cues, " ".join(lexical(need.question)))
           and any(contains_phrase(need.question, term) for term in terms) for need in needs):
        return needs
    subject = " ".join(actors[:1])
    rule = " ".join(NUMBERS.sub("", f"{subject} {rule}").split()) if not needs else rule
    condition = " ".join(f"Quy định về {subject} {' và '.join(terms)}".split())
    if all(8 <= len(lookup) <= 160 for lookup in (rule, condition)) and lexical(rule) != lexical(condition):
        extra = tuple(need for need in needs if need.question != rule and need.role in {"procedure", "exception"})
        return Need(rule, "rule"), Need(condition, "condition"), *extra[:1]
    return needs


def apply_facets(question: str, surface: QueryPlan, facets: Facets, evidence_terms: str = "") -> QueryPlan:
    # Model-produced extraction must be grounded in the question. Alternative
    # queries are retrieval hints only and cannot add evidence or overwrite scope.
    def grounded(values: Iterable[str]) -> tuple[str, ...]:
        return _unique_phrases(term.strip() for term in values if len(term.strip()) >= 2
                               and contains_phrase(question, term))

    actors = surface.actors or grounded(facets.actors)

    entities = tuple(term for term in grounded(facets.entities)
                     if not any(contains_phrase(actor, term) for actor in actors))
    explicit_entities = surface.entities or entities
    names = _named_terms(question, (*explicit_entities, *actors), surface.entities)
    original_numbers = _number_units(question)
    evidence_numbers = _number_units(evidence_terms)
    original_query = lexical(question)

    def alternatives(values: Iterable[str], *, expansion: bool = False) -> tuple[str, ...]:
        valid = []
        for text in map(str.strip, values):
            terms = lexical(text)
            if not 8 <= len(text) <= 160 or terms == original_query:
                continue
            numbers = _number_units(text)
            if any((value not in original_numbers and value not in evidence_numbers)
                   or (units - {""} - (original_numbers.get(value, set()) | evidence_numbers.get(value, set())))
                   for value, units in numbers.items()):
                continue
            if expansion:
                if original_numbers.keys() - numbers.keys() or not all(contains_phrase(terms, name) for name in names):
                    continue
            valid.append(text)
        return _unique_phrases(valid)

    outputs = {}
    kept = {}
    for number, output in enumerate(facets.outputs, 1):
        key = lexical(output.request)
        if len(key) >= 2 and key not in outputs and contains_phrase(question, key):
            dependencies = tuple(dict.fromkeys(kept[index] for index in output.depends_on if index in kept))
            outputs[key] = replace(output, depends_on=dependencies)
            kept[number] = len(outputs)
    proposed_subqueries = alternatives(facets.subqueries)
    can_decompose = bool(surface.subqueries or surface.needs) or compound_question(question) or (
        len(outputs) > 1 or (len(lexical(question)) >= 14 and (len(proposed_subqueries) > 1 or len(facets.needs) > 1))
    )
    subqueries = proposed_subqueries if can_decompose else ()
    actions = grounded(facets.actions)
    facts = surface.given_facts or _stated_facts(question, facets.given_facts)
    if can_decompose and not facts:
        facts = _stated_facts(question, (condition for condition in facets.conditions if NUMBERS.search(condition)))
    needs = surface.needs
    if can_decompose and not needs:
        premise_numbers = _number_units("\n".join(facts)).keys()
        queries = alternatives(need.question for need in facets.needs
                               if not premise_numbers & _number_units(need.question).keys()
                               and not any(contains_phrase(need.question, fact) for fact in facts))
        proposed_by_text = {}
        for need in facets.needs:
            proposed_by_text.setdefault(need.question.strip(), need)
        proposed = tuple(replace(proposed_by_text[text], question=text,
                                 output=kept.get(proposed_by_text[text].output)) for text in queries)
        planned = proposed if len(outputs) > 1 else _complete_needs(proposed, actors, actions, facts)
        needs = planned if len(planned) >= 2 else ()
        if not needs and len(subqueries) >= 2:
            needs = tuple(Need(text, "rule", next((position for position, output in enumerate(outputs.values(), 1)
                                                 if contains_phrase(text, output.request)), None))
                          for text in subqueries)
    return replace(
        surface, entities=surface.entities or entities,
        actors=actors, actions=actions,
        conditions=_unique_phrases((*facts, *grounded(facets.conditions))),
        numbers=tuple(NUMBERS.findall("\n".join(facts))[:6]) if facts else surface.numbers,
        subqueries=subqueries or surface.subqueries,
        expansions=alternatives(facets.expansions, expansion=True), analyzed=True, needs=needs, given_facts=facts,
        outputs=tuple(outputs.values()) or surface.outputs,
    )
