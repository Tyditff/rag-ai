"""Language-neutral retrieval signals and bounded query analysis."""

import re
from dataclasses import dataclass, replace
from typing import Literal

from pydantic import BaseModel, Field

from rag_documents import normalized_label

STOP_WORDS = set(
    "what which where does did the a an of for is and or in that about "
    "nao gi o dau the nao bao nhieu ve cho cua cac nhung mot va hoac voi "
    "tai trong duoc quy dinh giao ap dung lieu hoi can co do".split()
)
SCOPE_MARKER = re.compile(
    r"(?:\b(?:đối với|dành cho|áp dụng cho|applies to|applicable to)"
    r"|(?:^|(?<=[,;.!?])|(?<=\band )|(?<=\bor ))\s*for)\s+",
    re.IGNORECASE,
)
NUMBERS = re.compile(
    r"(?<!\w)\d+(?::[0-5]\d|(?:[.,]\d+)*)"
    r"(?:\s*(?:(?:nghìn|ngàn|triệu|tỉ|tỷ)(?:\s+đồng)?|đồng|giây|phút|giờ|ngày|tuần|tháng|năm|"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|%|°\s*\w+))?(?!\w)",
    re.IGNORECASE,
)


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


class Facets(BaseModel):
    entities: list[str] = Field(default_factory=list, max_length=4)
    actors: list[str] = Field(default_factory=list, max_length=3)
    actions: list[str] = Field(default_factory=list, max_length=4)
    conditions: list[str] = Field(default_factory=list, max_length=4)
    subqueries: list[str] = Field(default_factory=list, max_length=3)
    expansions: list[str] = Field(default_factory=list, max_length=2)


class ScopeRelation(BaseModel):
    label: Literal["different", "same", "unclear"]


class ScopeEvidence(BaseModel):
    quote: str = Field(max_length=96)
    label: Literal["different", "same", "unclear"]


def lexical(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", normalized_label(text)))


def contains_phrase(text: str | tuple[str, ...], phrase: str | tuple[str, ...]) -> bool:
    haystack = lexical(text) if isinstance(text, str) else text
    needles = lexical(phrase) if isinstance(phrase, str) else phrase
    return bool(needles and f" {' '.join(needles)} " in f" {' '.join(haystack)} ")


def surface_plan(question: str, subqueries=()) -> QueryPlan:
    quoted = re.findall(r'["“]([^"”]{2,90})["”]', question)
    markers = list(SCOPE_MARKER.finditer(question))
    actors = []
    for i, marker in enumerate(markers[:3]):
        next_marker = markers[i + 1].start() if i + 1 < len(markers) else len(question)
        value = re.split(r"[,;?!.]", question[marker.end():next_marker], maxsplit=1)[0]
        value = re.sub(r"\s+(?:and|or|và|hoặc|only)\s*$", "", value, flags=re.IGNORECASE)
        if candidate := " ".join(value.split()[:5]):
            actors.append(candidate)
    return QueryPlan(tuple(quoted[:4]), tuple(dict.fromkeys(actors)), numbers=tuple(NUMBERS.findall(question)[:6]),
                     subqueries=tuple(subqueries))


def compound_question(question: str) -> bool:
    return bool(re.search(r"\b(?:so sánh|đối chiếu|khác nhau|compare|contrast|both)\b",
                          question, re.IGNORECASE))


def apply_facets(question: str, surface: QueryPlan, facets: Facets) -> QueryPlan:
    # Model-produced extraction must be grounded in the question. Alternative
    # queries are retrieval hints only and cannot add evidence or overwrite scope.
    def grounded(values):
        return tuple(dict.fromkeys(term.strip() for term in values if len(term.strip()) >= 2
                                   and contains_phrase(question, term)))

    actors = surface.actors or grounded(facets.actors)

    entities = tuple(term for term in grounded(facets.entities)
                     if not any(contains_phrase(actor, term) for actor in actors))
    original_numbers = {lexical(number) for number in surface.numbers}
    explicit_entities = surface.entities or entities

    def alternatives(values, *, keep_scope=False):
        locks = (*actors, *surface.numbers, *grounded(facets.conditions)) if keep_scope else ()
        return tuple(dict.fromkeys(text.strip() for text in values if 8 <= len(text.strip()) <= 160
                                   and text.strip().casefold() != question.casefold()
                                   and all(contains_phrase(text, value) for value in locks)
                                   and (not explicit_entities or any(contains_phrase(text, term) for term in explicit_entities))
                                   and all(lexical(number) in original_numbers for number in NUMBERS.findall(text))))

    can_decompose = not surface.analyzed or surface.subqueries or compound_question(question)
    subqueries = alternatives(facets.subqueries)[:2] if can_decompose else ()
    return replace(
        surface, entities=surface.entities or entities,
        actors=actors, actions=grounded(facets.actions),
        conditions=grounded(facets.conditions),
        subqueries=subqueries or surface.subqueries,
        expansions=alternatives(facets.expansions, keep_scope=True), analyzed=True,
    )
