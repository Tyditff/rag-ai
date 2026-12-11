"""Searchable document hierarchy and references expressed in a user question."""

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .documents import KINDS, LEVELS, heading_info, normalized_label


def identifier(text: str) -> str:
    return ".".join(
        str(int(match[1])) + match[2] if (match := re.fullmatch(r"(\d+)([a-z]?)", part)) else part
        for part in normalized_label(text).split(".")
    )


@dataclass
class HierarchyNode:
    node_id: str
    parent_id: str | None
    kind: str
    label: str
    number: str | None
    heading_path: tuple[str, ...]
    source_location: str
    child_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Reference:
    levels: tuple[tuple[str, str], ...]
    label: str


NUMBER = r"(?:\d+(?:\.\d+)*[a-zđ]?|[ivxlcdm]+|[a-zđ])(?![\w])"
REFERENCE = re.compile(
    rf"\b(tiểu mục|chương|mục|điều|khoản|điểm|chapters?|subsections?|sections?|articles?|clauses?|points?)\s+"
    rf"({NUMBER}(?:\s*(?:,|và\b|and\b|&)\s*{NUMBER})*)",
    re.I,
)
LINK = re.compile(r"^[\s,:()\-]*(?:(?:của|thuộc|of|in)\s+)?$", re.I)
CONJUNCTION = re.compile(r"^\s*(?:,|và|and|&)\s*$", re.I)
SEPARATOR = re.compile(r"\s*(?:,|\bvà\b|\band\b|&)\s*", re.I)


def references(question: str) -> list[Reference]:
    groups: list[list[tuple[str, list[str], str]]] = []
    end = 0
    for match in REFERENCE.finditer(question):
        label = match[1].casefold()
        kind = KINDS.get(label) or label.removesuffix("s")
        values = [identifier(item) for item in SEPARATOR.split(match[2])]
        part = (kind, values, label)
        gap = question[end:match.start()]
        if groups and groups[-1][-1][0] == kind and CONJUNCTION.fullmatch(gap):
            groups[-1][-1][1].extend(values)
        elif groups and LINK.fullmatch(gap) and kind not in {item[0] for item in groups[-1]}:
            groups[-1].append(part)
        else:
            groups.append([part])
        end = match.end()
    result = []
    for group in groups:
        paths = [()]
        pieces = [()]
        for kind, values, label in sorted(group, key=lambda item: LEVELS[item[0]]):
            pieces = [(*old, f"{label} {value}") for old in pieces for value in values][:16]
            paths = [(*old, (kind, value)) for old in paths for value in values][:16]
        result.extend(Reference(path, " / ".join(part)) for path, part in zip(paths, pieces))
    return list(dict.fromkeys(result))[:16]


class Hierarchy:
    def __init__(self):
        self.nodes: dict[str, HierarchyNode] = {}
        self.metadata: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.by_evidence: dict[str, str] = {}

    def _add(self, parent, key, kind, label, number, path, location):
        node_id = hashlib.sha256(f"{parent}:{kind}:{key}".encode()).hexdigest()
        if node_id not in self.nodes:
            self.nodes[node_id] = HierarchyNode(node_id, parent, kind, label, number, path, location)
            if number:
                self.metadata[kind, number].append(node_id)
            if parent:
                self.nodes[parent].child_ids.append(node_id)
        return node_id

    def attach(self, chunk) -> str:
        chain = [self._add(None, chunk.document_id, "document", chunk.document_name, None, (), chunk.source_location)]
        for position, heading in enumerate(chunk.heading_path, 1):
            info = heading_info(heading, True)
            if info and info[0] in {"clause", "point"}:
                continue
            kind, number = (info[0], identifier(info[1])) if info else ("heading", None)
            chain.append(self._add(chain[-1], heading, kind, heading, number,
                                   chunk.heading_path[:position], chunk.source_location))
        for kind, number, prefix in (("clause", chunk.clause, "Khoản"), ("point", chunk.point, "Điểm")):
            if number is not None:
                number = identifier(number)
                chain.append(self._add(chain[-1], number, kind, f"{prefix} {number}", number,
                                       chunk.heading_path, chunk.source_location))
        self.by_evidence[chunk.chunk_id] = chain[-1]
        for node in chain:
            self.nodes[node].evidence_ids.append(chunk.chunk_id)
        return chain[-1]

    def ancestors(self, node_id: str | None):
        while node_id:
            node = self.nodes[node_id]
            yield node
            node_id = node.parent_id

    def lookup(self, reference: Reference) -> list[HierarchyNode]:
        last_kind, last_number = reference.levels[-1]
        possible = self.metadata[last_kind, last_number]
        if last_kind == "section":
            possible = [*possible, *self.metadata["subsection", last_number]]
        required = set(reference.levels[:-1])
        out = []
        for node_id in possible:
            chain = {(node.kind, node.number) for node in self.ancestors(node_id)}
            if required <= chain:
                out.append(self.nodes[node_id])
        return out

    def named_scopes(self, question: str) -> dict[str, list[HierarchyNode]]:
        """Resolve a quoted title or an explicit section name within its source tree."""
        normalized = normalized_label(question)
        if not re.search(r'["“«]|\b(?:muc|chuong|section|chapter)\s+', normalized):
            return {}
        targets = {}
        for node in self.nodes.values():
            if node.kind not in {"heading", "section", "subsection", "chapter", "article"}:
                continue
            title = normalized_label(node.label)
            name = re.sub(r"^(?:(?:chapter|section|article|chuong|muc|dieu)\s+)?"
                          r"\d+(?:\.\d+)*[.)]?\s+", "", title)
            names = "|".join(re.escape(value) for value in dict.fromkeys((title, name)) if value)
            if names and re.search(
                rf'["“«](?:{names})["”»]|\b(?:muc|chuong|section|chapter)\s+(?:{names})'
                r'(?=$|[.?,!;:]|\s+(?:of|cua|in|trong|is|does|includes?)\b)', normalized,
            ):
                targets.setdefault(title, []).append(node)
        return targets

    def lookup_topic(self, question: str) -> list[HierarchyNode]:
        """Find explicit heading phrases in an individual lookup."""
        query = " ".join(re.findall(r"\w+", normalized_label(question)))
        matches = []
        for node in self.nodes.values():
            if node.kind not in {"heading", "section", "subsection", "article"}:
                continue
            label = normalized_label(node.label)
            title = re.sub(r"^(?:(?:article|section|subsection|dieu|muc|tieu muc)\s+)?"
                           r"\d+(?:\.\d+)*[a-z]?[.) :–-]+", "", label)
            title = " ".join(re.findall(r"\w+", title))
            if len(title.split()) >= 3 and f" {title} " in f" {query} ":
                matches.append(node)
        return matches

    def scope(self, evidence_id: str, kinds: set[str]) -> HierarchyNode | None:
        return next((node for node in self.ancestors(self.by_evidence.get(evidence_id)) if node.kind in kinds), None)
