"""Structure-aware parent/child indexing and local hybrid retrieval."""

import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import groupby

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import Client

from .documents import Source, is_chrome_label, normalized_label, passage_is_heading
from .hierarchy import Hierarchy, HierarchyNode, identifier, references
from .query import EXACT_IDENTIFIER, QueryPlan, STOP_WORDS, compound_question, contains_phrase, lexical, surface_plan

OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_BATCH_SIZE = 32
INDEX_VERSION = 3
FAMILY_WINDOW = 1250
SCOPE_UNIT = r"(?:dieu(?!\s+kien\b)|khoan|diem(?!\s+(?:so|chinh|noi bat)\b)|tieu muc|muc|chuong|section)"


def fold(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
        if not unicodedata.combining(char)
    )


def requests_full_scope(question: str) -> bool:
    return bool(re.search(
        r"\b(?:trinh bay|liet ke|trich|chep|neu|cho biet|cho xem|xem|doc|hien thi)\s+(?:toan van|"
        rf"(?:day du|tat ca|toan bo)\s+(?:noi dung(?=$|[.?!;]|\s+(?:cua|trong)\b)|"
        rf"(?:noi dung\s+)?(?:(?:cac|tung|moi)\s+)?{SCOPE_UNIT})|"
        rf"noi dung\s+(?:(?:day du|toan bo)|(?:cua\s+)?(?:tung|moi)\s+{SCOPE_UNIT})|"
        rf"(?:tung|moi)\s+{SCOPE_UNIT}|"
        rf"(?:cac\s+)?{SCOPE_UNIT}\s+day du)\b|"
        r"\b(?:list|show|provide|quote|reproduce|display)\s+(?:"
        r"(?:all|every)\s+(?:the\s+)?(?:articles?|clauses?|sections?|chapters?|points?)|"
        r"(?:the\s+)?(?:full|complete|entire)\s+(?:text|contents?|articles?|sections?|chapters?)|"
        r"(?:the\s+)?(?:article|section|chapter)\s+(?:\d+(?:\.\d+)*[a-z]?|[^.!?]+?)\s+in full)\b",
        fold(question),
    ))


def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class IndexSettings:
    embedding_model: str = "embeddinggemma"
    embedding_digest: str = ""
    chunk_size: int = 650
    overlap: int = 100

    def __post_init__(self):
        if not 200 <= self.chunk_size <= 1600 or not 0 <= self.overlap < self.chunk_size:
            raise ValueError("Chunk phải dài 200–1.600 ký tự và overlap nhỏ hơn kích thước chunk.")


@dataclass(frozen=True)
class EvidenceChunk:
    document_id: str
    document_name: str
    chunk_id: str
    parent_chunk_id: str | None
    heading_path: tuple[str, ...]
    chapter: str | None
    section: str | None
    article: str | None
    clause: str | None
    point: str | None
    page_number: int | None
    source_location: str
    content_hash: str
    text: str
    url: str | None
    body: str = ""
    parent_id: str | None = None
    child_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rejection:
    chunk_id: str
    source_location: str
    reason: str


def quality_issue(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if re.search(r"\w", line)]
    if not lines:
        return "no-substantive-text"
    if all(is_chrome_label(line) for line in lines):
        return "interface-only"
    return None


def build_chunks(sources: list[Source], settings: IndexSettings, boundaries=None, rejections=None):
    rejections = rejections if rejections is not None else []
    parent_size = max(1200, min(settings.chunk_size * 3, 2200))
    split_parent = RecursiveCharacterTextSplitter(chunk_size=parent_size, chunk_overlap=settings.overlap)
    split_child = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.overlap)
    parents = {}
    children = []
    seen = set()
    for source in sources:
        boundaries_for_doc = (boundaries or {}).get(source.document_id, set())
        topic = 0
        tagged = []
        for position, passage in enumerate(source.passages):
            if position in boundaries_for_doc:
                topic += 1
            tagged.append((topic, passage))
        groups = groupby(
            tagged, lambda row: (
                row[0], row[1].heading_path, row[1].page_number, row[1].chapter,
                row[1].section, row[1].article, row[1].clause, row[1].point, row[1].kind == "code"
            )
        )
        for key, rows in groups:
            blocks = []
            for _, passage in rows:
                issue = "heading-only" if passage_is_heading(passage) else quality_issue(passage.text)
                if issue:
                    rejections.append(Rejection(
                        stable_id(f"{source.document_id}:{passage.source_location}:{passage.text}"),
                        passage.source_location, issue,
                    ))
                else:
                    blocks.append(passage)
            if not blocks:
                continue
            _, heading, page, chapter, section, article, clause, point, code = key
            entire = "\n".join(block.text for block in blocks)
            locations = blocks[0].source_location
            if blocks[-1].source_location != locations:
                locations = f"{locations} – {blocks[-1].source_location}"
            header = "\n".join(heading)[-500:]
            parts = [entire] if code and len(entire) <= parent_size else split_parent.split_text(entire)
            for part in parts:
                content = f"{header}\n{part}" if header and not part.startswith(header) else part
                if header and part.startswith(heading[-1]):
                    # Keep the parent headings without repeating the immediate heading.
                    ancestors = "\n".join(heading[:-1])[-400:]
                    content = f"{ancestors}\n{part}" if ancestors else part
                identity = (source.document_id, key, stable_id(content))
                if identity in seen:
                    continue
                seen.add(identity)
                parent_id = stable_id(repr(identity))
                shared = (heading, chapter, section, article, clause, point, page, locations)
                parents[parent_id] = EvidenceChunk(
                    source.document_id, source.document_name, parent_id, None, *shared,
                    stable_id(content), content, source.url, body=part,
                )
                child_ids = []
                for number, child in enumerate(split_child.split_text(part)):
                    child_id = stable_id(f"{parent_id}:{number}:{child}")
                    child_ids.append(child_id)
                    children.append(EvidenceChunk(
                        source.document_id, source.document_name, child_id, parent_id, *shared,
                        stable_id(child), child, source.url, body=child, parent_id=parent_id,
                    ))
                parents[parent_id] = replace(parents[parent_id], child_ids=tuple(child_ids))
    return parents, children


def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", fold(text))


class SparseIndex:
    def __init__(self, texts: list[str]):
        self.postings = defaultdict(list)
        self.lengths = []
        for index, text in enumerate(texts):
            words = tokens(text)
            self.lengths.append(len(words))
            for term, count in Counter(words).items():
                self.postings[term].append((index, count))
        self.average = max(1, sum(self.lengths) / max(1, len(texts)))

    def rank(self, query: str, allowed: set[int], limit: int) -> list[tuple[int, float]]:
        scores = defaultdict(float)
        for term in set(tokens(query)):
            posting = self.postings.get(term, [])
            if not posting:
                continue
            weight = math.log1p((len(self.lengths) - len(posting) + 0.5) / (len(posting) + 0.5))
            for position, frequency in posting:
                if position in allowed:
                    norm = 1.5 * (0.25 + 0.75 * self.lengths[position] / self.average)
                    scores[position] += weight * (2.5 * frequency / (frequency + norm))
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]


def normalized_matrix(vectors) -> np.ndarray:
    matrix = np.array(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Ollama trả embedding không hợp lệ.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Ollama trả vector embedding rỗng.")
    return matrix / norms


def embedding_input(source: EvidenceChunk) -> str:
    heading = " > ".join(source.heading_path)[-350:]
    path = f"{source.document_name}\n{heading}" if heading else source.document_name
    return f"{path}\n{source.text}"


def semantic_boundaries(sources: list[Source], client: Client, model: str) -> dict[str, set[int]]:
    """Use adjacent embedding similarity for short collections of unheaded prose paragraphs."""
    boundaries = {}
    for source in sources:
        blocks = source.passages
        if not 4 <= len(blocks) <= 64 or any(
            block.heading_path or block.page_number or not 110 <= len(block.text) <= 800 for block in blocks
        ):
            continue
        vectors = []
        for start in range(0, len(blocks), EMBED_BATCH_SIZE):
            texts = [block.text for block in blocks[start : start + EMBED_BATCH_SIZE]]
            vectors.extend(client.embed(model, texts, truncate=False).embeddings)
        matrix = normalized_matrix(vectors)
        if len(matrix) != len(blocks):
            raise ValueError("Số vector phân đoạn không khớp nội dung.")
        similarity = np.sum(matrix[:-1] * matrix[1:], axis=1)
        threshold = min(0.55, float(np.median(similarity)) - 0.16)
        boundaries[source.document_id] = {
            int(position) + 1 for position in np.flatnonzero(similarity < threshold)
        }
    return boundaries


@dataclass
class SearchHit:
    chunk: EvidenceChunk
    dense: float | None = None
    sparse: float | None = None
    fused: float = 0.0
    rerank: int | None = None
    expansion: str = ""
    members: tuple[EvidenceChunk, ...] = ()
    required: bool = False
    dense_rank: int | None = None
    sparse_rank: int | None = None
    focus_score: float = 0.0
    neural_score: float | None = None
    scope: str = "unknown"
    scope_quote: str = ""


def decompose(question: str) -> list[str]:
    # Split only when the following phrase begins another question.
    pieces = re.split(
        r"\s*(?:;\s*(?:(?:and|và)\s+)?|,?\s+(?:và|and)\s+(?=(?:ai|bao nhiêu|bao lâu|"
        r"khi nào|ở đâu|thời hạn|phải|mức|cần ai|what|which|where|when|how|who)\b))\s*",
        question, maxsplit=2, flags=re.IGNORECASE,
    )
    return [question, *(piece.strip(" ?") for piece in pieces if piece.strip(" ?"))] if len(pieces) > 1 else [question]


@dataclass(frozen=True)
class SearchFilters:
    document_ids: tuple[str, ...] = ()
    chapter: str = ""
    article: str = ""

    def accepts(self, chunk: EvidenceChunk) -> bool:
        return (
            (not self.document_ids or chunk.document_id in self.document_ids)
            and (not self.chapter or fold(chunk.chapter or "") == fold(self.chapter))
            and (not self.article or fold(chunk.article or "") == fold(self.article))
        )


@dataclass
class SearchTrace:
    queries: list[str] = field(default_factory=list)
    hits: list[SearchHit] = field(default_factory=list)
    rerank_status: str = ""
    rerank_tokens: tuple[int, int] = (0, 0)
    exact_references: list[str] = field(default_factory=list)
    missing_references: list[str] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)
    expansion_omitted: int = 0
    candidates: list[SearchHit] = field(default_factory=list)
    stages: dict[str, list[SearchHit]] = field(default_factory=dict)
    plan: QueryPlan | None = None
    focus_anchor: str = ""
    need_rankings: dict[str, list[str]] = field(default_factory=dict)
    need_anchors: dict[str, str] = field(default_factory=dict)
    need_sources: dict[str, list[str]] = field(default_factory=dict)
    need_headings: dict[str, str] = field(default_factory=dict)
    primary_ranking: list[str] = field(default_factory=list)
    section_passages: int = 0


class HybridIndex:
    def __init__(self, sources: list[Source], settings: IndexSettings, client: Client, progress=None):
        self.settings = settings
        self.signature = self.fingerprint(sources, settings)
        self.sources = {source.document_id: source for source in sources}
        boundaries = semantic_boundaries(sources, client, settings.embedding_model)
        self.rejections: list[Rejection] = []
        parents, children = build_chunks(sources, settings, boundaries, self.rejections)
        if not children:
            raise ValueError("Chưa có nội dung để lập chỉ mục.")
        texts = [embedding_input(chunk) for chunk in children]
        vectors = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            output = client.embed(settings.embedding_model, batch, truncate=False)
            if len(output.embeddings) != len(batch):
                raise ValueError("Số vector embedding không khớp với số đoạn.")
            vectors.append(normalized_matrix(output.embeddings))
            if progress:
                progress(start + len(batch), len(texts))
        self.vectors = np.concatenate(vectors, axis=0)
        self.sparse = SparseIndex(texts)
        self.parents = parents
        self.children = children
        self.hierarchy = Hierarchy()
        self.children_by_id = {child.chunk_id: child for child in children}
        self.source_positions = {child.chunk_id: position for position, child in enumerate(children)}
        for parent_id, parent in list(parents.items()):
            node_id = self.hierarchy.attach(parent)
            parents[parent_id] = replace(parent, parent_id=node_id)

    @staticmethod
    def fingerprint(sources: list[Source], settings: IndexSettings):
        return INDEX_VERSION, settings, tuple(sorted(source.content_hash for source in sources))

    def order_context(self, hits: list[SearchHit]) -> list[SearchHit]:
        """Keep ranking slots across documents and restore reading order within each document."""
        by_document = defaultdict(list)
        for hit in hits:
            by_document[hit.chunk.document_id].append(hit)
        ordered = {}
        for document, group in by_document.items():
            ordered[document] = iter(sorted(group, key=lambda hit: self.source_positions.get(
                next(iter(hit.chunk.child_ids), hit.chunk.chunk_id), len(self.children),
            )))
        return [next(ordered[hit.chunk.document_id]) for hit in hits]

    def _pack_family(self, node: HierarchyNode, allowed: set[str], expansion: str) -> list[SearchHit]:
        candidates = (self.parents[key] for key in node.evidence_ids if key in allowed)
        grouped = groupby(candidates, lambda chunk: (chunk.document_id, chunk.article, chunk.clause, chunk.page_number))
        windows = []
        for _, group in grouped:
            batch = []
            length = 0
            for chunk in group:
                size = len(chunk.body or chunk.text)
                if batch and length + size > FAMILY_WINDOW:
                    windows.append(self._bundle(node, batch, expansion))
                    batch, length = [], 0
                batch.append(chunk)
                length += size
            if batch:
                windows.append(self._bundle(node, batch, expansion))
        return windows

    def _bundle(self, node: HierarchyNode, batch: list[EvidenceChunk], expansion: str) -> SearchHit:
        first, last = batch[0], batch[-1]
        body = "\n".join(chunk.body or chunk.text for chunk in batch)
        heading = first.heading_path[-1] if first.heading_path else ""
        text = f"{heading}\n{body}" if heading and not body.startswith(heading) else body
        child_ids = tuple(child_id for chunk in batch for child_id in chunk.child_ids)
        location = first.source_location if first.source_location == last.source_location else (
            f"{first.source_location.split(' – ')[0]} – {last.source_location.split(' – ')[-1]}"
        )
        article = self.hierarchy.scope(first.chunk_id, {"article", "section", "subsection"})
        clause_node = self.hierarchy.scope(first.chunk_id, {"clause"})
        parent_id = clause_node.node_id if clause_node else article.node_id if article else node.node_id
        evidence = replace(
            first, chunk_id=stable_id("window:" + ":".join(chunk.chunk_id for chunk in batch)),
            text=text, content_hash=stable_id(text), body=body, child_ids=child_ids, parent_id=parent_id,
            point=first.point if all(chunk.point == first.point for chunk in batch) else None,
            source_location=location,
        )
        return SearchHit(evidence, expansion=expansion, members=tuple(self.children_by_id[key] for key in child_ids))

    def _exact_search(self, query: str, filters: SearchFilters, limit: int, supplementary: bool) -> SearchTrace | None:
        requested = [(ref.label, ref.levels[-1][0], self.hierarchy.lookup(ref)) for ref in references(query)]
        if not requested:
            requested = [(label, nodes[0].kind, nodes) for label, nodes in self.hierarchy.named_scopes(query).items()]
        if not requested:
            return None
        trace = SearchTrace([query], exact_references=[label for label, _, _ in requested])
        allowed = {key for key, chunk in self.parents.items() if filters.accepts(chunk)}
        groups = []
        basic = normalized_label(query)
        full_scope = requests_full_scope(query)
        overview = bool(re.search(r"noi dung gi|quy dinh gi|noi ve|tom tat|quy dinh the nao|what (?:does|is)|summar", basic))
        for label, kind, nodes in requested:
            windows = [
                window for node in nodes
                for window in self._pack_family(node, allowed, f"exact · {label} · {node.kind}")
            ]
            if not windows:
                trace.missing_references.append(label)
                continue
            if not full_scope and (not overview or kind in {"chapter", "section", "subsection"}):
                terms = set(tokens(query))
                windows.sort(key=lambda hit: -len(terms & set(tokens(hit.chunk.body))))
            # Give each explicitly named scope a slot before adding its related clauses.
            windows[0].required = True
            groups.append(windows)
        seen = set()
        for position in range(max((len(group) for group in groups), default=0)):
            for group in groups:
                if position >= len(group):
                    continue
                hit = group[position]
                if hit.chunk.chunk_id not in seen:
                    trace.hits.append(hit)
                    seen.add(hit.chunk.chunk_id)
        cap = min(16, max(limit + 4 + (2 if supplementary else 0), len(groups)))
        trace.expansion_omitted = max(0, len(trace.hits) - cap)
        trace.rejections.extend(
            Rejection(hit.chunk.chunk_id, hit.chunk.source_location, "scope-window-cap")
            for hit in trace.hits[cap:]
        )
        trace.hits = trace.hits[:cap]
        return trace

    def full_section(self, question: str, filters: SearchFilters) -> SearchTrace | None:
        """Read the original ordered passages below each exact heading in scope."""
        requested = references(question)
        if any(reference.levels[-1][0] == "point" for reference in requested):
            return None
        targets = {reference.label: self.hierarchy.lookup(reference) for reference in requested}
        normalized = normalized_label(question)
        if not targets:
            targets = self.hierarchy.named_scopes(question)
        if not targets:
            return None

        trace = SearchTrace([question], exact_references=list(targets))
        selected = {}
        document_codes = set(re.findall(r"\b\d+/\d{4}/[\w-]+", normalized))
        for label, nodes in targets.items():
            matching = []
            for node in nodes:
                parent = self.parents[node.evidence_ids[0]]
                if filters.document_ids and parent.document_id not in filters.document_ids:
                    continue
                source = self.sources[parent.document_id]
                codes = set(re.findall(r"\b\d+/\d{4}/[\w-]+", normalized_label(source.document_name)))
                if codes and document_codes and not document_codes.intersection(codes):
                    continue
                passages = {
                    (source.document_id, position): passage for position, passage in enumerate(source.passages)
                    if passage.heading_path[:len(node.heading_path)] == node.heading_path
                    and (node.kind != "clause" or identifier(passage.clause or "") == node.number)
                }
                if passages and all(
                    (not filters.chapter or identifier(p.chapter or "") == identifier(filters.chapter))
                    and (not filters.article or identifier(p.article or "") == identifier(filters.article))
                    for p in passages.values()
                ):
                    matching.append(passages)
            if len(matching) != 1:
                trace.missing_references.append(f"{label} (nhiều phạm vi phù hợp)" if matching else label)
                continue
            selected.update(matching[0])

        trace.section_passages = len(selected)
        for (document_id, *_), rows in groupby(
            sorted(selected.items()),
            key=lambda row: (row[0][0], row[1].heading_path, row[1].clause, row[1].page_number),
        ):
            source = self.sources[document_id]
            members = tuple(
                EvidenceChunk(document_id, source.document_name, stable_id(f"section:{document_id}:{position}"),
                              None, p.heading_path, p.chapter, p.section, p.article, p.clause, p.point,
                              p.page_number, p.source_location, stable_id(p.text), p.text, source.url, body=p.text)
                for (_, position), p in rows
            )
            first, last = members[0], members[-1]
            body = "\n".join(member.text for member in members)
            location = first.source_location if len(members) == 1 else f"{first.source_location} – {last.source_location}"
            chunk = replace(first, chunk_id=stable_id("section-window:" + first.chunk_id),
                            text=body, body=body, content_hash=stable_id(body), source_location=location,
                            point=first.point if all(member.point == first.point for member in members) else None)
            trace.hits.append(SearchHit(chunk, expansion="exact section", members=members, required=True))
        return trace

    def scope_for(self, hit: SearchHit) -> HierarchyNode | None:
        return self.hierarchy.scope(hit.chunk.chunk_id, {"clause", "article", "section", "subsection", "heading"})

    def adjacent_scope_windows(self, hits: list[SearchHit], filters: SearchFilters) -> list[SearchHit]:
        """Read a bounded set of related rules from the leading matched scopes."""
        allowed = {key for key, parent in self.parents.items() if filters.accepts(parent)}
        scopes = {}
        for hit in hits[:3]:
            node = next((node for node in self.hierarchy.ancestors(hit.chunk.parent_id)
                         if node.kind in {"article", "section", "subsection"}), None)
            if node:
                scopes[node.node_id] = node
        return [window for node in scopes.values()
                for window in self._pack_family(node, allowed, f"related · {node.label}")[:6]]

    def scope_lead(self, hit: SearchHit) -> str:
        node = self.scope_for(hit)
        return self.parents[node.evidence_ids[0]].body if node and node.evidence_ids else hit.chunk.body

    def scope_text(self, hit: SearchHit) -> str:
        chunk = hit.chunk
        heading = " > ".join(chunk.heading_path[-2:])
        parts = [heading, self.scope_lead(hit)[:420], chunk.body[:360]]
        return "\n".join(dict.fromkeys(part for part in parts if part))

    def _focus(self, query: str, trace: SearchTrace):
        plan = trace.plan or surface_plan(query)
        if not trace.candidates:
            return
        texts = [self.scope_text(hit) for hit in trace.candidates]
        scope_tokens = [lexical(text) for text in texts]
        query_tokens = lexical(query)
        actor_tokens = {token for actor in plan.actors for token in lexical(actor)}
        ngrams = {
            query_tokens[start : start + length]
            for length in range(3, 6) for start in range(len(query_tokens) - length + 1)
            if query_tokens[start] not in STOP_WORDS | actor_tokens
            and query_tokens[start + length - 1] not in STOP_WORDS | actor_tokens
        }
        heads = [lexical(" ".join(hit.chunk.heading_path[-2:])) for hit in trace.candidates]
        proof = {phrase: sum(contains_phrase(head, phrase) for head in heads) for phrase in ngrams}
        anchored = [phrase for phrase in ngrams if proof[phrase] and any(
            contains_phrase(head, phrase) for head in heads[:6]
        )]
        explicit = [lexical(entity) for entity in plan.entities if len(lexical(entity)) >= 2
                    and any(contains_phrase(head, entity) for head in heads[:8])]
        # Prefer the longest well-supported query n-gram. Everything is derived
        # from the query and candidate headings rather than a domain glossary.
        if explicit or anchored:
            phrase = max(explicit or anchored,
                         key=lambda item: (len(item), -proof.get(item, 0), item))
            trace.focus_anchor = " ".join(phrase)
        important = {token for token in query_tokens if token not in STOP_WORDS and token not in actor_tokens}
        best_rrf = max((item.fused for item in trace.candidates), default=0) or 1.0
        identifiers = {item.casefold() for item in EXACT_IDENTIFIER.findall(query)}
        for hit, text_tokens in zip(trace.candidates, scope_tokens):
            overlap = len(important.intersection(text_tokens)) / max(1, len(important))
            topic = bool(trace.focus_anchor and contains_phrase(text_tokens, trace.focus_anchor))
            audience = any(contains_phrase(text_tokens, actor) for actor in plan.actors)
            action = sum(contains_phrase(text_tokens, part) for part in plan.actions)
            exact = identifiers.intersection(item.casefold() for item in EXACT_IDENTIFIER.findall(hit.chunk.text))
            hit.focus_score = (hit.fused / best_rrf + 0.40 * overlap + 0.50 * topic + 0.14 * audience
                               + 0.08 * action + 0.35 * bool(exact))
        trace.hits = sorted(trace.candidates, key=lambda hit: -hit.focus_score)
        trace.stages["focus"] = list(trace.hits)

    def assemble(self, trace: SearchTrace, filters: SearchFilters, limit: int, *, focused: bool = True) -> SearchTrace:
        if trace.exact_references:
            return trace
        allowed = {key for key, chunk in self.parents.items() if filters.accepts(chunk)}
        chosen = []
        selected = set()
        considered = set()
        selected_sources = {}
        scope_cache: dict[str, list[SearchHit]] = {}
        plan = trace.plan or QueryPlan()
        use_anchor = (
            focused and trace.focus_anchor
            and not (plan.needs or len(plan.outputs) > 1)
            and not compound_question(trace.queries[0] if trace.queries else "")
            and all(contains_phrase(subquery, trace.focus_anchor) for subquery in plan.subqueries)
        )
        has_anchor = any(contains_phrase(self.scope_text(hit), trace.focus_anchor)
                         and hit.scope != "conflict" for hit in trace.hits[:limit])

        def add(hit: SearchHit, topic_node: HierarchyNode | None = None) -> bool:
            candidate = hit.chunk
            if candidate.chunk_id in considered:
                return False
            considered.add(candidate.chunk_id)
            if focused and hit.scope == "conflict":
                reason = "incompatible-scope"
            elif use_anchor and has_anchor and not contains_phrase(self.scope_text(hit), trace.focus_anchor):
                reason = "different-topic-anchor"
            elif selected.intersection(candidate.child_ids):
                reason = "covered-by-parent"
            elif len(chosen) >= limit:
                reason = "outside-final-context-window"
            else:
                reason = ""
            if reason:
                trace.rejections.append(Rejection(candidate.chunk_id, candidate.source_location, reason))
                return False
            node = self.scope_for(hit)
            item = hit
            if topic_node and candidate.chunk_id in topic_node.evidence_ids:
                batch = []
                length = 0
                for key in topic_node.evidence_ids:
                    if key not in allowed or selected.intersection(self.parents[key].child_ids):
                        continue
                    parent = self.parents[key]
                    if length + len(parent.body) > 1800:
                        break
                    batch.append(parent)
                    length += len(parent.body) + 1
                if len(batch) > 1:
                    item = self._bundle(topic_node, batch, f"heading · {topic_node.label}")
                    item.chunk = replace(item.chunk, clause=None, point=None, parent_id=topic_node.node_id)
                    selected_sources.update((parent.chunk_id, item.chunk.chunk_id) for parent in batch)
            # Expand only the matched clause or section. Do not pull an
            # adjacent clause with a different audience just to fill Top-K.
            if item is hit and node and len(node.evidence_ids) > 1 and node.kind in {"clause", "section", "subsection"}:
                if node.node_id not in scope_cache:
                    scope_cache[node.node_id] = self._pack_family(node, allowed, f"semantic parent · {node.label}")
                candidates = scope_cache[node.node_id]
                if packed := next((window for window in candidates
                                   if not selected.intersection(window.chunk.child_ids)
                                   and set(window.chunk.child_ids).intersection(candidate.child_ids)), None):
                    item = replace(hit, chunk=packed.chunk, expansion=packed.expansion, members=packed.members)
            selected.update(item.chunk.child_ids)
            chosen.append(item)
            selected_sources[candidate.chunk_id] = item.chunk.chunk_id
            return True

        hits_by_id = {hit.chunk.chunk_id: hit for hit in trace.hits}
        if limit > len(trace.need_rankings):
            for chunk_id in trace.primary_ranking:
                if chunk_id in hits_by_id and add(hits_by_id[chunk_id]):
                    break
        for need, ranking in trace.need_rankings.items():
            if len(chosen) >= limit:
                break
            topic_node = self.hierarchy.nodes.get(trace.need_headings.get(need))
            for chunk_id in ranking:
                if chunk_id in hits_by_id and add(hits_by_id[chunk_id], topic_node):
                    break
        for hit in trace.hits:
            add(hit)
        trace.need_sources = {need: [selected_sources[key] for key in ranking if key in selected_sources]
                              for need, ranking in trace.need_rankings.items()}
        trace.hits = chosen
        return trace

    def search(
        self, query: str, client: Client, filters: SearchFilters, *, limit: int,
        hybrid: bool = True, supplementary: bool = False, candidate_k: int = 40,
        mode: str | None = None, plan: QueryPlan | None = None, defer_context: bool = False,
        focused: bool = True,
    ) -> SearchTrace:
        if not plan or not (plan.needs and len(plan.outputs) > 1):
            exact = self._exact_search(query, filters, limit, supplementary)
            if exact is not None:
                return exact
        allowed = {i for i, child in enumerate(self.children) if filters.accepts(child)}
        if not allowed:
            return SearchTrace([query])
        mode = mode or ("hybrid" if hybrid else "dense")
        if mode not in {"dense", "bm25", "hybrid"} or not 1 <= candidate_k <= 100:
            raise ValueError("Chế độ retrieval hoặc số lượng ứng viên không hợp lệ.")
        plan = plan or surface_plan(query, decompose(query)[1:] if hybrid else ())
        need_queries = tuple(need.question for need in plan.needs) or plan.subqueries
        include_original = not plan.needs or len(plan.outputs) > 1 or len(plan.subqueries) > 1
        queries = list(dict.fromkeys((
            *((query,) if include_original else ()), *need_queries, *(plan.expansions if supplementary else ()),
        )))[:6]
        vectors = (
            normalized_matrix(client.embed(self.settings.embedding_model, queries, truncate=False).embeddings)
            if mode != "bm25" else None
        )
        if vectors is not None and vectors.shape != (len(queries), self.vectors.shape[1]):
            raise ValueError("Embedding hiện tại khác index. Hãy lập chỉ mục lại.")
        grouped: dict[str, SearchHit] = {}
        rejected: dict[str, Rejection] = {}
        ranks: dict[str, list[SearchHit]] = defaultdict(list)
        need_hits: dict[str, list[SearchHit]] = {}
        need_anchors = {}
        need_headings = {}
        primary_hits = []
        for turn, question in enumerate(queries):
            is_primary = question == query and bool(plan.needs and (plan.given_facts or plan.numbers))
            bucket: dict[str, SearchHit] | None = {} if is_primary or question in need_queries and question != query else None
            exact_parent_ids = set()
            if bucket is not None and not is_primary:
                nodes = [node for reference in references(question) for node in self.hierarchy.lookup(reference)]
                nodes = nodes or self.hierarchy.lookup_topic(question)
                nodes = [node for node in nodes if any(filters.accepts(self.parents[key]) for key in node.evidence_ids)]
                if len(nodes) == 1:
                    need_headings[question] = nodes[0].node_id
                for node in nodes:
                    for parent_id in node.evidence_ids[:4]:
                        parent = self.parents[parent_id]
                        if filters.accepts(parent):
                            exact_parent_ids.add(parent_id)
                            first_child = self.children_by_id[parent.child_ids[0]]
                            grouped.setdefault(parent_id, SearchHit(parent, fused=1 / 61, members=(first_child,)))
                            bucket[parent_id] = SearchHit(parent, fused=1 / 61, sparse=1.0, members=(first_child,))
            dense = []
            if vectors is not None:
                scores = self.vectors @ vectors[turn]
                dense = [(i, float(scores[i])) for i in sorted(allowed, key=lambda i: (-scores[i], i))]
            sparse = self.sparse.rank(question, allowed, len(allowed)) if mode != "dense" else []
            for rank_type, ranking in (("dense", dense), ("sparse", sparse)):
                seen_parents = set()
                for index, raw_score in ranking:
                    parent_id = self.children[index].parent_chunk_id
                    candidate = self.parents[parent_id]
                    if issue := quality_issue(candidate.body):
                        rejected[parent_id] = Rejection(parent_id, candidate.source_location, issue)
                        continue
                    if parent_id in seen_parents:
                        continue
                    seen_parents.add(parent_id)
                    hit = grouped.setdefault(parent_id, SearchHit(
                        candidate, members=(self.children[index],),
                    ))
                    previous = getattr(hit, rank_type)
                    setattr(hit, rank_type, raw_score if previous is None else max(previous, raw_score))
                    rank = len(seen_parents)
                    hit.fused += (1.0 if plan.needs or turn == 0 else 0.55) / (60 + rank)
                    if bucket is not None:
                        local = bucket.setdefault(parent_id, SearchHit(candidate, members=(self.children[index],)))
                        setattr(local, rank_type, raw_score)
                        local.fused += 1 / (60 + rank)
                    if turn == 0:
                        attr = "dense_rank" if rank_type == "dense" else "sparse_rank"
                        setattr(hit, attr, rank)
                        ranks["vector" if rank_type == "dense" else "bm25"].append(replace(hit))
                    if rank >= candidate_k:
                        break
            if bucket is not None:
                candidates = sorted((hit for hit in bucket.values() if hit.sparse is not None or (hit.dense or 0) > 0),
                                    key=lambda hit: -hit.fused)
                local_trace = SearchTrace([question], candidates.copy(), candidates=candidates)
                if focused and mode == "hybrid":
                    self._focus(question, local_trace)
                if is_primary:
                    primary_hits = local_trace.hits[:3]
                else:
                    need_hits[question] = sorted(local_trace.hits, key=lambda hit: hit.chunk.chunk_id not in exact_parent_ids)
                    need_anchors[question] = local_trace.focus_anchor
        ordered = sorted(grouped.values(), key=lambda hit: -hit.fused)
        unique_text = {}
        unique = []
        for hit in ordered:
            digest = hit.chunk.content_hash
            if digest not in unique_text:
                unique_text[digest] = hit.chunk.chunk_id
                unique.append(hit)
            else:
                rejected[hit.chunk.chunk_id] = Rejection(
                    hit.chunk.chunk_id, hit.chunk.source_location, "duplicate-content"
                )
        need_rankings = {need: list(dict.fromkeys(unique_text[hit.chunk.content_hash] for hit in hits))
                         for need, hits in need_hits.items()}
        primary_ranking = list(dict.fromkeys(unique_text[hit.chunk.content_hash] for hit in primary_hits))
        reserved = dict.fromkeys(ranking[position] for position in range(3)
                                 for ranking in need_rankings.values() if position < len(ranking))
        candidate_ids = list(dict.fromkeys((*primary_ranking, *reserved,
                                          *(hit.chunk.chunk_id for hit in unique))))[:candidate_k]
        shortlist = sorted((grouped[key] for key in candidate_ids), key=lambda hit: -hit.fused)
        stages = {**ranks, "rrf": list(shortlist)}
        trace = SearchTrace(queries, list(shortlist), rejections=list(rejected.values()),
                            candidates=shortlist, stages=stages, plan=plan,
                            need_rankings=need_rankings, need_anchors=need_anchors, need_headings=need_headings,
                            primary_ranking=primary_ranking)
        if focused and mode == "hybrid" and not plan.needs:
            self._focus(query, trace)
        return trace if defer_context else self.assemble(trace, filters, limit, focused=focused and mode == "hybrid")
