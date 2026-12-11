"""Local parsing, source metadata, and transactional document storage."""

import hashlib
import io
import json
import re
import sqlite3
import unicodedata
import uuid
import zipfile
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal

MAX_TEXT = 750_000
MAX_FILE = 16 * 1024 * 1024
SUPPORTED_FILES = ("pdf", "docx", "txt", "md", "markdown", "xlsx")
LEGAL_HEADING = re.compile(
    r"^(phần|chương|tiểu mục|mục|điều|khoản|điểm|part|chapter|subsection|section|article|clause|point)"
    r"\s+(\d+(?:\.\d+)*[a-zđ]?|[ivxlcdm]+|[a-zđ])(?=[. :\-)\t]|$)",
    re.IGNORECASE,
)
KINDS = {
    "phần": "part", "chương": "chapter", "mục": "section", "tiểu mục": "subsection",
    "điều": "article", "khoản": "clause", "điểm": "point",
}
LEVELS = {"part": 1, "chapter": 2, "section": 3, "subsection": 4, "article": 5, "clause": 6, "point": 7}
FIELDS = {"chapter": "chapter", "section": "section", "subsection": "section", "article": "article",
          "clause": "clause", "point": "point"}


def normalized_label(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return " ".join("".join(ch for ch in text if not unicodedata.combining(ch)).split())


def heading_info(text: str, explicit: bool = False) -> tuple[str, str] | None:
    if match := LEGAL_HEADING.match(text):
        kind = match[1].casefold()
        return KINDS.get(kind, kind), match[2]
    if explicit and (match := re.match(r"^(\d+(?:\.\d+)*(?=[.)])|\d+(?:\.\d+)+)[.)]?\s+\S", text)):
        return "section", match[1]
    return None


CHROME_LABELS = re.compile(
    r"^(?:dang (?:nhap|ky|theo doi)|bo theo doi|chia se|tai (?:ve|xuong)|"
    r"in van ban|sao chep lien ket|mo menu|dong menu|menu|trang chu|muc luc|"
    r"xem them|doc tiep|tiep tuc doc|quang cao|cookies?|"
    r"log ?in|sign (?:in|up)|register|share|download|print|menu|navigation|skip to content|"
    r"table of contents|accept (?:all )?cookies|read more)[.!…]*$"
)


def is_chrome_label(text: str) -> bool:
    return bool(CHROME_LABELS.fullmatch(normalized_label(text.strip())))


@dataclass(frozen=True)
class Block:
    text: str
    source_location: str
    page_number: int | None = None
    level: int | None = None
    kind: Literal["text", "list", "table", "code"] = "text"


@dataclass(frozen=True)
class Passage:
    text: str
    source_location: str
    heading_path: tuple[str, ...]
    page_number: int | None = None
    chapter: str | None = None
    section: str | None = None
    article: str | None = None
    clause: str | None = None
    point: str | None = None
    is_heading: bool = False
    kind: Literal["text", "list", "table", "code"] = "text"


def passage_is_heading(passage: Passage) -> bool:
    # Documents stored by the earlier release have no is_heading flag.
    return passage.is_heading or bool(
        passage.heading_path and passage.text.strip() == passage.heading_path[-1].strip()
    )


@dataclass(frozen=True)
class Source:
    document_id: str
    document_name: str
    passages: tuple[Passage, ...]
    url: str | None = None

    @property
    def content_hash(self) -> str:
        payload = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


def text_blocks(text: str, prefix: str = "Dòng", page: int | None = None) -> Iterable[Block]:
    fence = ""
    start = 0
    code = []
    for number, line in enumerate(text.splitlines(), 1):
        marker = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence:
            code.append(line)
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                yield Block("\n".join(code), f"{prefix} {start}–{number}", page, 0, "code")
                fence, code = "", []
            continue
        if marker:
            fence, start, code = marker[1], number, [line]
            continue
        if not line.strip():
            continue
        line = line.strip()
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            yield Block(heading[2], f"{prefix} {number}", page, len(heading[1]))
        else:
            kind = ("table" if line.startswith("|") and line.count("|") >= 2 else
                    "list" if re.match(r"^(?:[-+*]|\d+[.)]|[a-zđ]\))\s+", line, re.I) else "text")
            yield Block(line, f"{prefix} {number}", page, kind=kind)
    if code:
        yield Block("\n".join(code), f"{prefix} {start}–{number}", page, 0, "code")


def source_from_blocks(
    name: str, blocks: Iterable[Block], *, document_id: str | None = None, url: str | None = None
) -> Source:
    heading_stack: list[tuple[int, str, str | None, str | None]] = []
    passages = []
    clause = point = None
    size = 0
    for block in blocks:
        text = block.text.strip("\r\n") if block.kind == "code" else block.text.strip()
        if not text.strip():
            continue
        size += len(text)
        if size > MAX_TEXT:
            raise ValueError(f"Tài liệu vượt giới hạn {MAX_TEXT:,} ký tự.")
        heading = heading_info(text, bool(block.level)) if block.level != 0 else None
        inline_leaf = False
        if heading or block.level:
            kind = heading[0] if heading else None
            level = LEVELS[kind] if kind else block.level
            heading_stack = [item for item in heading_stack if item[0] < level]
            label = text
            if kind in {"clause", "point"} and block.level is None and (marker := LEGAL_HEADING.match(text)):
                inline_leaf = bool(text[marker.end():].strip(" .:–-)"))
                if inline_leaf:
                    label = marker[0]
            heading_stack.append((level, label, FIELDS.get(kind), heading[1] if heading else None))
            if kind == "point":
                point = heading[1]
            else:
                clause = heading[1] if kind == "clause" else None
                point = None
        metadata = {field: value for _, _, field, value in heading_stack if field}
        if not heading and block.level is None and "article" in metadata:
            numbered = re.match(r"^(\d+)[.)]\s+", text)
            lettered = re.match(r"^([a-zđ])\)\s+", text, re.IGNORECASE)
            if numbered:
                clause, point = numbered[1], None
                heading_stack = [item for item in heading_stack if item[0] < LEVELS["clause"]]
            elif lettered and clause:
                point = lettered[1].lower()
                heading_stack = [item for item in heading_stack if item[0] < LEVELS["point"]]
        metadata.pop("clause", None)
        metadata.pop("point", None)
        passages.append(
            Passage(
                text, block.source_location, tuple(item[1] for item in heading_stack),
                block.page_number, clause=clause, point=point, is_heading=bool(heading or block.level) and not inline_leaf,
                kind=block.kind, **metadata
            )
        )
    if not passages:
        raise ValueError("Không tìm thấy văn bản có thể lập chỉ mục. PDF ảnh cần OCR trước.")
    return Source(document_id or uuid.uuid4().hex, name, tuple(passages), url)


def source_from_text(name: str, text: str, **kwargs) -> Source:
    return source_from_blocks(name, text_blocks(text), **kwargs)


def _pdf_blocks(data: bytes) -> Iterable[Block]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("PDF có mật khẩu. Hãy dùng bản đã mở khóa.")
    if len(reader.pages) > 400:
        raise ValueError("Giới hạn PDF là 400 trang mỗi tệp.")
    for number, page in enumerate(reader.pages, 1):
        yield from text_blocks(page.extract_text() or "", f"Trang {number}, dòng", number)


def _docx_blocks(data: bytes) -> Iterable[Block]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(io.BytesIO(data))
    for number, element in enumerate(document.element.body, 1):
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, document)
            style = paragraph.style.name if paragraph.style else ""
            heading = re.fullmatch(r"Heading ([1-9])", style)
            yield Block(paragraph.text, f"Đoạn {number}", level=int(heading[1]) if heading else None)
        elif element.tag.endswith("}tbl"):
            for row_number, row in enumerate(Table(element, document).rows, 1):
                yield Block(" | ".join(cell.text for cell in row.cells), f"Bảng {number}, hàng {row_number}", kind="table")


def _xlsx_blocks(data: bytes) -> Iterable[Block]:
    from openpyxl import load_workbook

    with closing(load_workbook(io.BytesIO(data), read_only=True, data_only=True)) as workbook:
        for sheet in workbook:
            yield Block(sheet.title, f"Sheet {sheet.title}", level=1)
            headers = None
            for number, row in enumerate(sheet.iter_rows(values_only=True), 1):
                values = ["" if cell is None else str(cell) for cell in row]
                if not any(values):
                    continue
                if headers is None:
                    headers = values
                    row_text = " | ".join(values)
                else:
                    row_text = " | ".join(
                        f"{header}: {value}" if header else value
                        for header, value in zip(headers, values) if value
                    )
                yield Block(row_text, f"Sheet {sheet.title}, hàng {number}", kind="table")


def parse_file(name: str, data: bytes, *, document_id: str | None = None) -> Source:
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_FILES or not data or len(data) > MAX_FILE:
        raise ValueError("Chọn một tệp PDF, DOCX, TXT, Markdown hoặc XLSX hợp lệ, tối đa 16 MiB.")
    try:
        if suffix in {"docx", "xlsx"}:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if sum(entry.file_size for entry in archive.infolist()) > 64 * 1024 * 1024:
                    raise ValueError("Tệp Office vượt giới hạn đã giải nén.")
        if suffix in {"txt", "md", "markdown"}:
            text = data.decode("utf-16") if data.startswith((b"\xff\xfe", b"\xfe\xff")) else data.decode("utf-8-sig")
            return source_from_text(name, text, document_id=document_id)
        readers = {"pdf": _pdf_blocks, "docx": _docx_blocks, "xlsx": _xlsx_blocks}
        return source_from_blocks(name, readers[suffix](data), document_id=document_id)
    except (ValueError, ImportError):
        raise
    except Exception as error:
        raise ValueError(f"Không đọc được {name}: {type(error).__name__}.") from error


class KnowledgeBase:
    """Parsed documents remain the source of truth; indexes are derived snapshots."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL
                )
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def list(self) -> list[Source]:
        with closing(self.connect()) as connection:
            rows = connection.execute("SELECT payload FROM documents ORDER BY rowid").fetchall()
        sources = []
        for (payload,) in rows:
            data = json.loads(payload)
            data["passages"] = tuple(
                Passage(**{**block, "heading_path": tuple(block["heading_path"])}) for block in data["passages"]
            )
            sources.append(Source(**data))
        return sources

    def save(self, sources: Iterable[Source]) -> None:
        rows = [(source.document_id, json.dumps(asdict(source), ensure_ascii=False)) for source in sources]
        with closing(self.connect()) as connection, connection:
            connection.executemany(
                "INSERT INTO documents VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                rows,
            )

    def delete(self, document_id: str) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute("DELETE FROM documents WHERE id=?", (document_id,))
