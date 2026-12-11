"""Extract the public document body and retain addressable HTML blocks."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag

from .documents import Block, LEGAL_HEADING, heading_info, is_chrome_label, normalized_label

BODY_SELECTORS = (
    "[itemprop='articleBody']", ".the-document-body", ".document-body",
    "#document-body", ".document-content", "#document-content", "main",
    "[role='main']", "article",
)
CHROME_TAGS = {
    "script", "style", "template", "noscript", "iframe", "nav", "footer", "aside",
    "dialog", "button", "form", "input", "select", "svg",
}
CHROME_ROLES = {"navigation", "banner", "contentinfo", "complementary", "dialog", "toolbar", "menu"}
CHROME_CLASSES = re.compile(
    r"(?:^|[\s_-])(?:navbar|navigation|nav|menu|breadcrumbs?|sidebar|toolbar|"
    r"popup|modal|cookie-banner|share|social|download|advertisement|advert|tooltip|footer|"
    r"topbar|site-header|dropdown|paywall-overlay|"
    r"login|register|watch|follow|summary|related|muc-luc|toc|recommenda\w*)"
    r"(?:$|[\s_-])", re.IGNORECASE
)
SUMMARY_AREA = re.compile(r"(?:^|[\s_-])(?:summary|abstract|overview|tom-tat|tomtat)(?:$|[\s_-])", re.I)
ACCESS_GATE = re.compile(
    r"(?:dang nhap|dang ky|thanh toan|mua goi)\s+(?:(?:tai khoan|hoi vien)\s+)?"
    r"(?:de\s+)?(?:xem|doc)\s+(?:tiep|toan van|day du|noi dung|phan con lai)|"
    r"(?:sign in|log in|subscribe|purchase access) to (?:continue reading|read the full|view the full|read this)",
)
DECLARED_ARTICLES = re.compile(
    r"(?:bo luat|van ban|dao luat|bo quy tac)(?: nay)?\s+(?:bao gom|gom|co)\s+"
    r"(?:\d+\s+(?:phan|chuong|muc)\s*(?:[,;]|\bva\b)\s*)*(\d{1,4})\s+dieu\b"
)
CONTAINERS = {"address", "article", "blockquote", "dd", "div", "dl", "dt", "fieldset", "figcaption",
              "figure", "main", "p", "pre", "section", "table", "ul", "ol", "li",
              "h1", "h2", "h3", "h4", "h5", "h6"}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


@dataclass
class HtmlExtraction:
    title: str | None
    blocks: list[Block]
    root_selector: str
    removed: dict[str, int]
    declared_articles: int | None
    observed_articles: int


def _short_text(value: str) -> str:
    return " ".join(value.replace("\u00a0", " ").split())


def _identity(tag: Tag) -> str:
    return " ".join([str(tag.get("id", "")), *(tag.get("class", []))])


def _hidden(tag: Tag) -> bool:
    return bool(tag.has_attr("hidden") or tag.get("aria-hidden") == "true" or re.search(
        r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", tag.get("style", ""), re.I
    ))


def _nav_reason(tag: Tag) -> str | None:
    if _hidden(tag):
        return "hidden"
    if tag.name in CHROME_TAGS or tag.get("role") in CHROME_ROLES:
        return tag.name if tag.name in CHROME_TAGS else str(tag.get("role"))
    # Office styles and CSS classes such as document-body or menu-item do not
    # imply that adjacent content has to be removed.
    if CHROME_CLASSES.search(_identity(tag)):
        return "interface-selector"
    if tag.name in {"a", "span", "label", "small"} and is_chrome_label(tag.get_text(" ", strip=True)):
        return "interface-label"
    return None


def _outline_headings(soup: BeautifulSoup) -> set[str]:
    numbers = set()
    for item in soup.select("[role='doc-toc'], .table-of-contents, #toc, .muc-luc, .document-toc"):
        # Only an explicit outline of internal anchors is a coverage signal.
        for link in item.select("a[href^='#']"):
            info = heading_info(_short_text(link.get_text(" ", strip=True)))
            if info and info[0] == "article":
                numbers.add(info[1].casefold())
    return numbers if len(numbers) >= 3 else set()


def _emit_blocks(root: Tag, removed: Counter) -> list[Block]:
    blocks = []

    def add(text: str, anchor: str | None, level: int | None = None, *, kind="text"):
        text = text.strip("\r\n") if kind == "code" else _short_text(text)
        if not text.strip():
            return
        if kind != "code" and is_chrome_label(text):
            removed["standalone-interface-label"] += 1
            return
        place = f"HTML #{anchor}, khối {len(blocks) + 1}" if anchor else f"HTML khối {len(blocks) + 1}"
        blocks.append(Block(text, place, level=level, kind=kind))

    def walk(tag: Tag, inherited: str | None = None, marker: str = ""):
        anchor = tag.get("id") or inherited
        if tag.name in HEADINGS:
            add(tag.get_text(" ", strip=True), anchor, int(tag.name[1]))
            return
        if tag.name == "pre":
            add(tag.get_text(), anchor, 0, kind="code")
            return
        if tag.name == "table":
            if caption := tag.find("caption", recursive=False):
                add(caption.get_text(" ", strip=True), anchor)
            for row in tag.find_all("tr"):
                if row.find_parent("table") is not tag:
                    continue
                cells = row.find_all(["th", "td"], recursive=False)
                if cells:
                    add(" | ".join(_short_text(cell.get_text(" ", strip=True)) for cell in cells),
                        row.get("id") or anchor, 0, kind="table")
            return
        if tag.name in {"ol", "ul"}:
            start = tag.get("start", 1)
            number = int(start) if str(start).lstrip("-").isdigit() else 1
            forms = {
                "a": lambda value: chr(96 + value) + ") " if 1 <= value <= 26 else f"{value}. ",
                "A": lambda value: chr(64 + value) + ") " if 1 <= value <= 26 else f"{value}. ",
            }
            format_marker = forms.get(tag.get("type"), lambda value: f"{value}. ")
            for item in tag.find_all("li", recursive=False):
                override = item.get("value")
                if override and str(override).lstrip("-").isdigit():
                    number = int(override)
                walk(item, anchor, format_marker(number) if tag.name == "ol" else "- ")
                number += 1
            return
        current: list[str] = []

        def flush():
            nonlocal marker
            if current:
                text = _short_text("".join(current))
                if text:
                    if marker and not re.match(r"^(?:\d+[.)]|[a-zđ]\))\s", text, re.I):
                        text = marker + text
                    add(text, anchor, kind="list" if marker or tag.name == "li" else "text")
                    marker = ""
                current.clear()

        for child in tag.children:
            if isinstance(child, NavigableString):
                current.append(str(child))
            elif isinstance(child, Tag):
                if child.name == "br":
                    flush()
                elif child.name in CONTAINERS:
                    if marker and not current and child.name == "p":
                        walk(child, anchor, marker)
                        marker = ""
                    else:
                        flush()
                        walk(child, anchor)
                else:
                    current.append(child.get_text(" ", strip=False))
        flush()

    walk(root)
    return blocks


def _validate_articles(blocks: list[Block], outline: set[str], declared: int | None) -> int:
    article_bodies = defaultdict(list)
    current = None
    for block in blocks:
        if block.level != 0 and (info := heading_info(block.text, bool(block.level))):
            kind, number = info
            if kind == "article":
                current = number.casefold()
                article_bodies[current]
                continue
            if kind in {"part", "chapter", "section", "subsection"}:
                current = None
            if kind in {"clause", "point"} and (marker := LEGAL_HEADING.match(block.text)):
                if not block.text[marker.end():].strip(" .:–-)"):
                    continue
        if current is not None and not block.level:
            article_bodies[current].append(block.text)

    articles = set(article_bodies)
    if declared and len(articles) < declared:
        raise ValueError(f"Nguồn công khai ghi {declared} điều nhưng chỉ có {len(articles)} tiêu đề. Không thể nạp tài liệu thiếu.")
    if declared and "1" in articles and (missing_sequence := {str(i) for i in range(1, declared + 1)} - articles):
        raise ValueError(f"Thiếu {len(missing_sequence)} điều trong dãy đánh số của bản toàn văn.")
    if missing := outline - articles:
        raise ValueError(f"Nguồn thiếu {len(missing)} điều được liệt kê trong mục lục. Cần bản toàn văn công khai.")
    incomplete = [key for key, paragraphs in article_bodies.items() if not paragraphs]
    if incomplete:
        raise ValueError(f"Nguồn chỉ có tiêu đề, thiếu nội dung ở {len(incomplete)} điều. Cần bản toàn văn công khai.")
    return len(articles)


def extract_html(data: bytes, charset: str | None = None) -> HtmlExtraction:
    soup = BeautifulSoup(data, "html.parser", from_encoding=charset)
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    selector = "body"
    root = soup.body or soup
    for candidate in BODY_SELECTORS:
        matches = [
            part for part in soup.select(candidate)
            if not _hidden(part) and not SUMMARY_AREA.search(_identity(part))
            and not any(
                _hidden(parent) or SUMMARY_AREA.search(_identity(parent))
                for parent in part.parents if isinstance(parent, Tag)
            )
        ]
        if matches:
            root, selector = max(matches, key=lambda part: len(part.get_text(" ", strip=True))), candidate
            break
    outline = _outline_headings(soup)
    raw_text = normalized_label((soup.body or soup).get_text(" ", strip=True))
    declaration = DECLARED_ARTICLES.search(raw_text)
    declared = int(declaration[1]) if declaration else None
    primary_text = normalized_label(root.get_text(" ", strip=True))
    if ACCESS_GATE.search(primary_text):
        raise ValueError("Trang yêu cầu đăng nhập hoặc đăng ký để đọc toàn văn. Hãy dùng bản được công khai.")
    removed = Counter()
    for tag in list(root.find_all(True)):
        if not tag.name or tag.parent is None:
            continue
        reason = _nav_reason(tag)
        if reason:
            removed[reason] += 1
            tag.decompose()
        elif tag.name == "header":
            removed["header"] += 1
            if selector != "body":
                for heading in list(tag.find_all(HEADINGS)):
                    tag.insert_before(heading.extract())
            tag.decompose()

    blocks = _emit_blocks(root, removed)
    if not blocks:
        raise ValueError("Không tìm thấy nội dung chính có thể đọc trong trang.")
    observed = _validate_articles(blocks, outline, declared)
    if ACCESS_GATE.search(raw_text) and not (declared and observed >= declared or outline):
        raise ValueError("Trang báo cần xác minh quyền đọc và không có đủ dấu hiệu về bản toàn văn công khai.")
    return HtmlExtraction(title, blocks, selector, dict(removed), declared, observed)
