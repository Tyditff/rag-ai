"""Streamlit entry point adapted from Awesome LLM Apps' Llama 3.1 Local RAG.

This version provides local document ingestion, hybrid retrieval, and verification.
See the repository NOTICE for attribution.
"""

from email.message import Message
from dataclasses import asdict
from urllib.parse import urlsplit

import requests
from langchain_core.documents import Document
from rag.html import extract_html

WEB_USER_AGENT = (
    "LocalWebpageRAG/1.0 "
    "(+https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/rag_tutorials/llama3.1_local_rag)"
)
MAX_DOWNLOAD_MIB = 8
MAX_DOWNLOAD_BYTES = MAX_DOWNLOAD_MIB * 1024 * 1024


class PageLoadError(ValueError):
    pass


def load_page(url: str) -> Document:
    """Fetch a bounded HTML or plain-text page and extract its readable text."""
    url = url.strip()
    try:
        parsed_url = urlsplit(url)
        hostname = parsed_url.hostname
    except ValueError as error:
        raise PageLoadError("Enter a valid HTTP or HTTPS URL.") from error
    if parsed_url.scheme not in {"http", "https"} or not hostname:
        raise PageLoadError("Enter a valid HTTP or HTTPS URL.")
    if parsed_url.username is not None or parsed_url.password is not None:
        raise PageLoadError("Enter a URL without embedded credentials.")

    with requests.Session() as session:
        session.headers["User-Agent"] = WEB_USER_AGENT
        session.max_redirects = 5
        with session.get(url, timeout=(5, 15), stream=True) as response:
            if response.headers.get("cf-mitigated") == "challenge":
                raise PageLoadError(
                    "This site requires browser verification (Cloudflare). "
                    "Use a public copy of the page, or open it in a browser and select Paste text."
                )
            response.raise_for_status()
            content_type = Message()
            content_type["Content-Type"] = response.headers.get(
                "Content-Type", "application/octet-stream"
            )
            media_type = content_type.get_content_type()
            if media_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                raise PageLoadError("Enter an HTML or plain-text page URL.")

            body = bytearray()
            for block in response.iter_content(chunk_size=16_384):
                body.extend(block)
                if len(body) > MAX_DOWNLOAD_BYTES:
                    raise PageLoadError(
                        f"This page exceeds the {MAX_DOWNLOAD_MIB} MiB download limit."
                    )
            source_url = response.url

    title = source_url
    charset = content_type.get_content_charset()
    if media_type == "text/plain":
        try:
            text = body.decode(charset or "utf-8", errors="replace").strip()
        except LookupError:
            text = body.decode("utf-8", errors="replace").strip()
        return Document(page_content=text, metadata={"source": source_url, "title": title})
    try:
        extracted = extract_html(bytes(body), charset)
    except ValueError as error:
        raise PageLoadError(str(error)) from error
    metadata = {
        "source": source_url,
        "title": extracted.title or title,
        "html_blocks": [asdict(block) for block in extracted.blocks],
        "html_audit": {
            "root": extracted.root_selector,
            "removed": extracted.removed,
            "declared_articles": extracted.declared_articles,
            "observed_articles": extracted.observed_articles,
        },
    }
    text = "\n".join(
        f"{'#' * block.level} {block.text}" if block.level else block.text for block in extracted.blocks
    )
    return Document(page_content=text, metadata=metadata)


def main() -> None:
    from rag.dashboard import dashboard

    dashboard(load_page)


if __name__ == "__main__":
    main()

