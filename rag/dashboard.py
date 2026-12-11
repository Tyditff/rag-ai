"""Streamlit interface for existing webpage Q&A and the local knowledge base."""

import logging
import json
import os
import re
import shutil
import sqlite3
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import httpx
import psutil
import requests
import streamlit as st
from ollama import Client, ResponseError

from .answer import GenerationSettings, answer_question
from .documents import Block, KnowledgeBase, MAX_TEXT, SUPPORTED_FILES, Source, parse_file, source_from_blocks, source_from_text
from .reranker import BGE_RERANKER, local_reranker_available
from .retrieval import HybridIndex, IndexSettings, OLLAMA_URL, SearchFilters

logger = logging.getLogger(__name__)
DEFAULT_DB = Path(__file__).resolve().parents[1] / ".rag_data" / "knowledge.sqlite3"
OLLAMA_ERRORS = (ResponseError, httpx.HTTPError, ConnectionError)


@st.cache_resource(max_entries=8, show_spinner=False)
def ollama_client(timeout: float) -> Client:
    return Client(host=OLLAMA_URL, timeout=timeout)


@st.cache_data(ttl=30, show_spinner=False)
def model_details(name: str, digest: str) -> tuple[list[str], int | None]:
    show = ollama_client(5).show(name)
    contexts = [value for key, value in (show.modelinfo or {}).items()
                if key.endswith(".context_length") and isinstance(value, int)]
    return list(show.capabilities or []), max(contexts, default=None)


@st.cache_data(ttl=15, show_spinner=False)
def gpu_memory() -> tuple[tuple[int, int], ...]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return ()
    try:
        result = subprocess.run(
            [executable, "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        )
        return tuple(tuple(map(int, line.split(","))) for line in result.stdout.splitlines() if line)
    except (OSError, subprocess.SubprocessError, ValueError):
        return ()


def sidebar_settings():
    catalog = ollama_client(5).list().models
    catalog = {item.model: item for item in catalog if item.model}
    available = {name: model_details(name, item.digest or "") for name, item in catalog.items()}
    chat_models = [name for name, (features, _) in available.items() if "completion" in features]
    emb_models = [name for name, (features, _) in available.items() if "embedding" in features]
    if not chat_models or not emb_models:
        raise ValueError("Ollama cần có ít nhất một model chat và một model embedding.")
    with st.sidebar:
        st.header("Ollama")
        model = st.selectbox("Generation model", chat_models, index=next(
            (i for i, name in enumerate(chat_models) if name.startswith("llama3.1")), 0
        ))
        embed = st.selectbox("Embedding model", emb_models, index=next(
            (i for i, name in enumerate(emb_models) if name.startswith("embeddinggemma")), 0
        ))
        rerank_options = [None, *([BGE_RERANKER] if local_reranker_available() else []), *chat_models]
        reranker = st.selectbox("Reranking model", rerank_options,
                                format_func=lambda item: item or "Tắt")
        preset = st.selectbox("Retrieval", ("Hybrid", "Dense", "BM25"))
        query_analysis = st.checkbox("Phân tích câu hỏi và phạm vi", value=True)
        debug = st.checkbox("Debug Mode")
        caps, model_window = available[model]
        max_window = max(2048, min(model_window or 32768, 32768))
        thinking_options = [None, True, False] if "thinking" in caps else [None]
        thinking = st.selectbox(
            "Thinking", thinking_options, disabled=len(thinking_options) == 1,
            format_func={None: "Mặc định theo model", True: "Bật", False: "Tắt"}.__getitem__,
        )
        with st.expander("Thông số"):
            chunk_size = st.number_input("Chunk size", 200, 1600, 650)
            overlap = st.number_input("Overlap", 0, chunk_size - 1, min(100, chunk_size - 1))
            candidate_k = st.number_input("Ứng viên retrieval", 30, 50, 40)
            top_k = st.number_input("Đoạn gửi vào context", 5, 10, 6)
            rerank_k = st.number_input("Ứng viên rerank", 6, candidate_k, 12)
            num_ctx = st.number_input(
                "num_ctx", 2048, max_window, min(8192, max_window), step=512,
                key=f"context_{model}",
            )
            output_default = 1536 if "thinking" in caps and thinking is not False else 448
            num_predict = st.number_input("num_predict", 64, num_ctx // 2, min(output_default, num_ctx // 2), step=32)
            temperature = st.slider("Temperature", 0.0, 1.0, 0.0)
            top_p = st.slider("Top-p", 0.1, 1.0, 0.9)
            timeout = st.number_input("Timeout (giây)", 10, 600, 120)
        memory = psutil.virtual_memory()
        st.caption(f"RAM khả dụng {memory.available / 2**30:.1f}/{memory.total / 2**30:.1f} GiB")
        for free, total in gpu_memory():
            st.caption(f"VRAM khả dụng {free}/{total} MiB")
        if model_window:
            st.caption(f"Context tối đa theo metadata của {model}: {model_window:,} token.")
        if embedding_window := available[embed][1]:
            st.caption(f"Input tối đa theo metadata của {embed}: {embedding_window:,} token.")
        # File sizes give a lower-bound proxy for weights, not a KV cache estimate.
        weights = (catalog[model].size or 0) + (catalog[embed].size or 0)
        capacity = memory.available + max((free * 2**20 for free, _ in gpu_memory()), default=0)
        if weights > capacity or num_ctx > 16384:
            st.caption("Bộ nhớ trống có thể thiếu khi nạp model hoặc context lớn. Ollama có thể chuyển sang CPU.")
        compare = st.selectbox("So sánh với model", [None, *chat_models],
                              format_func=lambda value: value or "Tắt")
        compare_mode = st.selectbox("Cấu hình so sánh", ("Dense", "Hybrid"),
                                   disabled=compare is None)
    generation = GenerationSettings(
        model=model, reranker=reranker, temperature=temperature, top_p=top_p, num_ctx=num_ctx,
        num_predict=num_predict, timeout=timeout, top_k=top_k, hybrid=preset == "Hybrid",
        verify=True, think=thinking, candidate_k=candidate_k, rerank_k=rerank_k,
        retrieval_mode=preset.lower(), focus_ranking=preset == "Hybrid", query_analysis=query_analysis,
    )
    comparison = None
    if compare:
        compare_capabilities, compare_window = available[compare]
        compare_ctx = min(generation.num_ctx, compare_window or generation.num_ctx)
        comparison = replace(generation, model=compare, num_ctx=compare_ctx,
                             num_predict=min(1536 if "thinking" in compare_capabilities else 448, compare_ctx // 2),
                             hybrid=compare_mode != "Dense",
                             retrieval_mode="dense" if compare_mode == "Dense" else "hybrid",
                             focus_ranking=compare_mode != "Dense", reranker=None, think=None)
    return IndexSettings(embed, catalog[embed].digest or "", chunk_size, overlap), generation, debug, comparison


def show_error(error: Exception) -> None:
    if isinstance(error, requests.HTTPError):
        status = error.response.status_code if error.response is not None else None
        st.error(
            "The site refused the app's request (HTTP 403). Open the page and use Paste text, "
            "or select another public source." if status == 403 else f"Trang nguồn trả HTTP {status}."
        )
    elif isinstance(error, requests.RequestException):
        st.error("Không tải được trang. Hãy kiểm tra đường dẫn và kết nối.")
    elif isinstance(error, OLLAMA_ERRORS):
        logger.warning("Ollama request failed: %s", type(error).__name__)
        st.error(f"Ollama gặp lỗi xử lý: {error}")
    else:
        st.error(str(error))


def build_index(sources, index_settings, client) -> HybridIndex:
    progress = st.progress(0, text="Đang tạo embedding…")
    try:
        return HybridIndex(sources, index_settings, client, lambda n, total: progress.progress(
            n / total, text=f"Đã tạo {n}/{total} vector"
        ))
    finally:
        progress.empty()


def web_source(load_page, url):
    document = load_page(url)
    name = document.metadata["title"]
    options = {"url": document.metadata.get("source")}
    blocks = document.metadata.get("html_blocks")
    source = (
        source_from_blocks(name, (Block(**item) for item in blocks), **options)
        if blocks is not None else source_from_text(name, document.page_content, **options)
    )
    return source, document.metadata.get("html_audit")


def quick_source(load_page, mode, index_settings, client):
    from_url = mode == "Webpage URL"
    with st.form("load_source"):
        source_input = (
            st.text_input("Webpage URL", placeholder="https://example.com", max_chars=2048) if from_url
            else st.text_area("Page text", max_chars=MAX_TEXT)
        )
        submitted = st.form_submit_button("Load page" if from_url else "Load text", type="primary")
    if submitted:
        try:
            audit = None
            if from_url:
                source, audit = web_source(load_page, source_input)
            else:
                source = source_from_text("Pasted text", source_input)
            index = build_index([source], index_settings, client)
        except (ValueError, requests.RequestException, *OLLAMA_ERRORS) as error:
            show_error(error)
        else:
            st.session_state["quick_source"] = source
            st.session_state["quick_index"] = index
            st.session_state["quick_html_audit"] = audit
            st.session_state["quick_turns"] = []
    source: Source | None = st.session_state.get("quick_source")
    if source is None:
        return [], None
    st.text(source.document_name)
    if source.url:
        st.link_button("Open source page", source.url)
    return [source], st.session_state.get("quick_index")


def manage_knowledge_base():
    db = KnowledgeBase(Path(os.getenv("LOCAL_RAG_DB", str(DEFAULT_DB))))
    documents = db.list()
    with st.expander("Quản lý kho tài liệu", expanded=not documents):
        files = st.file_uploader("Tệp tài liệu", type=SUPPORTED_FILES, accept_multiple_files=True)
        selected = st.selectbox("Tài liệu cần cập nhật hoặc xóa", [None, *documents],
                                format_func=lambda source: source.document_name if source else "Thêm tài liệu mới")
        add, delete = st.columns(2)
        if add.button("Lưu tài liệu", disabled=not files, type="primary"):
            try:
                if selected and len(files) != 1:
                    raise ValueError("Chọn một tệp khi cập nhật tài liệu.")
                names = [file.name for file in files]
                if len(set(names)) != len(names):
                    raise ValueError("Mỗi tệp trong lượt tải lên cần tên khác nhau.")
                incoming = [parse_file(file.name, file.getvalue(),
                                       document_id=selected.document_id if selected else None) for file in files]
                db.save(incoming)
                st.rerun()
            except (ValueError, ImportError, sqlite3.Error) as error:
                show_error(error)
        if delete.button("Xóa tài liệu đã chọn", disabled=selected is None) and selected:
            db.delete(selected.document_id)
            st.rerun()
    for item in documents:
        st.caption(f"{item.document_name} · {len(item.passages)} đoạn nguồn")
    return documents, st.session_state.get("kb_index")


def filter_controls(documents) -> SearchFilters:
    with st.expander("Lọc nguồn"):
        names = {doc.document_id: doc.document_name for doc in documents}
        chosen = st.multiselect("Tài liệu", list(names), format_func=names.__getitem__)
        chapter, article = st.columns(2)
        chapter_number = chapter.text_input("Chương", placeholder="II").strip()
        article_number = article.text_input("Điều", placeholder="7").strip()
    return SearchFilters(tuple(chosen), chapter_number, article_number)


def display_answer(result, debug, key, question):
    st.caption(result.model)
    answer_key = key
    shown_sources = result.context
    if len(result.section_pages) > 1:
        page_count = len(result.section_pages)
        st.caption(f"Nội dung trích xuất được chia thành {page_count} phần.")
        page = st.selectbox("Phần", range(1, page_count + 1), key=f"{answer_key}-section-page")
        page_text = result.section_pages[page - 1]
        st.text(page_text)
        st.download_button("Tải toàn bộ nội dung trích xuất", result.text, file_name="trich-xuat.txt",
                           mime="text/plain", key=f"{answer_key}-section-download")
        visible = set(re.findall(r"\[Nguồn (S\d+)\]", page_text))
        shown_sources = {source: hit for source, hit in result.context.items() if source in visible}
    else:
        st.text(result.text if result.section_pages else result.text.replace("**", ""))
    cited = {quote.source for claim in result.claims for quote in claim.evidence}
    preview = set(list(result.context)[:2]) if result.status == "insufficient" else set()
    if any(trace.exact_references for trace in result.traces):
        preview.update(result.context)
    for key, hit in shown_sources.items():
        if key not in (cited | preview) and not debug:
            continue
        chunk = hit.chunk
        label = "Nguồn trích dẫn" if key in cited else "Đoạn đã truy xuất"
        with st.expander(f"{label} {key} · {chunk.document_name} · {chunk.source_location}"):
            if chunk.heading_path:
                st.caption(" › ".join(chunk.heading_path))
            details = (("Điều", chunk.article), ("Khoản", chunk.clause), ("Điểm", chunk.point),
                       ("Trang", chunk.page_number))
            if any(value is not None for _, value in details):
                st.caption(" · ".join(f"{label} {value}" for label, value in details if value is not None))
            for quote in dict.fromkeys(
                proof.quote for claim in result.claims for proof in claim.evidence if proof.source == key
            ):
                st.text(quote)
            st.text(chunk.text)
            if chunk.url:
                anchor = re.match(r"HTML #([\w:.-]+)", chunk.source_location)
                url = f"{chunk.url.split('#', 1)[0]}#{anchor[1]}" if anchor else chunk.url
                st.link_button("Mở nguồn gốc", url)
    if debug:
        with st.expander("Debug Mode"):
            def diagnostic(position, hit):
                return {
                    "position": position, "id": hit.chunk.chunk_id, "document": hit.chunk.document_name,
                    "vector_rank": hit.dense_rank, "bm25_rank": hit.sparse_rank,
                    "dense": hit.dense, "bm25": hit.sparse, "rrf": hit.fused, "focus": hit.focus_score,
                    "rank": hit.rerank, "reranker_logit": hit.neural_score, "scope": hit.scope,
                    "scope_evidence": hit.scope_quote, "parent_id": hit.chunk.parent_id,
                    "source_location": hit.chunk.source_location, "heading_path": hit.chunk.heading_path,
                    "article": hit.chunk.article, "clause": hit.chunk.clause, "point": hit.chunk.point,
                }
            details = {
                "original_query": question,
                "retrieval": [{
                    "queries": trace.queries, "rerank": trace.rerank_status,
                    "analysis": asdict(trace.plan) if trace.plan else None, "focus_anchor": trace.focus_anchor,
                    "candidate_stages": {name: [diagnostic(position, hit) for position, hit in enumerate(hits, 1)]
                                         for name, hits in trace.stages.items()},
                    "exact": trace.exact_references, "missing": trace.missing_references,
                    "need_anchors": trace.need_anchors, "need_sources": trace.need_sources,
                    "expansion_omitted": trace.expansion_omitted,
                    "rejected": [asdict(item) for item in trace.rejections],
                    "hits": [
                        {"id": hit.chunk.chunk_id, "dense": hit.dense, "bm25": hit.sparse,
                         "rrf": hit.fused, "rerank_rank": hit.rerank, "excerpt": hit.chunk.text[:360],
                         "parent_id": hit.chunk.parent_id, "child_ids": hit.chunk.child_ids,
                         "heading_path": hit.chunk.heading_path, "source_location": hit.chunk.source_location,
                         "article": hit.chunk.article, "clause": hit.chunk.clause, "point": hit.chunk.point,
                         "expansion": hit.expansion}
                        for hit in trace.hits
                    ],
                } for trace in result.traces],
                "context": result.model_context,
                "verification": result.checks, "status": result.status,
                "requirements": result.requirements, "missing_requirements": result.missing_requirements,
                "output_states": result.output_states,
                "context_rejections": [asdict(item) for item in result.context_rejections],
                "tokens": {"input": result.input_tokens, "output": result.output_tokens},
                "truncated": result.truncated, "seconds": result.seconds,
                "selected_evidence": [claim.model_dump(mode="json") for claim in result.claims],
                "final_answer": result.text,
            }
            st.json(details)
            if result.audit:
                events = []
                for event in result.audit:
                    event = dict(event)
                    raw = event.get("raw")
                    if isinstance(raw, dict) and isinstance(raw.get("message"), dict):
                        event["raw"] = {**raw, "message": {
                            key: value for key, value in raw["message"].items() if key != "thinking"
                        }}
                    events.append(event)
                st.json(events, expanded=False)
                st.download_button(
                    "Tải trace RAG",
                    json.dumps({**details, "events": events}, ensure_ascii=False, indent=2),
                    file_name="rag_trace.json", mime="application/json", key=f"{answer_key}-trace",
                )


def dashboard(load_page):
    st.set_page_config(page_title="Local Document RAG")
    st.title("Local Document RAG")
    st.caption("Hỏi đáp có trích nguồn từ trang web, văn bản dán hoặc tài liệu nội bộ.")
    try:
        index_settings, generation, debug, comparison = sidebar_settings()
    except (ValueError, *OLLAMA_ERRORS) as error:
        show_error(error)
        return
    client = ollama_client(generation.timeout)
    mode = st.radio("Source", ["Webpage URL", "Paste text", "Knowledge base"], horizontal=True)
    knowledge = mode == "Knowledge base"
    index_key = "kb_index" if knowledge else "quick_index"
    turns_key = "kb_turns" if knowledge else "quick_turns"
    try:
        sources, index = manage_knowledge_base() if knowledge else quick_source(
            load_page, mode, index_settings, client
        )
    except (OSError, sqlite3.Error) as error:
        show_error(error)
        return
    if not sources:
        index = None
    stale = bool(sources and (index is None or index.signature != HybridIndex.fingerprint(sources, index_settings)))
    if stale:
        if index is not None:
            st.session_state.pop(index_key, None)
            index = None
        st.info("Tài liệu hoặc cấu hình embedding/chunk đã đổi. Hãy lập chỉ mục trước khi hỏi.")
    if sources and (knowledge or stale):
        if st.button("Lập chỉ mục lại", type="primary" if stale else "secondary"):
            try:
                audit = None
                fresh_sources = sources
                if not knowledge and sources[0].url:
                    source, audit = web_source(load_page, sources[0].url)
                    fresh_sources = [source]
                index = build_index(fresh_sources, index_settings, client)
            except (ValueError, requests.RequestException, *OLLAMA_ERRORS) as error:
                show_error(error)
            else:
                sources = fresh_sources
                st.session_state[index_key] = index
                if not knowledge:
                    st.session_state["quick_source"] = sources[0]
                    st.session_state["quick_html_audit"] = audit
                st.session_state[turns_key] = []
                stale = False
    if stale:
        return
    if index is not None:
        st.caption(f"{len(index.children)} đoạn truy xuất · {len(index.parents)} đoạn nguồn")
    if debug and index is not None:
        with st.expander("Ingestion và hierarchy"):
            if not knowledge and (audit := st.session_state.get("quick_html_audit")):
                st.json(audit)
            st.caption(f"{len(index.hierarchy.nodes)} nút phân cấp · {len(index.rejections)} khối bị loại")
            payload = {
                "hierarchy": [asdict(node) for node in index.hierarchy.nodes.values()],
                "rejections": [asdict(item) for item in index.rejections],
            }
            st.download_button("Tải log cấu trúc và khối bị loại", json.dumps(payload, ensure_ascii=False),
                               file_name="rag_ingestion.json", mime="application/json")
    filters = filter_controls(sources) if sources else SearchFilters()
    turns = st.session_state.setdefault(turns_key, [])
    question = (st.chat_input("Nhập câu hỏi", max_chars=1000) or "").strip()
    if question:
        try:
            with st.spinner("Đang truy xuất và kiểm chứng…"):
                result = answer_question(question, generation, client, index=index, filters=filters, audit=debug)
            alternate = None
            if comparison:
                try:
                    with st.spinner("Đang chạy cấu hình so sánh…"):
                        alternate = answer_question(question, comparison, client, index=index, filters=filters, audit=debug)
                except (ValueError, *OLLAMA_ERRORS) as error:
                    show_error(error)
            turns.append((question, result, alternate))
        except (ValueError, *OLLAMA_ERRORS) as error:
            show_error(error)
    for position, (prompt, result, alternate) in enumerate(turns):
        with st.chat_message("user"):
            st.text(prompt)
        with st.chat_message("assistant"):
            display_answer(result, debug, f"{turns_key}-{position}-primary", prompt)
            if alternate:
                with st.container():
                    st.caption("Kết quả cấu hình so sánh")
                    display_answer(alternate, debug, f"{turns_key}-{position}-comparison", prompt)
