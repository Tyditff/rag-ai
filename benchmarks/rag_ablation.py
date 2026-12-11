"""Run A–G controls for the four reported regressions on local Ollama."""

import argparse
import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from ollama import Client

from .benchmark_cases import normalize
from rag.answer import (
    SPAN_PROMPT, GenerationSettings, SpanDraft, answer_question, context_for, evidence_spans,
    question_requirements, resolve_spans, structured,
)
from rag.documents import source_from_blocks, source_from_text
from rag.html import extract_html
from rag.retrieval import HybridIndex, IndexSettings, OLLAMA_URL, SearchFilters


QUESTIONS = {
    "article": "Điều 190 quy định về tội gì? Trình bày đầy đủ các khoản.",
    "condition": "Một cá nhân thao túng thị trường tài sản mã hóa, thu lợi bất chính 800 triệu đồng. "
                 "Giả sử không có tình tiết tăng nặng hoặc trường hợp loại trừ, người này có thể chịu hình phạt nào?",
    "boundary": "So sánh khung hình phạt đối với hành vi thao túng thị trường tài sản mã hóa thu lợi bất chính "
                "1.999.999.999 đồng và 2 tỷ đồng, giả sử không có tình tiết khác.",
    "time": "Sự cố được phát hiện lúc 10:00, thời hạn phản hồi là 10 phút, thời hạn báo cáo là 15 phút "
            "và thời gian khôi phục mục tiêu là 90 phút. Hãy tính ba mốc thời gian cụ thể.",
}


def score(case, text, status=None):
    if status in {"excerpt", "excerpt-partial"}:
        return False
    normalized = normalize(text)
    if case == "article":
        return all(part in normalized for part in (
            "toi vi pham quy dinh ve tai san ma hoa", "co to chuc", "cam dam nhiem chuc vu", "phap nhan thuong mai",
        ))
    if case == "condition":
        return all(re.search(pattern, normalized) for pattern in (
            r"2000000000|2 ty", r"5000000000|5 ty",
            r"cai tao khong giam giu", r"0?6 thang", r"0?3 nam",
        )) and "thi truong chung khoan" not in normalized
    if case == "boundary":
        return ("thi truong chung khoan" not in normalized
                and "1999999999" in normalized
                and bool(re.search(r"\b(?:2 ty|2000000000)\b", normalized))
                and "khoan 1" in normalized and "khoan 2" in normalized
                and bool(re.search(r"1999999999.{0,330}khoan 1|khoan 1.{0,120}1999999999", normalized))
                and bool(re.search(r"2 ty.{0,330}khoan 2|khoan 2.{0,120}2 ty", normalized)))
    return all(time in normalized for time in ("10:10", "10:15", "11:30"))


def no_thinking(events):
    for event in events:
        if isinstance(message := event.get("raw", {}).get("message"), dict):
            message.pop("thinking", None)
    return events


def response_payload(result):
    return {
        "answer": result.text, "status": result.status, "seconds": result.seconds,
        "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
        "checks": result.checks, "context": [
            (hit.chunk.document_id, hit.chunk.article, hit.chunk.clause, hit.chunk.source_location)
            for hit in result.context.values()
        ], "audit": no_thinking(result.audit),
    }


def raw_generation(result):
    event = next((item for item in result.audit if item["stage"] == "draft"), None)
    if event is None:
        return None
    draft = event["draft"]
    call = next(item for item in result.audit if item["stage"] == "generation")
    return {
        "answer": "\n".join(claim["text"] for claim in draft["claims"]) if draft else "",
        "status": draft["status"] if draft else "invalid",
        "audit": no_thinking([call, event]),
    }


def generation_only(question, settings, client, hits):
    requirements = question_requirements(question)
    expanded = question
    if len(requirements) > 1:
        expanded += "\nYêu cầu cần trả lời:\n" + "\n".join(
            f"{index}. {task}" for index, task in enumerate(requirements, 1)
        )
    context = context_for(hits, expanded, settings)
    prompt, spans = evidence_spans(context, expanded, settings)
    events = []
    parsed, _, _ = structured(client, settings, SpanDraft, SPAN_PROMPT, prompt, audit=events, stage="generation")
    draft = resolve_spans(parsed, spans) if parsed else None
    return {"answer": "\n".join(part.text for part in draft.claims) if draft else "",
            "status": draft.status if draft else "invalid", "audit": no_thinking(events)}


def indexes(html, client):
    extracted = extract_html(html.read_bytes())
    source = source_from_blocks(extracted.title, extracted.blocks, document_id="penal-2026")
    gold = replace(source, passages=tuple(p for p in source.passages if p.article == "190"))
    clean = replace(source, passages=tuple(p for p in source.passages if p.article in {"189", "190", "191"}))
    noisy = replace(source, passages=tuple(p for p in source.passages if p.article in {"189", "190", "191", "195", "196"}))
    incident = source_from_text("Nexora 2.3, fixture reconstructed from the report",
                                "Phản hồi P1 trong 10 phút. Báo cáo P1 trong 15 phút. "
                                "Thời gian khôi phục mục tiêu P1 là 90 phút.", document_id="incident")
    distractor = source_from_text("Runbook kiểm thử P2", "Phản hồi P2 trong 20 phút. Báo cáo P2 trong 45 phút. "
                                  "Khôi phục mục tiêu P2 trong 120 phút.", document_id="incident-neighbor")
    config = IndexSettings(embedding_model="embeddinggemma:latest")
    return (HybridIndex([gold, incident], config, client), HybridIndex([clean, incident], config, client),
            HybridIndex([noisy, incident, distractor], config, client))


def run(args):
    client = Client(host=OLLAMA_URL, timeout=150)
    golden, clean, noisy = indexes(args.legal_html, client)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_suffix(".jsonl")
    results = {}
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            results.setdefault(row["model"], {}).setdefault(row["case"], {})[row["stage"]] = row["result"]

    def save(run, stage, case, model, function):
        if stage not in run:
            start = perf_counter()
            data = function()
            record = {**data, "correct": score(case, data["answer"], data.get("status")),
                      "elapsed_seconds": round(perf_counter() - start, 4)}
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"model": model, "case": case, "stage": stage, "result": record},
                                        ensure_ascii=False) + "\n")
            run[stage] = record
            print(case, stage, run[stage]["correct"], data.get("status"), flush=True)

    for model in args.model or ["llama3.1:latest", "qwen3:8b"]:
        settings = GenerationSettings(model=model, num_predict=1536 if model.startswith("qwen3") else 448)
        print(model, flush=True)
        for case, question in QUESTIONS.items():
            run = results.setdefault(model, {}).setdefault(case, {})

            def cli():
                result = subprocess.run(
                    ["ollama", "run", model, question, "--hidethinking", "--nowordwrap"],
                    capture_output=True, encoding="utf-8", errors="replace", check=True, timeout=180,
                )
                return {"answer": result.stdout.strip(), "status": "plain"}

            def api():
                result = client.generate(model=model, prompt=question, think=True if model.startswith("qwen3") else None)
                return {"answer": result.response, "status": result.done_reason, "input_tokens": result.prompt_eval_count,
                        "output_tokens": result.eval_count}

            save(run, "A", case, model, cli)
            save(run, "B", case, model, api)
            trace = golden.search("Điều 190" if case != "time" else "Thời gian phản hồi P1", client,
                                  SearchFilters(document_ids=("penal-2026",) if case != "time" else ("incident",)),
                                  limit=settings.top_k)
            if "D" not in run:
                with patch("rag.answer.direct_calculations", return_value=[]), patch("rag.answer.monetary_decisions",
                                                                                   return_value=[]):
                    d = answer_question(question, settings, client, direct=trace.hits, audit=True)
                save(run, "C", case, model, lambda: raw_generation(d) or generation_only(
                    question, settings, client, trace.hits,
                ))
                save(run, "D", case, model, lambda: response_payload(d))
            if "F" not in run:
                f = answer_question(question, settings, client, index=clean, audit=True)
                if "E" not in run:
                    hits = f.traces[0].hits if f.traces else clean.search(question, client, SearchFilters(),
                                                                         limit=settings.top_k).hits
                    save(run, "E", case, model, lambda: raw_generation(f) or generation_only(question, settings, client, hits))
                save(run, "F", case, model, lambda: response_payload(f))
            save(run, "G", case, model, lambda: response_payload(
                answer_question(question, settings, client, index=noisy, audit=True),
            ))
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
    temporary.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legal-html", type=Path, default=Path(".rag_data/article-regression-source.html"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["llama3.1:latest", "qwen3:8b"], action="append")
    run(parser.parse_args())
