"""Render a report directly from measured JSONL rows."""

import argparse
import json
from pathlib import Path
from statistics import mean, quantiles

from .benchmark_cases import CASES
from .benchmark_rag import score

ROOT = Path(__file__).parent
VARIANTS = {
    "A": "LLM đọc tài liệu liên quan ở mức tài liệu, được chọn bằng nhãn chuẩn. Context vẫn có giới hạn.",
    "B": "App cũ, chia đoạn ký tự, cosine top 4 và trả lời tự do.",
    "C": "Dense với đoạn cha/con và đầu ra có cấu trúc.",
    "D": "C + BM25, RRF và tách câu hỏi khi cần.",
    "E": "D + rerank cục bộ bằng cùng model chat.",
    "F": "E + sinh câu trả lời theo ID dòng bằng chứng, kiểm chứng và sửa có giới hạn.",
}


def average(values):
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def percent(value):
    return f"{value:.1%}" if value is not None else "—"


def scored(row):
    case = CASES[row["id"] - 1]
    ranked = [set(keys) for keys in row["ranked"][:4]]
    citations = [set(keys) for keys in row["cited"]]
    result = score(case, row["answer"], ranked, citations, None if row["config"] == "B" else row["abstained"])
    gold = set(case.gold.split())
    result["precision"] = sum(bool(keys & gold) for keys in ranked) / 4 if gold else None
    result["faithfulness_proxy"] = (result["correct"] and result["citation_exact"]) if gold else None
    return {**row, **result}


def group_table(rows):
    lines = [
        "| Config | N | Correctness | Recall@4 | Precision@4 | MRR@4 | Citation P | Citation R | Citation exact | Faithfulness proxy | Unsupported proxy | Abstention accuracy | p50 / p95 s | Tokens in / out | Lượt bị cắt |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config in VARIANTS:
        group = [scored(row) for row in rows if row["config"] == config and not row.get("error")]
        if not group:
            continue
        fields = ("correct", "recall", "precision", "mrr", "citation_precision", "citation_recall",
                  "citation_exact", "faithfulness_proxy", "unsupported_proxy")
        metrics = [percent(average([row[key] for row in group])) for key in fields]
        abstention = percent(average([row["abstained"] == (not row["gold"]) for row in group]))
        latency = [row["seconds"] for row in group]
        q = quantiles(latency, n=20, method="inclusive") if len(latency) > 1 else latency * 19
        in_count = average([row.get("input_tokens") for row in group])
        out_count = average([row.get("output_tokens") for row in group])
        tokens = f"{round(in_count)} / {round(out_count)}" if in_count is not None and out_count is not None else "—"
        truncated = sum(bool(row.get("truncated")) for row in group)
        lines.append("| " + " | ".join([config, str(len(group)), *metrics, abstention,
                                       f"{q[9]:.2f} / {q[18]:.2f}", tokens, str(truncated)]) + " |")
    return "\n".join(lines)


def report(all_rows, model, embed):
    selected = [row for row in all_rows if row["model"] == model and row["embedding"] == embed]
    final_f = next((row.get("revision", "initial") for row in reversed(selected) if row["config"] == "F"), None)
    raw = {(row["config"], row["id"]): row for row in selected
           if row["config"] != "F" or row.get("revision", "initial") == final_f}
    rows = list(raw.values())
    errors = [row for row in rows if row.get("error")]
    baseline = [scored(row) for row in rows if row["config"] == "B" and not row.get("error")]
    verified = [scored(row) for row in rows if row["config"] == "F" and not row.get("error")]
    lines = [
        "# Kết quả benchmark RAG", "",
        f"Đo bằng Ollama local với generation `{model}` và embedding `{embed}`. "
        f"Bảng dùng {len(rows)} lượt đo, trong đó {len(errors)} lượt lỗi."
        + (f" Cấu hình F dùng phiên bản `{final_f}`." if final_f else ""),
        "", "## Cấu hình", "",
        *[f"- **{key}** {value}" for key, value in VARIANTS.items()], "",
        "## Tất cả 50 câu", "", group_table(rows), "",
        "## Tập giữ riêng", "", group_table([row for row in rows if row["split"] == "heldout"]), "",
        "## Cách chấm", "",
        "Corpus và rubric nằm trong `benchmark_cases.py`. Có 12 câu dev và 38 câu giữ riêng. "
        "Tập giữ riêng do cùng người triển khai soạn và không phải đánh giá mù độc lập. "
        "Tài liệu chỉ chứa dữ kiện, không chứa câu hỏi hay rubric. Dữ liệu thô lưu trong `BENCHMARK_RESULTS.jsonl` "
        "và giữ cả phép đo của các phiên bản F trước để đối chiếu.",
        "", "Correctness kiểm tra cụm bắt buộc và cụm loại trừ sau khi chuẩn hóa. "
        "Phụ lục trích dẫn mà baseline thường chép ở cuối được loại khỏi phần câu trả lời khi chấm. "
        "Recall, Precision và MRR dùng bốn đoạn đầu của context đã đưa vào model, với mẫu số Precision là 4. "
        "Các chỉ số retrieval bỏ qua câu không có nguồn chuẩn. Citation P/R so nguồn tham chiếu với nguồn chuẩn. "
        "Citation exact yêu cầu đủ nguồn chuẩn và mọi trích dẫn có liên quan theo rubric.",
        "", "Faithfulness proxy yêu cầu cả correctness và citation exact. Unsupported proxy đánh dấu câu có trả lời "
        "nhưng sai rubric, thiếu trích dẫn hoặc có trích dẫn ngoài nguồn chuẩn. Hai proxy không thay thế việc "
        "chấm ngữ nghĩa độc lập ở cấp nhận định và không phải tỷ lệ hallucination đã được xác nhận bằng người chấm.",
        "", "Độ trễ là thời gian đo từng câu, không gồm lập chỉ mục ban đầu. Số token là số trung bình từ Ollama, "
        "gồm sinh trả lời và các lượt rerank, review mà adapter nhận về; các cấu hình không chạy lượt bổ sung sẽ không có chi phí đó. "
        "Không đo RAM/VRAM đỉnh cho từng lượt. Máy kiểm thử báo khoảng 16 GiB RAM và GPU RTX 4060 Laptop 8 GiB.",
        "",
    ]
    if baseline and verified:
        bounds = [row for row in verified if row["category"].split("/")[-1] == "boundary"]
        recall = average([row["recall"] for row in verified])
        correct = average([row["correct"] for row in verified])
        citations = average([row["citation_exact"] for row in verified])
        missed_with_full_recall = sum(
            bool(row["abstained"] and row["gold"] and row["recall"] == 1) for row in verified
        )
        lines.extend([
            "## Đối chiếu mục tiêu", "",
            f"- Đúng theo rubric B → F {percent(average([r['correct'] for r in baseline]))} → "
            f"{percent(average([r['correct'] for r in verified]))}.",
            f"- Điều kiện biên F {sum(row['correct'] for row in bounds)}/{len(bounds)} câu đúng theo rubric.",
            f"- Recall@4 F {percent(recall)} so với mục tiêu 95%. Correctness F {percent(correct)} so với mục tiêu 90%. "
            f"Citation exact F {percent(citations)} so với mục tiêu 95%.",
            "- Unsupported proxy không đủ để nghiệm thu mục tiêu hallucination dưới 5%.",
            f"- F từ chối {missed_with_full_recall} câu có đáp án dù đủ nguồn chuẩn trong bốn đoạn đầu. "
            "Mẫu này ưu tiên cải thiện generation và ngưỡng kiểm chứng trước khi tăng Top-K.",
            "- Cấu hình mặc định giao diện dùng Hybrid và kiểm chứng với rerank tắt để tránh một lượt model bổ sung. "
            "Cấu hình F trong bảng bật rerank, nên kết quả đo của F không đại diện chính xác cho chế độ mặc định.",
            "",
        ])
    if errors:
        lines.extend(["## Lượt chưa thành công", "", *[
            f"- {row['config']}/{row['id']} `{row['error']}`" for row in errors
        ], ""])
    lines.extend([
        "BGE-M3 chưa được cài trên máy đo. Phép đo này dùng EmbeddingGemma và không suy ra điểm của BGE-M3.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/BENCHMARK_RESULTS.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT.parent / ".rag_data/benchmarks/BENCHMARK_REPORT.md")
    parser.add_argument("--model", default="llama3.1")
    parser.add_argument("--embedding", default="embeddinggemma")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report(rows, args.model, args.embedding), encoding="utf-8")


if __name__ == "__main__":
    main()
