"""Measure local IR variants on bilingual hard negatives with fixed answer keys."""

import argparse
import json
from dataclasses import dataclass
from math import log2
from pathlib import Path
from statistics import mean, median
from threading import Event, Thread
from time import perf_counter

import psutil
from ollama import Client

from rag.answer import GenerationSettings, answer_question, retrieve
from rag.documents import source_from_text
from rag.query import contains_phrase
from rag.reranker import BGE_RERANKER, local_reranker_available
from rag.retrieval import HybridIndex, IndexSettings, SearchFilters

MODEL = "llama3.1:latest"
GEMMA = "embeddinggemma:latest"
BGE = "bge-m3:latest"
FILTERS = SearchFilters()

# Records with the same heading intentionally differ only in audience or entity.
RECORDS = (
    ("pay-staff", "Hoàn tiền ví doanh nghiệp", "Đối với nhân viên chính thức, khi ví doanh nghiệp ghi nợ hai lần, gửi yêu cầu hoàn tiền qua cổng Bạc Hà, mã MH71, trong 18 giờ."),
    ("pay-vendor", "Hoàn tiền ví doanh nghiệp", "Đối với nhà cung cấp, khi ví doanh nghiệp ghi nợ hai lần, gửi yêu cầu hoàn tiền qua cổng Sơn Ca, mã SC63, trong 42 giờ."),
    ("pay-bank", "Hoàn tiền thẻ doanh nghiệp", "Đối với nhân viên chính thức, khi thẻ doanh nghiệp ghi nợ hai lần, gửi yêu cầu hoàn tiền qua cổng Trúc Lâm, mã TL41, trong 18 giờ."),
    ("pay-en", "Business wallet refund", "For salaried employees, duplicate debit on the business wallet must be reported through the Green Nimbus portal, code GN88."),
    ("freeze", "Khoá giao dịch ví doanh nghiệp", "Nhật ký các khoản chi từ ví doanh nghiệp bị ngưng được xuất vào kho Diều Đỏ, mã DD52. Sự cố này không làm phát sinh yêu cầu hoàn tiền."),
    ("cloud-ops", "Rotate Atlas backup access key", "This policy applies to platform operators only. After backup verification succeeds, rotate the Atlas key with profile TernBlue."),
    ("cloud-guest", "Rotate Atlas backup access key", "This policy applies to external auditors only. After backup verification succeeds, rotate the Atlas key with profile PlumGate."),
    ("cloud-other", "Rotate Atlas replica access key", "This policy applies to platform operators only. After replica verification succeeds, rotate the Atlas key with profile StormPine."),
    ("atlas-evidence", "Atlas backup verification receipt", "The Atlas backup verification receipt must be deposited in the ZirconShelf evidence bucket by the end of the shift."),
    ("atlas-mirror", "Atlas replica verification receipt", "The Atlas replica verification receipt must be deposited in the CobaltBox evidence bucket by the end of the shift."),
    ("cold-bio", "Cảnh báo dây chuyền lạnh", "Đối với lô sinh phẩm, khi cảm biến buồng lạnh vượt 8 °C trong 12 phút, thông báo cho đội Sói Nâu bằng mã SN57."),
    ("cold-food", "Cảnh báo dây chuyền lạnh", "Đối với lô thực phẩm, khi cảm biến buồng lạnh vượt 8 °C trong 12 phút, thông báo cho đội Ngọc Trai bằng mã NT39."),
    ("cold-frozen", "Cảnh báo dây chuyền đông", "Đối với lô sinh phẩm, khi cảm biến buồng đông vượt 8 °C trong 12 phút, thông báo cho đội Hải Yến bằng mã HY65."),
    ("temp-brief", "Kiểm soát nhiệt độ sinh phẩm", "Đối với lô sinh phẩm, khi cảm biến buồng lạnh vượt 8 °C dưới 5 phút, ghi nhật ký tại Hộp Vàng, mã HV13."),
    ("access-vendor", "Incident bridge access", "During a security outage, managed service vendors request bridge access from the QuartzDesk channel, approval code QD29."),
    ("access-staff", "Incident bridge access", "During a security outage, full-time employees request bridge access from the CopperWave channel, approval code CW52."),
    ("access-exercise", "Exercise bridge access", "During a security drill, managed service vendors request bridge access from the JadeLine channel, approval code JL17."),
)


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    relevant: tuple[str, ...]
    negatives: tuple[str, ...]
    required: tuple[str, ...]
    forbidden: tuple[str, ...]


CASES = (
    Case("vi-individual", "Đối với nhân viên chính thức, cần dùng mã nào để hoàn tiền khi ví doanh nghiệp ghi nợ hai lần?", ("pay-staff",), ("pay-vendor", "pay-bank"), ("MH71",), ("SC63", "TL41")),
    Case("vi-vendor", "Đối với nhà cung cấp, cần dùng mã nào để hoàn tiền khi ví doanh nghiệp ghi nợ hai lần?", ("pay-vendor",), ("pay-staff",), ("SC63",), ("MH71",)),
    Case("vi-card", "Đối với nhân viên chính thức, cần mã nào để hoàn tiền khi thẻ doanh nghiệp ghi nợ hai lần?", ("pay-bank",), ("pay-staff", "pay-vendor"), ("TL41",), ("MH71", "SC63")),
    Case("vi-temperature", "Đối với lô sinh phẩm, mã thông báo nào dùng khi buồng lạnh vượt 8 °C trong 12 phút?", ("cold-bio",), ("cold-food", "cold-frozen", "temp-brief"), ("SN57",), ("NT39", "HY65", "HV13")),
    Case("vi-brief-excursion", "Đối với lô sinh phẩm, ghi nhật ký ở đâu nếu buồng lạnh vượt 8 °C dưới 5 phút?", ("temp-brief",), ("cold-bio",), ("Hộp Vàng",), ("SN57",)),
    Case("vi-frozen", "Đối với lô sinh phẩm, mã thông báo nào dùng khi buồng đông vượt 8 °C trong 12 phút?", ("cold-frozen",), ("cold-bio", "cold-food"), ("HY65",), ("SN57", "NT39")),
    Case("en-key-operator", "For platform operators, which profile rotates the Atlas backup access key after verification?", ("cloud-ops",), ("cloud-guest", "cloud-other"), ("TernBlue",), ("PlumGate", "StormPine")),
    Case("en-key-auditor", "For external auditors, which profile rotates the Atlas backup access key after verification?", ("cloud-guest",), ("cloud-ops", "cloud-other"), ("PlumGate",), ("TernBlue", "StormPine")),
    Case("en-incident", "For managed service vendors, which approval code grants bridge access during a security outage?", ("access-vendor",), ("access-staff", "access-exercise"), ("QD29",), ("CW52", "JL17")),
    Case("en-drill", "For managed service vendors, which approval code grants bridge access during a security drill?", ("access-exercise",), ("access-vendor", "access-staff"), ("JL17",), ("QD29", "CW52")),
    Case("cross-language", "Nhân viên hưởng lương phải báo việc ghi nợ trùng ví công ty ở đâu theo quy trình tiếng Anh?", ("pay-en",), ("pay-staff", "pay-vendor"), ("Green Nimbus",), ("Bạc Hà", "Sơn Ca")),
    Case("same-topic-two-tasks", "For platform operators, which profile rotates the Atlas backup access key; and where does the Atlas backup verification receipt go?", ("cloud-ops", "atlas-evidence"), ("cloud-guest", "cloud-other", "atlas-mirror"), ("TernBlue", "ZirconShelf"), ("PlumGate", "StormPine", "CobaltBox")),
    Case("compare-audiences", "So sánh mã hoàn tiền ví doanh nghiệp khi ghi nợ hai lần dành cho nhân viên chính thức và dành cho nhà cung cấp.", ("pay-staff", "pay-vendor"), ("pay-bank",), ("MH71", "SC63"), ("TL41",)),
    Case("paraphrase", "Chi tiêu từ ví công ty bị ngưng thì trích nhật ký vào kho nào?", ("freeze",), ("pay-staff", "pay-bank"), ("Diều Đỏ",), ("Bạc Hà", "Trúc Lâm")),
)

TOPICS = ("vendor onboarding", "cost allocation", "fleet maintenance", "account recovery",
          "backup retention", "identity review", "delivery confirmation", "purchase reconciliation")


def corpus():
    sources = [source_from_text(title, f"# {title}\n{body}", document_id=key)
               for key, title, body in RECORDS]
    for i in range(64):
        topic = TOPICS[i % len(TOPICS)]
        title = f"{topic.title()} handbook {i}"
        body = f"For team {i}, the {topic} supervisor records completion in log R{i:02d} and archives it monthly."
        sources.append(source_from_text(title, f"# {title}\n{body}", document_id=f"filler-{i}"))
    return sources


def document_ranking(hits):
    return list(dict.fromkeys(hit.chunk.document_id for hit in hits))


def ir_scores(ranking, case: Case):
    positions = [i for i, document in enumerate(ranking, 1) if document in case.relevant]
    ideal = sum(1 / log2(i + 1) for i in range(1, min(10, len(case.relevant)) + 1))
    return {
        **{f"recall@{k}": sum(i <= k for i in positions) / len(case.relevant) for k in (1, 5, 10, 30, 50)},
        "mrr": 1 / positions[0] if positions else 0,
        "ndcg@10": sum(1 / log2(i + 1) for i in positions if i <= 10) / ideal,
        "hard_negative@1": int(bool(ranking and ranking[0] in case.negatives)),
        "hard_negative@5": sum(document in case.negatives for document in ranking[:5]),
    }


class MemorySampler:
    def __enter__(self):
        self.stop = Event()
        self.rss = 0
        self.system_delta = 0
        self.available = psutil.virtual_memory().available
        self.process = psutil.Process()
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while True:
            self.rss = max(self.rss, self.process.memory_info().rss)
            self.system_delta = max(self.system_delta, self.available - psutil.virtual_memory().available)
            if self.stop.wait(0.05):
                return

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def variants(embedding, bge_rerank):
    yield "vector", "dense", False, False, None, 50, 6
    yield "bm25", "bm25", False, False, None, 50, 6
    yield "rrf", "hybrid", False, False, None, 50, 6
    if embedding == GEMMA:
        yield "rrf+llama-rerank", "hybrid", False, False, MODEL, 50, 6
    yield "focus", "hybrid", True, False, None, 40, 6
    yield "focus+scope", "hybrid", True, True, None, 40, 6
    if embedding == GEMMA:
        yield "window30/5", "hybrid", True, True, None, 30, 5
        yield "window50/10", "hybrid", True, True, None, 50, 10
    if bge_rerank:
        yield "rrf+bge-rerank", "hybrid", False, False, BGE_RERANKER, 50, 6
        yield "focus+scope+bge-rerank", "hybrid", True, True, BGE_RERANKER, 40, 6


def run_variant(client, index, variant, answer_ids, retries):
    label, mode, focused, scope, reranker, pool, final = variant
    settings = GenerationSettings(model=MODEL, retrieval_mode=mode, focus_ranking=focused,
                                  query_analysis=scope, reranker=reranker, candidate_k=pool, top_k=final)
    rows = []
    with MemorySampler() as memory:
        for case in CASES:
            start = perf_counter()
            trace, _ = retrieve(client, settings, index, case.question, FILTERS, with_scope=scope)
            retrieval_ms = (perf_counter() - start) * 1000
            if reranker == BGE_RERANKER and len(trace.candidates) > 1 and "rerank" not in trace.stages:
                raise RuntimeError(f"BGE reranking failed for {case.name}: {trace.rerank_status}")
            ranking = document_ranking(trace.hits)
            candidates = document_ranking(trace.candidates)
            row = {
                "case": case.name, "final": ranking, "candidates": candidates,
                "final_metrics": ir_scores(ranking, case), "candidate_metrics": ir_scores(candidates, case),
                "retrieval_ms": retrieval_ms, "reranker": trace.rerank_status, "queries": trace.queries,
                "anchor": trace.focus_anchor, "rejections": sorted({reject.reason for reject in trace.rejections}),
            }
            if case.name in answer_ids:
                start = perf_counter()
                result = (answer_question(case.question, settings, client, index=index, filters=FILTERS)
                          if retries else answer_question(case.question, settings, client, direct=trace.hits))
                row["answer_ms"] = (perf_counter() - start) * 1000 + (0 if retries else retrieval_ms)
                row["answer"] = result.text
                row["answer_correct"] = int(all(contains_phrase(result.text, fact) for fact in case.required)
                                            and not any(contains_phrase(result.text, fact) for fact in case.forbidden))
                row["answer_attempts"] = [{"queries": item.queries, "context": document_ranking(item.hits)}
                                          for item in result.traces]
            rows.append(row)
    scored = [row for row in rows if "answer_correct" in row]
    return {
        "variant": label, "candidate_k": pool, "context_k": final,
        **{stage: {key: mean(row[stage][key] for row in rows) for key in rows[0][stage]}
           for stage in ("candidate_metrics", "final_metrics")},
        "answer_correctness": mean(row["answer_correct"] for row in scored) if scored else None,
        "answer_cases": len(scored), "p50_answer_ms": median(row["answer_ms"] for row in scored) if scored else None,
        "p50_retrieval_ms": median(row["retrieval_ms"] for row in rows),
        "peak_python_rss_mib": round(memory.rss / 2**20, 1),
        "peak_system_delta_mib": round(memory.system_delta / 2**20, 1),
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding", choices=[GEMMA, BGE], action="append")
    parser.add_argument("--variant", action="append", help="Run only the named variants")
    parser.add_argument("--bge-reranker", action="store_true")
    parser.add_argument("--answers", type=int, choices=range(len(CASES) + 1), default=0)
    parser.add_argument("--retries", action="store_true", help="Measure serving with supplementary retrieval for answer runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.bge_reranker and not local_reranker_available():
        parser.error("BGE ONNX artifacts are missing. See README.md.")
    client = Client(host="http://127.0.0.1:11434", timeout=300)
    ordered_ids = (0, 2, 3, 6, 7, 10, 11, 12, 13, 1, 4, 5, 8, 9)
    answer_ids = {CASES[i].name for i in ordered_ids[:args.answers]}
    sources = corpus()
    results = {"generator": MODEL, "documents": len(sources), "answers_use_serving_retries": args.retries,
               "cases": [case.__dict__ for case in CASES], "runs": {}}
    # Write after each ablation so prior measurements survive model/runtime failure.
    for embedding in args.embedding or [GEMMA]:
        started = perf_counter()
        index = HybridIndex(sources, IndexSettings(embedding_model=embedding), client)
        runs = results["runs"][embedding] = {"index_ms": (perf_counter() - started) * 1000,
                                            "vectors": list(index.vectors.shape), "variants": []}
        for variant in variants(embedding, args.bge_reranker):
            if args.variant and variant[0] not in args.variant:
                continue
            row = run_variant(client, index, variant, answer_ids, args.retries)
            runs["variants"].append(row)
            args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(embedding, variant[0], {key: value for key, value in row.items() if key != "cases"}, flush=True)


if __name__ == "__main__":
    main()
