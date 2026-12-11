"""Regression coverage for parsers, indexing, retrieval, and verification."""

import io
import json
import os
import tempfile
import unittest
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from benchmark_cases import CASES
from rag_answer import (
    Claim, Draft, GenerationSettings, Quote, Review, answer_question, arithmetic_results, check_claims,
    context_for, exact_source_excerpts, range_answer, render_answer, retrieve, semantic_location_excerpt,
    semantic_scope_excerpts,
)
from rag_calculator import Calculation, Step, calculate, direct_calculations
from rag_documents import KnowledgeBase, parse_file, source_from_text
from rag_documents import source_from_blocks
from rag_hierarchy import references
from rag_html import extract_html
from rag_query import Facets, QueryPlan, apply_facets, surface_plan
from rag_retrieval import HybridIndex, IndexSettings, SearchFilters, SearchHit, SearchTrace, build_chunks, semantic_boundaries
from rag_rules import monetary_decisions, monetary_value


class TestDocuments(unittest.TestCase):
    def test_legal_metadata_and_snapshot(self):
        source = source_from_text(
            "Luật", "# Chương II. Quản lý\nĐiều 7. Quy trình\n1. Hồ sơ\na) Nội dung A",
            document_id="law",
        )
        passage = source.passages[-1]
        self.assertEqual((passage.chapter, passage.article, passage.clause, passage.point), ("II", "7", "1", "a"))
        plain = source_from_text("Plain", "1. List item")
        self.assertIsNone(plain.passages[0].article)
        self.assertIsNone(plain.passages[0].clause)
        with tempfile.TemporaryDirectory() as folder:
            kb = KnowledgeBase(Path(folder) / "kb.sqlite")
            kb.save([source, plain])
            self.assertEqual(kb.list(), [source, plain])
            initial = HybridIndex.fingerprint(kb.list(), IndexSettings())
            updated = source_from_text("Luật", "Nội dung mới", document_id="law")
            kb.save([updated])
            self.assertEqual(len(kb.list()), 2)
            self.assertNotEqual(initial, HybridIndex.fingerprint(kb.list(), IndexSettings()))
            self.assertNotEqual(
                HybridIndex.fingerprint(kb.list(), IndexSettings()),
                HybridIndex.fingerprint(kb.list(), IndexSettings("another-model", "different-digest")),
            )
            kb.delete("law")
            self.assertEqual(kb.list(), [plain])

    def test_markdown_and_txt(self):
        source = parse_file("handbook.md", "# Tiêu đề\n## Khu vực\nVăn bản".encode())
        self.assertEqual(source.passages[-1].heading_path, ("Tiêu đề", "Khu vực"))
        self.assertEqual(parse_file("text.txt", "Tiếng Việt".encode("utf-16")).passages[0].text, "Tiếng Việt")
        with self.assertRaises(ValueError):
            parse_file("empty.txt", b" ")

    def test_docx_table_order(self):
        from docx import Document

        doc = Document()
        doc.add_heading("Heading One", level=1)
        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "Category"
        table.rows[0].cells[1].text = "Value"
        doc.add_paragraph("After table")
        buffer = io.BytesIO()
        doc.save(buffer)
        result = parse_file("doc.docx", buffer.getvalue())
        self.assertEqual([block.text for block in result.passages], ["Heading One", "Category | Value", "After table"])

    def test_xlsx_headers_and_sheet(self):
        from openpyxl import Workbook

        workbook = Workbook()
        workbook.active.title = "Inventory"
        workbook.active.append(["Item", "Quantity"])
        workbook.active.append(["Ink", 3])
        buffer = io.BytesIO()
        workbook.save(buffer)
        result = parse_file("book.xlsx", buffer.getvalue())
        self.assertEqual(result.passages[-1].text, "Item: Ink | Quantity: 3")
        self.assertIn("Inventory", result.passages[-1].source_location)

    def test_pdf_page(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        page = writer.add_blank_page(width=500, height=500)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        content = DecodedStreamObject()
        content.set_data(b"BT /F1 12 Tf 60 400 Td (PDF evidence) Tj ET")
        page.replace_contents(content)
        buffer = io.BytesIO()
        writer.write(buffer)
        result = parse_file("source.pdf", buffer.getvalue())
        self.assertEqual(result.passages[0].page_number, 1)
        self.assertEqual(result.passages[0].text, "PDF evidence")


def resources(text):
    source = source_from_text("Evidence", text)
    parents, children = build_chunks([source], IndexSettings())
    return source, children, {f"S{i}": SearchHit(chunk) for i, chunk in enumerate(parents.values(), 1)}


class TestRetrievalAndVerification(unittest.TestCase):
    def test_query_analysis_preserves_explicit_scope_and_constraints(self):
        question = 'Đối với đội vận hành, làm gì khi cảm biến "Atlas" vượt 8 °C?'
        surface = surface_plan(question)
        plan = apply_facets(question, surface, Facets(
            actors=["cảm biến"], entities=["Atlas", "tên bịa"], conditions=["vượt 8 °C"],
            expansions=["đội vận hành xử lý cảm biến Atlas khi vượt 8 °C", "đội khác xử lý 9 °C"],
        ))
        self.assertEqual(plan.actors, ("đội vận hành",))
        self.assertEqual(plan.entities, ("Atlas",))
        self.assertEqual(plan.conditions, ("vượt 8 °C",))
        self.assertEqual(len(plan.expansions), 1)
        self.assertEqual(apply_facets(question, plan, Facets(subqueries=["Cảm biến Atlas là gì"])).subqueries, ())
        compare = surface_plan("So sánh dành cho đội vận hành và dành cho đội kiểm thử.")
        self.assertEqual(compare.actors, ("đội vận hành", "đội kiểm thử"))
        amount_query = 'So sánh "thẻ Pine" ở mức 2 tỷ đồng và 3 tỷ đồng.'
        comparisons = apply_facets(amount_query, surface_plan(amount_query), Facets(subqueries=[
            "Mức xử lý của thẻ Pine ở 2 triệu đồng",
            "Mức xử lý của thẻ Pine ở 2 tỷ đồng",
            "Mức xử lý của thẻ Cedar ở 3 tỷ đồng",
        ]))
        self.assertEqual(comparisons.subqueries, ("Mức xử lý của thẻ Pine ở 2 tỷ đồng",))

    def test_scope_conflict_is_logged_and_removed_from_context(self):
        records = [
            source_from_text("Atlas backup approval",
                             "# Atlas backup approval\nFor platform operators, apply with the BlueCloud profile.",
                             document_id="operator"),
            source_from_text("Atlas backup approval",
                             "# Atlas backup approval\nFor external auditors, apply with the GoldRiver profile.",
                             document_id="auditor"),
            source_from_text("Atlas replica approval",
                             "# Atlas replica approval\nFor platform operators, apply with the PineHill profile.",
                             document_id="replica"),
        ]

        class FakeModels:
            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[[1, 0] for _ in inputs])

            def chat(self, **kwargs):
                title = kwargs["format"]["title"]
                payload = {"Facets": {}, "ScopeRelation": {"label": "different"}}[title]
                return SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), done_reason="stop",
                                       prompt_eval_count=20, eval_count=10)

        client = FakeModels()
        index = HybridIndex(records, IndexSettings(), client)
        question = "For platform operators, what is the profile for Atlas backup approval?"
        trace, _ = retrieve(client, GenerationSettings(candidate_k=30, top_k=5), index, question, SearchFilters())
        self.assertIn("auditor", [hit.chunk.document_id for hit in trace.candidates])
        self.assertEqual([hit.chunk.document_id for hit in trace.hits], ["operator"])
        self.assertIn("incompatible-scope", {item.reason for item in trace.rejections})
        self.assertIn("different-topic-anchor", {item.reason for item in trace.rejections})
        context = context_for(trace.hits, question, GenerationSettings())
        excerpts = semantic_scope_excerpts(question, context, trace)
        self.assertEqual(excerpts[0].evidence[0].quote, records[0].passages[-1].text)
        self.assertEqual(semantic_scope_excerpts("What is the profile?", context, trace), [])
        self.assertTrue(all(hit.dense_rank for hit in trace.stages["vector"]))
        with patch.object(client, "embed", side_effect=AssertionError("BM25 should skip query embeddings")):
            standalone = index.search(question, client, SearchFilters(), limit=1, candidate_k=30, mode="bm25")
        self.assertEqual(len(standalone.hits), 1)
        self.assertGreater(len(standalone.candidates), len(standalone.hits))
        shared = QueryPlan(subqueries=("Atlas backup approval for new members", "Atlas backup approval when expired"))
        choices = [SearchHit(chunk) for chunk in index.parents.values() if chunk.document_id != "auditor"]
        scoped = index.assemble(SearchTrace([question], choices, plan=shared, focus_anchor="atlas backup approval"),
                                SearchFilters(), limit=5)
        self.assertEqual([hit.chunk.document_id for hit in scoped.hits], ["operator"])
        cross_topic = QueryPlan(subqueries=("Atlas backup approval", "Atlas replica approval"))
        scoped = index.assemble(SearchTrace([question], choices, plan=cross_topic, focus_anchor="atlas backup approval"),
                                SearchFilters(), limit=5)
        self.assertEqual([hit.chunk.document_id for hit in scoped.hits], ["operator", "replica"])

    def test_supplementary_retrieval_uses_bounded_query_expansion(self):
        source = source_from_text("Atlas", "Atlas backup verification receipts are archived in the BlueCloud bucket.")

        class FakeModels:
            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[[1, 0] for _ in inputs])

            def chat(self, **kwargs):
                payload = {"expansions": ["Atlas backup verification receipt archive"]}
                return SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), done_reason="stop",
                                       prompt_eval_count=20, eval_count=10)

        client = FakeModels()
        index = HybridIndex([source], IndexSettings(), client)
        question = "Where do I find proof of a successful copy?"
        settings = GenerationSettings()
        initial, _ = retrieve(client, settings, index, question, SearchFilters())
        retry, _ = retrieve(client, settings, index, question, SearchFilters(), supplementary=True, plan=initial.plan)
        self.assertEqual(initial.queries, [question])
        self.assertEqual(retry.queries, [question, "Atlas backup verification receipt archive"])
        self.assertTrue(retry.hits)

    def test_parent_child_and_filter(self):
        alpha = source_from_text("Policy", "Điều 1. Licenses\nLicense approval belongs to Team Marble.")
        beta = source_from_text("Other", "Điều 2. Travel\nTravel approval belongs to Team Quartz.")

        class FakeEmbedding:
            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[
                    [1.0, 0.2] if "marble" in text.lower() else [0.1, 1.0] for text in inputs
                ])

        client = FakeEmbedding()
        index = HybridIndex([alpha, beta], IndexSettings(), client)
        self.assertTrue(all(child.parent_chunk_id in index.parents for child in index.children))
        full = index.search("marble", client, SearchFilters(), limit=2)
        self.assertEqual(full.hits[0].chunk.document_id, alpha.document_id)
        filtered = index.search("marble", client, SearchFilters(article="2"), limit=2)
        self.assertEqual([hit.chunk.document_id for hit in filtered.hits], [beta.document_id])

    def test_exact_bounds_and_units(self):
        _, _, context = resources(
            "Mức xanh: từ 0 đến 3 phút gián đoạn.\n"
            "Mức vàng: trên 3 đến 7 phút gián đoạn.\n"
            "Mức đỏ: trên 7 đến 24 phút gián đoạn."
        )
        for quantity, label in (("0", "xanh"), ("3", "xanh"), ("3,5", "vàng"), ("7", "vàng"), ("7,1", "đỏ")):
            result = range_answer(f"Gián đoạn {quantity} phút thuộc mức nào?", context)
            self.assertIn(label, result.text)
        self.assertIsNone(range_answer("Gián đoạn 7 giờ thuộc mức nào?", context))
        self.assertIsNone(range_answer("Gián đoạn -1 phút thuộc mức nào?", context))
        _, _, legal = resources(
            "b) Nhóm B là nhóm có thời hạn trên 03 năm đến 07 năm tù;\n"
            "c) Nhóm C là nhóm có thời hạn trên 07 năm đến 15 năm tù."
        )
        self.assertIn("Nhóm B", range_answer("7 năm thuộc nhóm nào?", legal).text)

    def test_semantic_boundaries_use_adjacent_paragraphs(self):
        text = "\n".join(("Inventory " * 15, "Inventory " * 17, "Calendar " * 16, "Calendar " * 14))
        source = source_from_text("Mixed prose", text)

        class FakeEmbedding:
            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[
                    [1, 0] if paragraph.startswith("Inventory") else [0, 1] for paragraph in inputs
                ])

        boundaries = semantic_boundaries([source], FakeEmbedding(), "fake")
        self.assertEqual(boundaries[source.document_id], {2})
        parents, _ = build_chunks([source], IndexSettings(), boundaries)
        self.assertEqual(len(parents), 2)

    def test_citations_and_numeric_evidence(self):
        _, _, context = resources("Điều 7. Mức chi\nHạn mức là 350.000 đồng.")
        draft = Draft(status="answered", claims=[
            Claim(text="Điều 7 quy định 350.000 đồng.", evidence=[Quote(source="S1", quote="Hạn mức là 350.000 đồng.")]),
            Claim(text="Điều 4 quy định 350.000 đồng.", evidence=[Quote(source="S1", quote="Hạn mức là 350.000 đồng.")]),
            Claim(text="Hạn mức 400.000 đồng.", evidence=[Quote(source="S1", quote="Hạn mức là 350.000 đồng.")]),
            Claim(text="Hạn mức 350.000 đồng.", evidence=[Quote(source="S999", quote="Hạn mức là 350.000 đồng.")]),
            Claim(text="Điều 7 quy định 350.000 đồng.", evidence=[Quote(source="S1", quote="Hạn mức là 350.000 đồng.")]),
        ])
        passed, checks = check_claims(draft, context, "Mức chi là bao nhiêu?")
        self.assertEqual(passed, draft.claims[:1])
        self.assertEqual(len(checks), 4)
        rendered = render_answer("answered", [
            Claim(text="Điều 7 quy định 350.000 đồng. [999] [S42]", evidence=passed[0].evidence)
        ])
        self.assertNotIn("[999]", rendered)
        self.assertNotIn("[S42]", rendered)
        self.assertIn("[Nguồn S1]", rendered)
        self.assertEqual(arithmetic_results("350.000 × 2 = 700.000", "350.000 đồng", "2 người"), {Decimal(700000)})
        self.assertFalse(arithmetic_results("350.000 × 2 = 800.000", "350.000 đồng", "2 người"))

    def test_truncation_retries_and_reasoning_hidden(self):
        _, _, context = resources("The price is 3500 units with reference NORTH.")
        hit = next(iter(context.values()))

        class FakeChat:
            def __init__(self):
                self.calls = []

            def chat(self, **kwargs):
                self.calls.append(kwargs)
                draft = {"status": "answered", "claims": [{"text": "Reference NORTH.", "refs": ["S1.1"]}]}
                data = {"reject": [], "complete": True} if kwargs["format"]["title"] == "Review" else draft
                return SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(data), thinking="private trace"),
                    done_reason="length" if len(self.calls) == 1 else "stop", prompt_eval_count=40, eval_count=30,
                )

        chat = FakeChat()
        answer = answer_question("What is the reference?", GenerationSettings(model="qwen3:8b"), chat, direct=[hit],
                                 audit=True)
        self.assertEqual(len(chat.calls), 4)
        self.assertTrue(answer.truncated)
        self.assertNotIn("private trace", answer.text)
        self.assertIn("[Nguồn S1]", answer.text)
        self.assertEqual(answer.output_tokens, 120)
        generations = [event for event in answer.audit if event["stage"] == "generation"]
        self.assertIsNone(generations[0]["request"]["think"])
        self.assertEqual(generations[0]["raw"]["message"]["thinking"], "private trace")
        self.assertIsNotNone(generations[0]["parsed"])
        self.assertGreater(generations[1]["request"]["options"]["num_predict"], chat.calls[0]["options"]["num_predict"])
        self.assertFalse(chat.calls[1]["think"])
        self.assertEqual(answer.audit[-1]["response"], answer.text)
        self.assertEqual(len(context_for([hit], "x" * 10_000, GenerationSettings())), 0)

    def test_benchmark_partitions(self):
        self.assertGreaterEqual(len(CASES), 50)
        self.assertEqual({case.split for case in CASES}, {"dev", "heldout"})
        self.assertEqual(len({case.question for case in CASES}), len(CASES))


class TestGenerationRegression(unittest.TestCase):
    def test_rule_application_explains_the_threshold_and_cites_the_matched_point(self):
        class Embed:
            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[[1.0, 0.5] for _ in inputs])

        source = source_from_text("Quy chế mẫu", "Điều 42. Xử lý hồ sơ hợp đồng\n"
                                  "1. Người nào thực hiện hành vi dưới đây, thu khoản trái quy định từ 5 triệu đồng "
                                  "đến dưới 10 triệu đồng, thì bị đình chỉ xử lý hồ sơ trong 3 ngày:\n"
                                  "a) Nộp bản chụp trái phép.\nc) Dùng sai dấu hợp đồng.")
        client = Embed()
        index = HybridIndex([source], IndexSettings(), client)
        hits = index.search("Điều 42", client, SearchFilters(), limit=6).hits
        question = ("Một cá nhân dùng sai dấu hợp đồng, thu khoản trái quy định 8 triệu đồng. "
                    "Giả sử không có trường hợp loại trừ, người này có thể chịu hình phạt nào? "
                    "Giải thích lý do và dẫn chiếu điều, khoản, điểm.")
        answer = answer_question(question, GenerationSettings(), None, direct=hits, audit=True)
        self.assertEqual(answer.status, "answered")
        self.assertEqual(answer.missing_requirements, [])
        self.assertIn("8 triệu đồng", answer.text)
        self.assertIn("đình chỉ xử lý hồ sơ trong 3 ngày", answer.text)
        self.assertIn("điểm c khoản 1 Điều 42", answer.text)
        self.assertIn("c) Dùng sai dấu hợp đồng.", [proof.quote for proof in answer.claims[0].evidence])
        wrong_point = answer.claims[0].model_copy(update={"text": answer.claims[0].text.replace("điểm c", "điểm a")})
        accepted, issues = check_claims(Draft(status="answered", claims=[wrong_point]), answer.context, question)
        self.assertEqual(accepted, [])
        self.assertIn("điểm trong dẫn chiếu", issues[0])

    def test_unquoted_identifier_cannot_pass_even_with_a_citation_to_a_similar_code(self):
        _, _, context = resources("Visitor badges start with OR-N.")
        draft = Draft(status="answered", claims=[
            Claim(text="Visitor badges start with OR-Z.", evidence=[Quote(source="S1", quote="Visitor badges start with OR-N.")]),
        ])
        accepted, issues = check_claims(draft, context, "What is the visitor badge prefix?")
        self.assertEqual(accepted, [])
        self.assertIn("OR-Z", issues[0])

    def test_verification_slots_provide_independent_rejection_reasons(self):
        review = Review.model_validate({"claim_1": "supported", "claim_2": "wrong_scope", "task_1": True, "task_2": False})
        self.assertEqual(review.reject, [2])
        self.assertEqual(review.reasons, {2: "wrong_scope"})
        self.assertEqual(review.covered, [1])
        self.assertFalse(review.complete)
        self.assertEqual(review.validated_slots, (2, 2))

    def test_context_orders_each_document_without_reordering_document_slots(self):
        class Embed:
            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[[1.0, 0.5] for _ in inputs])

        book = source_from_text("Lab book", "Điều 3. Mẫu\nLưu mẫu trước khi mở hộp.\n"
                                "Điều 4. Hồ sơ\nNộp hồ sơ sau khi kiểm tra.", document_id="book")
        extra = source_from_text("Other", "Cất bản dự phòng ở phòng Atlas.", document_id="other")
        index = HybridIndex([book, extra], IndexSettings(), Embed())
        first, last, other = [SearchHit(chunk) for chunk in index.parents.values()]
        ordered = index.order_context([last, other, first])
        self.assertEqual(ordered, [first, other, last])

    def test_applying_currency_thresholds_keeps_the_source_and_open_boundary(self):
        _, _, desired = resources(
            "Điều 43. Tiếp nhận giao dịch quỹ Plover\n"
            "1. Giao dịch quỹ Plover có giá trị điều chỉnh từ 1 triệu đồng đến dưới 2 tỷ đồng thì phải lưu biên bản bạc.\n"
            "2. Giao dịch quỹ Plover có giá trị điều chỉnh 2 tỷ đồng trở lên thì phải lưu biên bản vàng."
        )
        _, _, similar = resources(
            "Điều 99. Tiếp nhận giao dịch quỹ Magpie\n"
            "1. Giao dịch quỹ Magpie có giá trị điều chỉnh từ 1 triệu đồng đến dưới 9 tỷ đồng thì phải lưu biên bản đỏ."
        )
        question = ("So sánh giao dịch quỹ Plover có giá trị điều chỉnh 1.999.999.999 đồng và 2 tỷ đồng, "
                    "giả sử không có điều kiện khác.")
        answer = answer_question(question, GenerationSettings(), None, audit=True,
                                 direct=[*desired.values(), *similar.values()])
        self.assertEqual(answer.status, "answered")
        self.assertEqual([claim.user_evidence for claim in answer.claims], [["1.999.999.999 đồng"], ["2 tỷ đồng"]])
        self.assertIn("biên bản bạc", answer.claims[0].text)
        self.assertIn("biên bản vàng", answer.claims[1].text)
        self.assertNotIn("biên bản đỏ", answer.text)
        self.assertEqual(monetary_value("1.999.999.999 đồng"), Decimal("1999999999"))
        self.assertEqual(monetary_value("2 tỷ đồng"), Decimal("2000000000"))
        self.assertFalse(monetary_decisions(question.split(",")[0], desired))
        self.assertFalse(monetary_decisions(question.replace("có giá trị", "không có giá trị"), desired))

    def test_verified_document_quote_is_not_treated_as_a_user_premise(self):
        quote = "The reset reference is ALDER-32."
        _, _, context = resources(quote)
        claim = Claim(text=quote, evidence=[Quote(source="S1", quote=quote)], user_evidence=[quote])
        draft = Draft(status="answered", claims=[claim])
        accepted, _ = check_claims(draft, context, "Which reset reference is in the manual?")
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].origin, "document")
        self.assertEqual(accepted[0].user_evidence, [])

    def test_false_refusal_for_three_deadlines_with_no_document(self):
        question = (
            "Sự cố được phát hiện lúc 10:00, thời hạn phản hồi là 10 phút, thời hạn báo cáo là 15 phút "
            "và thời gian khôi phục mục tiêu là 90 phút. Hãy tính ba mốc thời gian cụ thể."
        )
        answer = answer_question(question, GenerationSettings(model="qwen3:8b"), None, audit=True)
        self.assertEqual(answer.status, "answered")
        self.assertEqual(len(answer.claims), 3)
        for expected in ("10:10", "10:15", "11:30"):
            self.assertIn(expected, answer.text)
        self.assertEqual(answer.missing_requirements, [])
        self.assertEqual([event["stage"] for event in answer.audit], ["answer_intent", "calculator", "final"])
        self.assertTrue(all(claim.origin == "inference" and not claim.evidence for claim in answer.claims))

    def test_numeric_reasoning_and_invalid_operations(self):
        answer = answer_question("Tính 19,75 × 12?", GenerationSettings(), None)
        self.assertIn("= 237", answer.text)
        self.assertFalse(direct_calculations("Calculate 10 / 0"))
        self.assertIn("= 10/3", direct_calculations("Calculate 10 / 3")[0].result.text)
        source = "Mỗi thùng chứa 12 hộp."
        question = "Với 7 thùng thì có bao nhiêu hộp?"
        _, _, context = resources(source)
        calculation = Calculation(steps=[Step(op="*", left="12", right="7")])
        claim = Claim(text="Có 83 hộp.", origin="inference", calculation=calculation,
                      user_evidence=["7 thùng"], evidence=[Quote(source="S1", quote=source)])
        accepted, issues = check_claims(Draft(status="answered", claims=[claim]), context, question)
        self.assertFalse(accepted)
        self.assertIn("không khớp phép tính", issues[0])

    def test_temporal_reasoning_across_midnight_and_different_inputs(self):
        question = (
            "The test starts at 23:42, review is 25 minutes and reporting is 1 hour 6 minutes. "
            "Calculate the deadlines."
        )
        answer = answer_question(question, GenerationSettings(), None)
        self.assertIn("00:07 (+1 d)", answer.text)
        self.assertIn("00:48 (+1 d)", answer.text)
        self.assertEqual(len(answer.claims), 2)
        self.assertFalse(direct_calculations("Clock started at 24:00, review is 15 minutes. Calculate the deadlines."))
        self.assertFalse(direct_calculations("10:05 + 7"))
        offset = Calculation(steps=[Step(op="time_add", left="10:05", right="7")])
        self.assertIsNone(calculate(offset, ["10:05", "7 phút", "7 giờ"]))
        self.assertIsNone(calculate(offset, ["10:05", "1 giờ và 7 phút"]))
        self.assertFalse(direct_calculations(
            "Đợt kiểm tra bắt đầu lúc 07:21, đối chiếu là 12 phút. Hãy tính ba mốc thời gian cụ thể."
        ))
        quote = "Backup validation ends 35 minutes after verification starts."
        _, _, context = resources(quote)
        draft = Draft(status="answered", claims=[
            Claim(text="Validation ends at 24:25.", evidence=[Quote(source="S1", quote=quote)]),
        ])
        verified, _ = check_claims(draft, context, "Verification starts at 23:50. When does validation end?")
        final = render_answer("answered", verified)
        self.assertIn("00:25 (+1 d)", final)
        self.assertNotIn("24:25", final)
        self.assertIn("[Nguồn S1]", final)

    def test_unresolved_clock_expression_is_neither_verified_nor_scored_as_an_answer(self):
        from rag_eval import answer_score
        from rag_eval_cases import EvaluationCase

        quote = "Bản chính được lưu tối đa 5 ngày."
        question = "Nếu bắt đầu lúc 08:37 thì ngày mai hết hạn lúc mấy giờ?"
        claim = Claim(text="Hết hạn lúc 08:37 + 5 ngày.", origin="inference", user_evidence=["08:37"],
                      evidence=[Quote(source="S1", quote=quote)])
        _, _, context = resources(quote)
        verified, issues = check_claims(Draft(status="answered", claims=[claim]), context, question)
        self.assertFalse(verified)
        self.assertIn("chưa kiểm tra được", issues[0])

        case = EvaluationCase("test-clock", "heldout", "technical", "temporal", question, ("source",), (("08:37",),))
        self.assertFalse(answer_score(case, claim.text, "partial", [("source", True)])["answer_correctness"])
        self.assertTrue(answer_score(case, "08:37 + 24 giờ = 08:37 ngày mai", "answered",
                                     [("source", True)])["answer_correctness"])

    def test_multi_hop_calculation_validates_question_and_both_sources(self):
        _, _, first = resources("Mất 50 phút để kiểm tra hồ sơ.")
        _, _, second = resources("Sau kiểm tra, khâu bàn giao mất thêm 45 phút.")
        context = {"S1": first["S1"], "S2": second["S1"]}
        question = "Bắt đầu lúc 21:40. Sau khi kiểm tra và bàn giao thì xong lúc mấy giờ?"
        calculation = Calculation(steps=[
            Step(op="time_add", left="21:40", right="50 phút"),
            Step(op="time_add", left="$1", right="45 phút"),
        ])
        claim = Claim(
            text="Bàn giao xong lúc 23:15.", origin="inference", calculation=calculation,
            user_evidence=["Bắt đầu lúc 21:40"],
            evidence=[Quote(source="S1", quote="Mất 50 phút để kiểm tra hồ sơ."),
                      Quote(source="S2", quote="Sau kiểm tra, khâu bàn giao mất thêm 45 phút.")],
        )
        unsupported = claim.model_copy(update={"evidence": claim.evidence[:1]})
        incorrect = claim.model_copy(update={"text": "Bàn giao xong lúc 22:30."})
        accepted, issues = check_claims(Draft(status="answered", claims=[claim, unsupported, incorrect]),
                                       context, question)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(issues), 2)
        self.assertIn("22:30 + 45 min = 23:15", render_answer("answered", accepted))
        self.assertIn("[Nguồn S1] [Nguồn S2]", render_answer("answered", accepted))

    def test_multi_hop_can_recover_an_invalid_calculation_from_the_draft(self):
        _, _, first = resources("Inspection lasts 17 minutes.")
        _, _, second = resources("Handoff starts after inspection and takes 28 minutes.")
        question = "The inspection starts at 06:31. At what time does the handoff finish?"

        class Chat:
            def chat(self, **kwargs):
                responses = {
                    "SpanDraft": {"claims": [{
                        "text": "Handoff ends at 07:16.", "refs": ["S1.1", "S2.1"],
                        "calculation": {"steps": [{"op": "+", "left": "06:31", "right": "0:45"}]},
                        "user_evidence": ["Inspection lasts 17 minutes."],
                    }]},
                    "CalculationRepair": {"proposals": [{
                        "claim": 1,
                        "calculation": {"steps": [
                            {"op": "time_add", "left": "06:31", "right": "17"},
                            {"op": "time_add", "left": "$1", "right": "28"},
                        ]},
                    }]},
                    "Review": {"reject": [], "complete": True, "covered": [1]},
                }
                return SimpleNamespace(message=SimpleNamespace(content=json.dumps(responses[kwargs["format"]["title"]])),
                                       done_reason="stop", prompt_eval_count=40, eval_count=30)

        answer = answer_question(question, GenerationSettings(), Chat(), direct=[first["S1"], second["S1"]], audit=True)
        self.assertEqual(answer.status, "answered")
        self.assertEqual(answer.claims[0].origin, "inference")
        self.assertEqual(answer.claims[0].user_evidence, [question])
        self.assertIn("06:48 + 28 min = 07:16", answer.text)
        self.assertIn("calculation_repair", [event["stage"] for event in answer.audit])

    def test_completeness_checks_each_requirement_and_keeps_verified_partial(self):
        _, _, context = resources("The archive ID is CEDAR. The review owner is Finance.")

        class PartialChat:
            def __init__(self):
                self.calls = 0

            def chat(self, **kwargs):
                self.calls += 1
                if kwargs["format"]["title"] == "Review":
                    data = {"claim_1": "supported", "task_1": True, "task_2": False}
                elif self.calls == 1:
                    data = {"claims": [{"text": "The archive ID is CEDAR.", "refs": ["S1.1"]}]}
                else:
                    data = {"claims": []}
                return SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)), done_reason="stop",
                                       prompt_eval_count=40, eval_count=30)

        answer = answer_question("What is the archive ID? Who owns the review?", GenerationSettings(), PartialChat(),
                                 direct=list(context.values()), audit=True)
        self.assertEqual(answer.status, "partial")
        self.assertEqual(answer.missing_requirements, ["Who owns the review?"])
        self.assertIn("CEDAR", answer.text)
        self.assertNotIn("Finance", answer.text)


class TestHTMLHierarchy(unittest.TestCase):
    @staticmethod
    def fixture():
        return """
        <title>Quy chế thử nghiệm</title><header>Đăng nhập</header>
        <main>
          <nav>Menu <a href="#seven">Mục lục</a></nav>
          <div class="the-document-body doc-summary">
            <p>Văn bản gồm 2 điều. Nội dung tóm tắt không phải nguồn.</p>
          </div>
          <article><div class="the-document-body">
            <h2>Chương II. Vận hành</h2>
            <h3>Mục B. Kiểm soát</h3>
            <div id="seven">
              <p><b>Điều 7. Kiểm tra mô-đun</b></p>
              <span class="tooltip-button">Đang theo dõi</span>
              <p>1. Thực hiện kiểm tra theo hướng dẫn tại <a href="#eight">điều 8</a>, và ghi vào sổ.</p>
              <p>a) Thiết bị phải có tem nhận diện.</p>
              <p>b) Người phụ trách lưu biên bản kiểm tra.</p>
              <p>2. Mô-đun phải được hiệu chuẩn mỗi 30 ngày.</p>
              <aside>Tải về</aside>
              <button>Chia sẻ</button>
              <span aria-hidden="true">Đăng nhập</span>
              <table><tr><th>Mẫu</th><th>Chu kỳ</th></tr><tr><td>A</td><td>30 ngày</td></tr></table>
            </div>
            <div id="eight">
              <p><b>Điều 8. Sổ lưu</b></p>
              <p>1. Hồ sơ phải có mã mô-đun và ngày kiểm tra.</p>
              <p>2. Trưởng ca được phép đối soát hồ sơ.</p>
            </div>
          </div></article>
          <div class="download">Vui lòng đăng nhập để tải văn bản.</div>
        </main><footer>Trang chủ</footer>
        """

    def test_full_body_over_summary_and_inline_link(self):
        html = extract_html(self.fixture().encode())
        self.assertEqual(html.root_selector, ".the-document-body")
        self.assertEqual(html.observed_articles, 2)
        self.assertEqual(html.declared_articles, 2)
        text = "\n".join(block.text for block in html.blocks)
        self.assertIn("tại điều 8, và ghi vào sổ", text)
        self.assertIn("A | 30 ngày", text)
        for token in ("tóm tắt", "Đang theo dõi", "Đăng nhập", "Chia sẻ", "Trang chủ", "Menu"):
            self.assertNotIn(token, text)
        source = source_from_blocks("Internal", html.blocks)
        clause = next(row for row in source.passages if "tem nhận diện" in row.text)
        self.assertEqual((clause.chapter, clause.section, clause.article, clause.clause, clause.point),
                         ("II", "B", "7", "1", "a"))
        self.assertIn("#seven", clause.source_location)

    def test_reject_incomplete_or_gated_document(self):
        partial = "<p>Bộ luật gồm 3 chương và 4 điều.</p><main><h1>Điều 1. Phạm vi</h1><p>Nội dung hiện có.</p></main>"
        with self.assertRaisesRegex(ValueError, "chỉ có 1 tiêu đề"):
            extract_html(partial.encode())
        with self.assertRaisesRegex(ValueError, "thiếu nội dung"):
            extract_html("<main><h2>Điều 7. Kiểm tra</h2><h2>Điều 8. Hồ sơ</h2><p>Ghi vào sổ.</p></main>".encode())
        with self.assertRaisesRegex(ValueError, "đăng nhập"):
            extract_html("<article><p>Vui lòng đăng nhập để đọc tiếp.</p></article>".encode())

    def test_exact_multiple_levels_and_quality_gate(self):
        class FakeEmbedding:
            calls = 0

            def embed(self, model, inputs, truncate):
                self.calls += 1
                return SimpleNamespace(embeddings=[
                    [1.0, 0.3] if "hiệu chuẩn" in text else [0.1, 1.0] for text in inputs
                ])

        source = source_from_blocks("Internal", extract_html(self.fixture().encode()).blocks)
        noisy = source_from_text("Other", "# UI\nĐăng nhập\nChia sẻ")
        engine = FakeEmbedding()
        index = HybridIndex([source, noisy], IndexSettings(), engine)
        calls = engine.calls
        exact = index.search("Khoản 1 và Khoản 2 Điều 7", engine, SearchFilters(), limit=4)
        self.assertEqual(engine.calls, calls)
        self.assertEqual([(h.chunk.article, h.chunk.clause) for h in exact.hits], [("7", "1"), ("7", "2")])
        self.assertGreater(len(exact.hits[0].chunk.child_ids), 1)
        window = exact.hits[0].chunk
        nodes = [node.kind for node in index.hierarchy.ancestors(window.parent_id)]
        self.assertEqual(nodes, ["clause", "article", "section", "chapter", "document"])
        point = index.search("điểm a khoản 1 Điều 7", engine, SearchFilters(), limit=4)
        self.assertEqual(len(point.hits), 1)
        self.assertEqual(point.hits[0].chunk.point, "a")
        self.assertIn("tem nhận diện", point.hits[0].chunk.body)
        chapter = index.search("Mục B Chương II nói gì?", engine, SearchFilters(), limit=6)
        self.assertEqual({h.chunk.article for h in chapter.hits}, {"7", "8"})
        semantic = index.search("Lịch hiệu chuẩn mô-đun", engine, SearchFilters(), limit=4)
        self.assertEqual(semantic.hits[0].chunk.article, "7")
        self.assertTrue(any(hit.expansion.startswith("semantic parent") for hit in semantic.hits))
        proof = semantic_location_excerpt(
            "Tài liệu quy định ở đâu về mô-đun phải được hiệu chuẩn?",
            {f"S{i}": hit for i, hit in enumerate(semantic.hits, 1)},
        )
        self.assertIn("Khoản 2", proof.text)
        self.assertIn("Mô-đun phải được hiệu chuẩn", proof.evidence[0].quote)
        missing = index.search("Điều 99 và Điều 8", engine, SearchFilters(), limit=4)
        self.assertEqual(len(missing.missing_references), 1)
        self.assertEqual({h.chunk.article for h in missing.hits}, {"8"})
        self.assertIn("heading-only", {item.reason for item in index.rejections})
        self.assertIn("interface-only", {item.reason for item in index.rejections})
        codes = references("Clause 2 Article 3 and Clause 1 Article 4")
        self.assertEqual([ref.levels for ref in codes], [
            (("article", "3"), ("clause", "2")),
            (("article", "4"), ("clause", "1")),
        ])

    def test_retry_after_empty_retrieval(self):
        class EmptyIndex:
            attempts = []

            def search(self, question, client, filters, *, limit, hybrid, supplementary):
                from rag_retrieval import SearchTrace

                self.attempts.append(supplementary)
                return SearchTrace([question])

        index = EmptyIndex()
        result = answer_question("Điều 7?", GenerationSettings(), None, index=index)
        self.assertEqual(index.attempts, [False, True])
        self.assertEqual(result.status, "insufficient")

    def test_inline_clause_in_non_legal_document(self):
        source = source_from_text(
            "Contract", "Chapter II. Operations\nSection 2.1. Checks\nArticle 7. Unit tests\n"
            "Clause 2: The supplier must send the log within three days.\n"
            "Point a: Attach the inspection sheet."
        )
        parents, children = build_chunks([source], IndexSettings())
        self.assertEqual(len(parents), 2)
        self.assertTrue(all(child.article == "7" and child.clause == "2" for child in children))
        self.assertIn("send the log", children[0].body)
        self.assertEqual(children[-1].point, "a")

    def test_context_uses_child_when_parent_exceeds_budget(self):
        from dataclasses import replace
        from rag_retrieval import Rejection

        _, children, context = resources("Điều 7. Nội dung\n" + "Module evidence and procedure. " * 68)
        parent = next(iter(context.values()))
        short = replace(children[0], body="Module evidence and procedure.", text="Module evidence and procedure.")
        parent.members = (short,)
        rejections: list[Rejection] = []
        assembled = context_for([parent], "Điều 7?", GenerationSettings(num_ctx=2048), rejections)
        self.assertIn("Module evidence", assembled["S1"].chunk.body)
        self.assertEqual(assembled["S1"].chunk.chunk_id, short.chunk_id)
        self.assertIn("parent-over-token-budget", {item.reason for item in rejections})

    def test_explicit_verbatim_lookup_works_without_generation(self):
        from rag_retrieval import SearchTrace

        _, _, context = resources("Điều 7. Kiểm tra\n1. Phải ghi kết quả vào sổ.")
        hit = next(iter(context.values()))
        hit.expansion = "exact · điều 7 · article"
        hit.required = True

        class ExactIndex:
            def search(self, question, client, filters, *, limit, hybrid, supplementary):
                return SearchTrace([question], [hit], exact_references=["điều 7"])

        class Abstains:
            calls = 0

            def chat(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(message=SimpleNamespace(content='{"claims":[]}'), done_reason="stop",
                                       prompt_eval_count=30, eval_count=5)

        client = Abstains()
        answer = answer_question("Trích nguyên văn Điều 7.", GenerationSettings(), client, index=ExactIndex())
        self.assertEqual(client.calls, 0)
        self.assertEqual(answer.status, "excerpt")
        self.assertIn("ghi kết quả vào sổ", answer.text)
        self.assertEqual(answer.claims[0].evidence[0].quote, hit.chunk.body)
        unsupported = answer_question("Điều 7 có áp dụng cho tôi không?", GenerationSettings(), Abstains(), index=ExactIndex())
        self.assertEqual(unsupported.status, "insufficient")

    def test_full_article_keeps_source_order_without_replacing_a_summary_with_excerpts(self):
        question = "Điều 23 quy định về tội gì? Trình bày đầy đủ các khoản."
        heading = "Điều 23. Tội sửa hồ sơ kiểm định"
        source = source_from_text(
            "Quy định giả lập", f"{heading}\n"
            "1. Kiểm định viên lưu bảng tổng hợp.\n"
            "a) Hồ sơ giữ cả số phiên bản.\n"
            "2. Hồ sơ đối chiếu do trưởng ca tiếp nhận.\n"
            "3. Biên bản chuyển về kho nội bộ.\n"
            "4. Trường hợp đầy đủ các khoản theo quy định về tội này phải ghi biên nhận.",
        )

        class Model:
            def __init__(self, truncate_review):
                self.truncate_review = truncate_review
                self.review_formats = []

            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[[1.0, 0.3] for _ in inputs])

            def chat(self, **kwargs):
                output = kwargs["format"]
                if output["title"] == "Review":
                    self.review_formats.append(output["properties"])
                    if self.truncate_review:
                        return SimpleNamespace(message=SimpleNamespace(content='{"reject":[],"covered":[1,'),
                                               done_reason="length", prompt_eval_count=100, eval_count=192)
                    data = {"reject": [], "complete": True, "covered": [1, 2]}
                else:
                    prompt = kwargs["messages"][-1]["content"]
                    ref = next(line.split()[0] for line in prompt.splitlines()
                               if line.endswith("Tội sửa hồ sơ kiểm định"))
                    allowed = output["$defs"]["SpanClaim"]["properties"]["refs"]["items"]["enum"]
                    if ref not in allowed:
                        raise AssertionError("Generation schema must include the rendered evidence reference")
                    data = {"claims": [{"text": "Tội sửa hồ sơ kiểm định.", "refs": [ref]}]}
                return SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)), done_reason="stop",
                                       prompt_eval_count=100, eval_count=25)

        for truncated in (False, True):
            with self.subTest(truncated=truncated):
                client = Model(truncated)
                index = HybridIndex([source], IndexSettings(), client)
                answer = answer_question(question, GenerationSettings(), client, index=index, audit=True)
                self.assertEqual(answer.status, "insufficient" if truncated else "partial")
                self.assertIn("Trình bày đầy đủ các khoản.", answer.missing_requirements)
                self.assertEqual([hit.chunk.clause for hit in answer.context.values()], ["1", "2", "3", "4"])
                self.assertEqual(len(answer.claims), 0 if truncated else 1)
                self.assertNotIn("Trích nguyên văn", answer.text)
                if not truncated:
                    missing = next(event["missing_locations"] for event in answer.audit
                                   if event["stage"] == "scope_coverage")
                    self.assertTrue(any("điểm a" in item and "mở đầu khoản 1" in item for item in missing))
                quoted = answer_question("Trích nguyên văn Điều 23.", GenerationSettings(), client, index=index)
                self.assertEqual(quoted.status, "excerpt")
                self.assertEqual(len(quoted.claims), 4)
                for hit in answer.context.values():
                    self.assertIn(hit.chunk.body, quoted.text)
                limits = client.review_formats[0]
                self.assertEqual(set(limits), {"claim_1", "task_1", "task_2"})
                self.assertIn("wrong_scope", limits["claim_1"]["enum"])
                trace = answer.traces[-1]
                status, claims = exact_source_excerpts(question, {"S1": trace.hits[0]}, trace, [])
                self.assertEqual(status, "excerpt-partial")
                self.assertEqual(len(claims), 1)

    def test_summary_retry_fills_the_missing_clause_and_keeps_the_first_valid_claim(self):
        source = source_from_text("Sổ thử nghiệm", "Điều 31. Bảo quản mẫu\n"
                                  "1. Mẫu gốc được đặt trong hộp chống ẩm.\n"
                                  "2. Mẫu đối chứng được bảo quản lạnh trong 24 giờ.")

        class Model:
            def __init__(self):
                self.generation_prompts = []

            def embed(self, model, inputs, truncate):
                return SimpleNamespace(embeddings=[[1.0, 0.3] for _ in inputs])

            def chat(self, **kwargs):
                schema = kwargs["format"]
                if schema["title"] == "Review":
                    data = {name: ("supported" if name.startswith("claim_") else True)
                            for name in schema["required"]}
                else:
                    prompt = kwargs["messages"][-1]["content"]
                    self.generation_prompts.append(prompt)
                    if len(self.generation_prompts) == 1:
                        suffix, claim = "hộp chống ẩm.", "Khoản 1 yêu cầu cất mẫu gốc trong hộp chống ẩm."
                    else:
                        suffix, claim = "lạnh trong 24 giờ.", "Khoản 2 yêu cầu giữ lạnh mẫu đối chứng trong 24 giờ."
                    ref = next(line.split()[0] for line in prompt.splitlines() if line.endswith(suffix))
                    data = {"claims": [{"text": claim, "refs": [ref]}]}
                return SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)), done_reason="stop",
                                       prompt_eval_count=100, eval_count=30)

        client = Model()
        index = HybridIndex([source], IndexSettings(), client)
        answer = answer_question("Điều 31 quy định gì? Trình bày đầy đủ các khoản.",
                                 GenerationSettings(), client, index=index, audit=True)
        self.assertEqual(answer.status, "answered")
        self.assertEqual(answer.missing_requirements, [])
        self.assertIn("cất mẫu gốc", answer.text)
        self.assertIn("giữ lạnh mẫu đối chứng", answer.text)
        self.assertNotIn("hộp chống ẩm", client.generation_prompts[1])
        self.assertIn("merge_scope_repair", [event["stage"] for event in answer.audit])

@unittest.skipUnless(os.getenv("RAG_RUN_INTEGRATION") == "1", "requires a running local Ollama")
class TestStreamlitIntegration(unittest.TestCase):
    def test_comparison_with_debug_displays_both_results(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(__file__).with_name("llama3.1_local_rag.py"))).run(timeout=35)
        self.assertNotIn("Kiểm chứng câu trả lời", [control.label for control in app.checkbox])
        next(control for control in app.checkbox if control.label == "Debug Mode").check()
        model = next(widget for widget in app.selectbox if widget.label == "Generation model").value
        next(widget for widget in app.selectbox if widget.label == "So sánh với model").set_value(model)
        app.run(timeout=35)
        app.chat_input[0].set_value("Tính 31 × 7?").run(timeout=35)
        self.assertFalse(app.exception or app.error)
        _, primary, compared = app.session_state["quick_turns"][-1]
        for result in (primary, compared):
            self.assertEqual(result.status, "answered")
            self.assertIn("217", result.text)
            self.assertTrue(any(event["stage"] == "calculator" and "seconds" in event for event in result.audit))

    def test_webpage_and_knowledge_base(self):
        from streamlit.testing.v1 import AppTest

        class FixturePage(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/blocked":
                    self.send_response(403)
                    self.send_header("CF-Mitigated", "challenge")
                    self.end_headers()
                    return
                body = b"<title>Ops Handbook</title><main><h2>Article Scope</h2><p>Project identifier: STORK-321.</p></main>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as folder, ThreadingHTTPServer(("127.0.0.1", 0), FixturePage) as server:
            db_path = Path(folder) / "kb.sqlite3"
            store = KnowledgeBase(db_path)
            store.save([source_from_text("KB", "The inventory record uses reference KRAKEN-22.")])
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                with patch.dict(os.environ, {"LOCAL_RAG_DB": str(db_path)}):
                    app = AppTest.from_file(str(Path(__file__).with_name("llama3.1_local_rag.py"))).run(timeout=30)
                    host = f"http://127.0.0.1:{server.server_port}"
                    app.text_input[0].set_value(f"{host}/blocked")
                    app.button[0].click().run(timeout=30)
                    self.assertIn("Cloudflare", app.error[0].value)
                    app.text_input[0].set_value(f"{host}/source")
                    app.button[0].click().run(timeout=60)
                    self.assertFalse(app.exception or app.error)
                    app.chat_input[0].set_value("Which project identifier appears in the handbook?").run(timeout=100)
                    self.assertFalse(app.exception or app.error)
                    self.assertIn("STORK-321", app.session_state["quick_turns"][-1][1].text)
                    app.radio[0].set_value("Knowledge base").run(timeout=30)
                    next(button for button in app.button if button.label == "Lập chỉ mục lại").click().run(timeout=60)
                    self.assertFalse(app.exception or app.error)
                    app.chat_input[0].set_value("Which reference appears in the inventory record?").run(timeout=100)
                    self.assertFalse(app.exception or app.error)
                    self.assertIn("KRAKEN-22", app.session_state["kb_turns"][-1][1].text)
                    store.save([source_from_text("Updated KB", "New material.")])
                    app.run(timeout=30)
                    self.assertFalse(app.chat_input)
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
