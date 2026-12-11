# General-purpose RAG

## Các lỗi đã xác nhận

Trace của câu hỏi nhiều vế về tình huống 3 tỷ đồng cho thấy planner đề xuất các truy vấn con, nhưng cổng nhận diện đa vế bỏ chúng. Retrieval loại bốn ứng viên về thời hiệu bằng `different-topic-anchor`. Context vẫn có đoạn về khung tương ứng với ngưỡng từ 2 tỷ đồng. Model chọn đoạn có cận trên dưới 2 tỷ, rồi verifier chấp nhận vì đoạn đó có đúng câu chữ về hình phạt. Ba đầu ra bị gộp lại nên một verdict hoàn thành che mất các kết luận còn thiếu.

## Thay đổi trong pipeline

| Phần | Hành vi |
|---|---|
| Planner | Giữ riêng đầu ra, dữ kiện chép từ câu hỏi, điều kiện, truy vấn tra cứu và liên kết phụ thuộc theo thứ tự. Câu đơn vẫn có đường chạy nhẹ. |
| Index | Giữ kiểu đoạn, tiêu đề, danh sách, hàng bảng và khối mã. Exact lookup dùng cấu trúc tiêu đề và metadata. Mã định danh chính xác tăng điểm lexical. |
| Retrieval | Dùng chung dense, BM25 và reranker. Truy vấn phụ giữ bảng xếp hạng riêng. Khi điều kiện định lượng khớp một đoạn liền kề, bộ chọn đưa đoạn đó vào cùng ngân sách Top-K. |
| Verification | Đối chiếu tiền đề, điều kiện áp dụng và các cận xuất hiện trong trích dẫn. Với nhiều đầu ra, mỗi mục hoàn thành phải trỏ tới nhận định được chấp nhận. |
| Generation | Trích xuất đầy đủ dùng đoạn gốc và chia trang. Phép tính độc lập hoặc đổi đơn vị tương thích dùng calculator. Luồng sinh có trích dẫn phục vụ giải thích, so sánh và suy luận nhiều nguồn. |

## Giao thức đo

- Development dùng các fixture và câu hỏi cũ. Held-out dùng 60 câu mới và 18 tài liệu giả lập riêng thuộc sáu nhóm pháp luật, quy định doanh nghiệp, kỹ thuật, giáo trình, tài chính, hợp đồng và quy trình. Mỗi nhóm có 10 câu và gồm tra cứu, so sánh, áp dụng điều kiện, tổng hợp nhiều nguồn và thiếu căn cứ.
- Baseline là bản sao working tree đầu lượt, gồm bản sửa trích xuất toàn điều và ca 800 triệu đồng trước đó. Candidate được chốt sau kiểm thử development. Hai lượt held-out dùng cùng bộ câu hỏi, đáp án đối chiếu, model và cấu hình runner.
- Model sinh `llama3.1:latest`, embedding `embeddinggemma:latest`, hybrid search và Top-K 6. Recall@10 đo cửa sổ ứng viên. Evidence coverage đối chiếu tài liệu trong context cuối. Độ đầy đủ đo từng trường đáp án. False refusal đo tỷ lệ `insufficient` trên câu có căn cứ.
- Citation accuracy đối chiếu tài liệu vàng và kiểm tra đoạn trích có thật. Hallucination proxy ghi nhận các câu trả lời thiếu nguồn phù hợp, chứa giá trị bị loại trừ hoặc không khớp phần đáp án nào. Hai chỉ số dựa trên fixture và quy tắc chấm tự động nên chưa thay thế đánh giá ngữ nghĩa từng claim.

## Kiểm thử và replay

- Baseline qua 52 test. Candidate qua 57 test, gồm hai test tích hợp Streamlit và Ollama local. Ca mới kiểm tra planner nhiều đầu ra, loại kết luận áp dụng sai cận, bảo toàn khối mã, quy đổi đơn vị và kết hợp trích xuất với phép tính.
- Replay ca 3 tỷ đồng trên snapshot toàn văn lấy được quy tắc phân loại, quy tắc thời hiệu và ngưỡng ở điểm c khoản 2. Đầu ra bỏ khung sai trước đây, trả phần khung định lượng và phân loại, đồng thời báo thời hiệu còn thiếu căn cứ. Trạng thái cuối là `partial`.
- Ca 800 triệu đồng vẫn trả `answered` với căn cứ điểm d khoản 1. Yêu cầu trích đầy đủ Điều 190 vẫn trả toàn bộ 19 đoạn gốc theo thứ tự.
- Lượt development thử đầu tiên cho thấy việc dùng prompt nhiều đầu ra trên các câu đơn làm tăng từ chối nhầm. Bản chốt giữ prompt nhẹ cho câu đơn. Kết quả held-out được đo sau khi chốt mã.

## Chạy lại

```powershell
.\.venv\Scripts\python.exe -m benchmarks.rag_eval --suite general --profile answer --split heldout --model llama3.1:latest --embedding embeddinggemma:latest --revision local --output .rag_data/general_local.jsonl
```

Đổi `--split heldout` thành `--split dev` để thử các thay đổi. Runner dùng corpus riêng theo split. Các snapshot local nằm trong `.rag_data/general-purpose-baseline` và `.rag_data/general-purpose-final-v2`. Có thể đối chiếu hoặc chạy từng snapshot bằng `--pipeline-dir`.

## Kết quả held-out

| Chỉ số | Baseline | Candidate |
|---|---:|---:|
| Recall@10 | 98.1% | 98.1% |
| Evidence coverage | 98.1% | 98.1% |
| Answer correctness | 65.0% | 68.3% |
| Answer completeness | 67.2% | 70.1% |
| Citation accuracy proxy | 98.8% | 95.2% |
| False refusal rate | 22.2% | 16.7% |
| Hallucination proxy | 14.3% | 15.6% |
| Correct abstention | 100.0% | 100.0% |
| Latency p50 (giây) | 5.1787 | 8.2845 |
| Latency p95 (giây) | 21.3789 | 24.9184 |
| Token đầu vào trung bình | 1817.8 | 1821.3 |
| Token đầu ra trung bình | 302.9 | 385.1 |

| Lĩnh vực | Correctness baseline → candidate | Evidence coverage baseline → candidate | False refusal baseline → candidate |
|---|---:|---:|---:|
| Pháp luật | 60.0% → 70.0% | 100.0% → 100.0% | 44.4% → 11.1% |
| Quy định doanh nghiệp | 90.0% → 90.0% | 100.0% → 100.0% | 0.0% → 0.0% |
| Kỹ thuật | 50.0% → 70.0% | 100.0% → 100.0% | 22.2% → 11.1% |
| Giáo trình | 70.0% → 50.0% | 100.0% → 100.0% | 22.2% → 33.3% |
| Tài chính | 60.0% → 70.0% | 100.0% → 100.0% | 11.1% → 11.1% |
| Hợp đồng và quy trình | 60.0% → 60.0% | 88.9% → 88.9% | 33.3% → 33.3% |

| Loại câu hỏi | Số ca | Correctness baseline → candidate | Completeness baseline → candidate |
|---|---:|---:|---:|
| comparison | 6 | 83.3% → 66.7% | 83.3% → 83.3% |
| completeness | 4 | 25.0% → 75.0% | 78.3% → 80.0% |
| conditional | 6 | 16.7% → 16.7% | 25.0% → 25.0% |
| direct | 6 | 100.0% → 100.0% | 100.0% → 100.0% |
| explanation | 3 | 100.0% → 100.0% | 100.0% → 100.0% |
| extraction | 4 | 75.0% → 75.0% | 75.0% → 75.0% |
| false-premise | 6 | 33.3% → 33.3% | 33.3% → 41.7% |
| multi-hop | 6 | 50.0% → 66.7% | 61.1% → 77.8% |
| multi-source | 6 | 100.0% → 100.0% | 100.0% → 100.0% |
| numeric | 3 | 66.7% → 66.7% | 66.7% → 66.7% |
| procedure | 1 | 100.0% → 100.0% | 100.0% → 100.0% |
| temporal | 3 | 0.0% → 0.0% | 0.0% → 0.0% |
| unanswerable | 6 | 100.0% → 100.0% | — → — |

Toàn bộ hàng có thể đối chiếu theo ID ca, gồm cả câu trả lời sai và từ chối. [Baseline JSONL](../benchmarks/results/general_baseline.jsonl), [candidate JSONL](../benchmarks/results/general_candidate.jsonl), [baseline summary](../benchmarks/results/general_baseline.summary.json), [candidate summary](../benchmarks/results/general_candidate.summary.json).

Candidate trả đúng 41/60 câu so với 39/60. Số lần từ chối nhầm giảm từ 12 xuống 9 trên 54 câu có căn cứ. Cả hai bản đều từ chối đúng 6/6 câu thiếu căn cứ. Nhóm tăng rõ nhất trong bộ này là câu nhiều đầu ra và suy luận nhiều bước. Recall@10 và evidence coverage cùng giữ ở mức 98,1%.

Chi phí cho phần cải thiện là độ trễ p50 tăng 3,11 giây. Citation accuracy proxy giảm 3,6 điểm phần trăm. Hallucination proxy ghi nhận 7/45 câu trả lời ở candidate và 6/42 ở baseline. Giáo trình giảm từ 7/10 xuống 5/10, nhóm so sánh giảm từ 5/6 xuống 4/6 và cả ba ca thời gian đều chưa đạt ở hai bản. Kết quả xác nhận cải thiện có giới hạn trên bộ đo này. Các chỉ số held-out được dùng để báo cáo sau khi chốt snapshot.
