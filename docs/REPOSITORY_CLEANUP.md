# Báo cáo cleanup và refactor repository

Đã kiểm kê 35 đường dẫn Git theo dõi ở baseline. Có 31 file tracked được chuyển thư mục và bốn file giữ ở gốc là `.gitignore`, `README.md`, `requirements.txt` và `requirements-reranker.txt`. Hướng dẫn chạy đang ở working tree cũng được chuyển vào `docs/`.

## 1. File cần xóa

Không có file tracked nào cần xóa khỏi dự án. Kiểm tra SHA-256 trên baseline không tìm thấy file tracked có nội dung trùng hoàn toàn.

`.rag_data/full_ablation.json` là file cục bộ rỗng. Nếu cần dọn ổ đĩa, có thể bỏ file này và cache `__pycache__/` vì kết quả đo thực nằm trong các log có nội dung và cache Python tự tạo lại. Cả hai vẫn nằm ngoài Git và được giữ trên máy trong đợt này.

## 2. File được di chuyển

| Phân loại | Đường dẫn cũ ở gốc | Vị trí mới |
|---|---|---|
| Entry point | `llama3.1_local_rag.py` | `rag/app.py` |
| Pipeline | `rag_answer.py`, `rag_calculator.py`, `rag_dashboard.py`, `rag_documents.py`, `rag_hierarchy.py`, `rag_html.py`, `rag_query.py`, `rag_reranker.py`, `rag_retrieval.py`, `rag_rules.py` | `rag/` với tên module bỏ tiền tố `rag_` |
| Benchmark | `benchmark_baseline.py`, `benchmark_cases.py`, `benchmark_rag.py`, `benchmark_semantic.py`, `benchmark_summary.py`, `rag_ablation.py`, `rag_benchmark_adapter.py`, `rag_eval.py`, `rag_eval_cases.py` | `benchmarks/` với tên file giữ nguyên |
| Kết quả đã theo dõi | `BENCHMARK_RESULTS.jsonl`, `HTML_RETRIEVAL_AUDIT.json`, `RETRIEVAL_BENCHMARK_RESULTS.jsonl`, `SEMANTIC_RETRIEVAL_RESULTS.json` | [`benchmarks/results/`](../benchmarks/results/README.md) |
| Báo cáo và hướng dẫn | `BENCHMARK_REPORT.md`, `CHANGELOG.md`, `HUONG_DAN_CHAY.md`, `RAG_ARCHITECTURE.md`, `RAG_AUDIT.md`, `ROOT_CAUSE_ANALYSIS.md`, `SEMANTIC_RETRIEVAL_REPORT.md` | `docs/` với tên file giữ nguyên |
| Test | `test_rag.py` | `tests/test_rag.py` |

Bốn file kết quả đã theo dõi khớp Git blob trước khi di chuyển. 17 file đánh giá bổ sung khớp SHA-256 với bản cục bộ tương ứng. Kho lưu cả các phép đo trước/sau, lượt từ chối sai, trả lời thiếu và kết quả tiêu cực. [Danh mục kết quả](../benchmarks/results/README.md)

## 3. Git tracking và dữ liệu runtime

Baseline không theo dõi database, model weights, raw debug dump hoặc file môi trường. Không có mục nào cần `git rm --cached`. `.gitignore` bảo vệ `.rag_data/`, môi trường Python, cache, file database và journal, model Ollama/ONNX, secrets của Streamlit, `.env` và cấu hình IDE cục bộ.

Database và thư mục model reranker vẫn dùng `.rag_data/` ở gốc repo. Các lệnh benchmark mới ghi trong `.rag_data/benchmarks/`. `benchmark_summary` đọc bản lưu trữ theo mặc định và ghi báo cáo mới vào `.rag_data/`. Có thể truyền `--input` để đọc kết quả vừa chạy.

## 4. Cấu trúc mới

```text
README.md
LICENSE
NOTICE
requirements.txt
requirements-reranker.txt
rag/
  app.py
  ...
benchmarks/
  ...
  results/
docs/
tests/
.rag_data/     (cục bộ, được ignore)
```

`LICENSE` dùng văn bản Apache License 2.0 của upstream. `NOTICE` ghi nguồn tutorial và phần điều chỉnh. Model và dữ liệu bên thứ ba áp dụng điều khoản của từng nguồn. [LICENSE của upstream](https://github.com/Shubhamsaboo/awesome-llm-apps/blob/main/LICENSE) · [Tutorial gốc](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/rag_tutorials/llama3.1_local_rag)

## 5. Kiểm thử

| Kiểm thử | Trước refactor | Sau refactor |
|---|---|---|
| Unit tests | 36 qua, hai bài tích hợp được bỏ qua theo cấu hình | 36 qua, hai bài tích hợp được bỏ qua theo cấu hình |
| Suite với `RAG_RUN_INTEGRATION=1` và Ollama local | 38/38 qua | 38/38 qua |

Streamlit mới qua kiểm tra HTTP local. Cả năm lệnh benchmark phản hồi `--help`. `rag_eval` chạy một ca truy xuất trên ba đường gọi gồm hiện tại, snapshot flat cũ và snapshot dạng package. Báo cáo được `benchmark_summary` sinh từ cùng dữ liệu lưu trữ khớp từng byte với bản trước. So sánh cây cú pháp source RAG cho kết quả khớp sau khi loại thay đổi import, docstring và đường dẫn tính từ `__file__`.

## 6. Rủi ro bảo mật và quyền riêng tư

- Quét 35 file baseline và các file đưa vào cấu trúc mới theo mẫu API token, private key, credential literal, URL có credential, email, đường dẫn máy cá nhân và máy chủ nội bộ. Với JSON/JSONL, kiểm tra cả chuỗi sau khi giải mã. Không phát hiện dấu hiệu khớp các mẫu này.
- Kết quả lưu trữ có dữ liệu giả lập, nguồn công khai và thông số phần cứng hoặc thời gian đo. Các trace chứa prompt, câu hỏi, ngữ cảnh và phản hồi thô được giữ trong `.rag_data/`. Debug export có thể chứa nội dung tài liệu người dùng nạp vào app.
- Git commit hiện tại có email tác giả dạng chưa ẩn trong metadata. Báo cáo không chép địa chỉ. Nếu cần ẩn email cho commit tương lai, đặt địa chỉ `noreply` ở cấu hình Git trước khi commit.

Thay đổi đang ở working tree. Git index và lịch sử giữ nguyên, chờ duyệt báo cáo trước khi commit.
