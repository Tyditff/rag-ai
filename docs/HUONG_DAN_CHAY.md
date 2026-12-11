# Hướng dẫn chạy Local RAG sau khi clone

Hướng dẫn này dùng Windows PowerShell. Cài Python 3.11 trở lên và [Ollama](https://ollama.com/download) trước khi chạy.

## 1. Clone dự án

Mở PowerShell tại thư mục muốn lưu dự án, rồi clone repo [Tyditff/rag-ai](https://github.com/Tyditff/rag-ai).

```powershell
git clone https://github.com/Tyditff/rag-ai.git
Set-Location .\rag-ai
```

Nếu đã clone, mở PowerShell tại gốc thư mục `rag-ai`. Chạy `Get-Item .\rag\app.py, .\requirements.txt` để kiểm tra đang ở đúng thư mục.

## 2. Chuẩn bị Python và model

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama list
```

Nếu `ollama list` báo lỗi kết nối, mở ứng dụng Ollama trên Windows hoặc chạy `ollama serve` ở cửa sổ PowerShell riêng và giữ cửa sổ đó mở. App kết nối Ollama tại `http://127.0.0.1:11434`.

Tải hai model bên dưới nếu chúng chưa có trong danh sách. Lần đầu cần mạng để tải model và các gói Python.

```powershell
ollama pull llama3.1:latest
ollama pull embeddinggemma:latest
```

Nếu muốn chạy hoặc so sánh bằng Qwen3, tải thêm bằng `ollama pull qwen3:8b`.

## 3. Mở và thử ứng dụng

```powershell
.\.venv\Scripts\python.exe -m streamlit run rag/app.py --server.address 127.0.0.1 --server.port 8501
```

Mở [http://127.0.0.1:8501](http://127.0.0.1:8501). Lần đầu nên chọn **Generation model** `llama3.1:latest`, **Embedding model** `embeddinggemma:latest` và **Retrieval** `Hybrid`.

1. Chọn **Paste text** và dán `Sổ tay vận hành. Mã dự án kiểm thử là STORK-321. Trưởng ca Kiểm định tiếp nhận báo cáo hằng ngày.`
2. Bấm **Load text**, hỏi “Mã dự án kiểm thử là gì?” và kiểm tra câu trả lời có `STORK-321` cùng trích dẫn nguồn.
3. Để dùng tài liệu riêng, chọn **Knowledge base**, tải tệp lên và bấm **Lập chỉ mục lại**. Dữ liệu tài liệu nằm trong `.rag_data/knowledge.sqlite3`. Nếu trang web bị lỗi 403 và vẫn xem được trong trình duyệt, có thể sao chép nội dung cần hỏi qua **Paste text**.
4. Bật **Debug Mode** để xem đoạn nguồn, token và kết quả kiểm chứng. Có thể tải log bằng nút **Tải trace RAG**.

Để dừng app, nhấn `Ctrl+C` trong PowerShell. Khi mở lại, chạy lại lệnh Streamlit ở bước 3. Nếu cổng 8501 đang được dùng, đổi `--server.port 8501` thành `--server.port 8502` và mở địa chỉ tương ứng.

## 4. Chạy kiểm thử và benchmark

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_rag.py

$env:RAG_RUN_INTEGRATION = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_rag.py
Remove-Item Env:RAG_RUN_INTEGRATION

.\.venv\Scripts\python.exe -m benchmarks.rag_eval --profile answer --split heldout --limit 5 --revision first-run --output .rag_data/benchmarks/answers-first-run.jsonl
```

Lệnh đầu chạy test nhanh. Lệnh thứ hai chạy thêm test tích hợp với Ollama. Lệnh cuối chạy thử năm câu benchmark và lưu kết quả trong `.rag_data`. Các lệnh benchmark nâng cao nằm trong [README.md](../README.md#run-checks-and-benchmark).
