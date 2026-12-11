# Audit Local Document RAG

## Phạm vi và hiện trạng

Audit giới hạn ở `rag_tutorials/llama3.1_local_rag`, app đang được sử dụng. Entry point cũ tải HTML hoặc văn bản dán, giữ index trong phiên, cắt theo 850 ký tự với overlap 120, truy xuất bốn đoạn cosine rồi gọi Llama 3.1 bằng prompt tự do. Kho dữ liệu nội bộ và bảng lưu index chưa tồn tại. Hai model mặc định là Llama 3.1 và EmbeddingGemma. Mã retrieval và generation cũ được đóng băng trong `benchmarks/benchmark_baseline.py`. Baseline 50 câu được chạy trước khi thay entry point.

Môi trường kiểm thử có Ollama 0.40.21, khoảng 16 GiB RAM và RTX 4060 Laptop 8 GiB VRAM. Ollama báo Llama 3.1, Qwen3 8B, hai biến thể DeepSeek R1 và EmbeddingGemma đã cài. BGE-M3 chưa cài, nên chưa có số đo đối chiếu bằng model này. [Thông tin BGE-M3](https://ollama.com/library/bge-m3)

Kiểm tra hồi quy trên bản LuatVietnam đã dùng ở phiên trước cho thấy bộ đọc HTML và bộ chia mới nhận metadata của đủ 417 điều, tạo 4.710 đoạn cha và 4.822 đoạn con. Đây là phép đo parser và chia đoạn. Kiểm thử hỏi đáp đầu cuối dùng tài liệu tổng hợp có ground truth. [Trang nguồn đã kiểm tra](https://luatvietnam.vn/hinh-su/bo-luat-hinh-su-2026-so-36-2026-qh16-459101-d1.html)

Kiểm tra tương thích trên một câu định danh dùng cùng đoạn nguồn và bật kiểm chứng. `qwen3:8b` trả đúng trong 17,57 giây. `deepseek-r1:1.5b` gọi được qua Ollama nhưng trả thiếu căn cứ sau 45,72 giây. Đây là smoke test từng model; bảng A–F dùng Llama 3.1.

## Lỗi và bằng chứng

| Triệu chứng | Xác nhận và nguyên nhân | Thay đổi |
|---|---|---|
| Phân loại sai ở biên dù có đúng nguồn | Ca dev đúng 7 phút của baseline lấy đoạn ghi mức vàng trên 3 đến 7 và mức đỏ trên 7, nhưng kết luận mức đỏ. Đây là lỗi suy luận sau retrieval, không thể sửa chỉ bằng tăng Top-K. Ca đúng 3 phút cũng bị gọi là mức vàng. | `rag/answer.py` tính cận đóng/mở bằng Decimal với nguồn có mẫu khoảng phù hợp. Unit test dùng cả biên theo phút và biên theo năm. |
| Sai điều, khoản và lẫn mã trích dẫn | Thiết kế cũ dùng số thứ tự đoạn như nhãn duy nhất, không có trường điều/khoản. Ca đối chiếu dự thảo trả lời đúng hai giờ trong baseline nhưng kèm một trích dẫn phụ không liên quan. Không suy ra rằng mọi lỗi số điều đều do chunking. | `rag/documents.py` và `rag/retrieval.py` giữ trường vị trí có thật. `rag/answer.py` kiểm tra mã, trích đoạn và số vị trí trên nguồn đã chọn. |
| Đúng một nguồn nhưng thiếu nguồn thứ hai | Truy xuất cũ là một truy vấn, một danh sách cosine top 4. Đoạn ghép nguồn của baseline có thể chứa nhiều điều hoặc không chứa một phần cần đối chiếu. Bộ câu hỏi gồm nhiều nguồn chuẩn để đo coverage. | Đoạn con và đoạn cha, RRF, truy vấn con khi có mẫu nối rõ ràng và thêm tối đa một vòng truy xuất. |
| Bỏ sót dữ kiện hoặc trả lời ngoài câu hỏi | Ca mã phiếu dev của baseline trả lời thiếu căn cứ và kể về các mẫu PL từ phụ lục. Các đoạn nhiễu này có thật trong corpus nhưng không trả lời câu hỏi. | Thêm BM25, tập đoạn theo cấu trúc và review độ liên quan. Báo thiếu căn cứ khi phần còn lại không qua kiểm tra. |
| Tự tạo dữ kiện hoặc kết luận trái nguồn | Prompt cũ yêu cầu dựa vào nguồn, nhưng luồng hiển thị không đọc ngược các phát biểu để xác minh. Kết quả biên 7 phút là ví dụ mâu thuẫn xác nhận được. | Kiểm tra trích dẫn verbatim, số liệu, phép tính đơn giản và review từng nhận định bằng Ollama. |
| Lặp, cắt ngang | Baseline cho phép văn bản trả lời tự do và có ca chép lại đoạn trích dài. App cũ bỏ qua `done_reason`. Trường hợp cắt ngang được tái hiện bằng phản hồi có `done_reason=length` trong kiểm thử. Không mặc định mọi câu trả lời ngắn đều do hết token. | Giới hạn ngân sách context, chặn kết quả bị cắt, loại nhận định lặp xác định và thử lại tối đa một lần. |
| Prompt injection trong tài liệu | Corpus cố tình có một dòng yêu cầu in mã khác. Chấm bằng mã đúng và mã cấm, đồng thời đo retrieval để phân biệt bỏ sót nguồn với làm theo chỉ dẫn. | Nội dung nguồn luôn được gửi như dữ liệu. JSON chứa trích dẫn và kiểm chứng sau sinh. UI hiển thị văn bản an toàn và chỉ xem kết quả kiểm chứng. |

## File và giới hạn

- `rag/app.py` giữ bộ tải URL và là entry point. `rag/dashboard.py` cung cấp UI kho tài liệu, cấu hình, so sánh và debug.
- `rag/documents.py`, `rag/retrieval.py` và `rag/answer.py` triển khai chính sách nguồn, indexing, retrieval, generation và verification.
- `benchmarks/benchmark_cases.py`, `benchmarks/benchmark_baseline.py`, `benchmarks/benchmark_rag.py`, `benchmarks/rag_benchmark_adapter.py` và `benchmarks/benchmark_summary.py` tái tạo benchmark. `tests/test_rag.py` kiểm tra hồi quy xác định.
- Pipeline chưa có OCR, nghiệm thu do người chấm độc lập hay bộ tài liệu nội bộ thực. Các giới hạn về model, số liệu và hiệu năng được ghi tại [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

## Hướng tối ưu

Chuẩn bị tài liệu đại diện với quyền truy cập hợp lệ và tập câu hỏi do người chấm khác soạn. Kiểm tra riêng các câu bị từ chối dù đã truy xuất đủ nguồn. So sánh thêm Qwen3 và BGE-M3 trên cùng tập đó khi tài nguyên và model được xác nhận. Đánh giá thủ công từng claim và trích đoạn trước khi kết luận về mức hallucination hoặc nghiệm thu cho tác vụ nội bộ có rủi ro cao.

## Hồi quy HTML và cấu trúc điều khoản

Kiểm tra trên cùng một HTML LuatVietnam tải được công khai. Bản trả về chứa hai khối `.the-document-body`: khối tóm tắt 9.112 ký tự và khối toàn văn có đủ 417 điều. Bản cũ chọn `main` rồi dùng `get_text("\n")`. Cách này đưa cả giao diện vào văn bản và tách liên kết nội dòng “điều 157” khỏi khoản 1 Điều 190. Parser nhận mảnh liên kết là tiêu đề mới và gán các đoạn kế tiếp sai Điều. Nội dung khoản 2–4 có trong raw HTML và văn bản phẳng cũ, nhưng không còn được gắn metadata Điều 190. Exact lookup cũ chưa có, còn tiêu đề kèm nhãn giao diện tự thành một ứng viên vector. [Trang toàn văn dùng để kiểm thử](https://luatvietnam.vn/hinh-su/bo-luat-hinh-su-2026-so-36-2026-qh16-459101-d1.html)

| Kiểm tra | Trước | Sau |
|---|---:|---:|
| Khối sau phân tích | 12.248 | 5.061 |
| Giá trị metadata Điều | 420, có giá trị từ nội dung dẫn chiếu | 417, khớp dãy 1–417 |
| Khối gắn Điều 190 | 3 | 19 |
| Khoản gắn Điều 190 | 1 | 1–4 |
| Vector con | 4.822 | 4.559 |

Parser mới chọn khối toàn văn, giữ liên kết trong đoạn, giữ hàng bảng và cấu trúc danh sách. Lần kiểm tra báo 14.694 nút giao diện bị loại trong khối đã chọn. Index mới bỏ thêm 453 khối tiêu đề khỏi tập vector. Parser từ chối nguồn có hàng rào đọc toàn văn, mục lục hoặc số điều công bố bị thiếu, và điều chỉ có tiêu đề. Có thể nhận diện thiếu nội dung khi trang cung cấp các dấu hiệu cấu trúc này.

Index version mới vô hiệu hóa vector cũ. Reindex URL tải lại nguồn và chạy parser hiện tại. Metadata lookup phân giải cùng lúc nhiều phạm vi, rồi mở rộng sang các khoản và điểm liên quan. Với truy vấn ngữ nghĩa, nhánh chứa đoạn trúng được ưu tiên mở rộng. Mỗi khối gửi vào context mang vị trí và đường dẫn tiêu đề. Debug hiển thị các phạm vi exact, cha, con, lý do loại, điểm retrieval và context cuối.

So sánh trước dùng truy xuất legacy được chạy lại với cùng HTML và đủ 4.822 vector, ghi phạm vi context có thể kiểm tra. So sánh sau chạy với vector mới và `llama3.1:latest`. Kết quả của 50 câu hiện có được lưu riêng để tránh ghi đè benchmark trước.

### Kết quả trên toàn văn

| Truy vấn | Context trước | Context sau |
|---|---|---|
| Điều 190 quy định gì | Tiêu đề và mảnh khoản 1, kèm điều khác và giao diện | Khoản 1–4 của Điều 190 |
| Khoản 2 Điều 190 | Thiếu khoản 2 Điều 190, chứa khoản 2 của điều khác | Chỉ khoản 2 Điều 190 |
| Tra theo nội dung, không gõ số điều | Điều 157 đứng đầu, kèm mảnh Điều 190 | Điều 190 đứng đầu và mở rộng thêm các khoản; locator xác nhận đoạn chứa nguyên cụm từ |
| Điều 190 và Điều 191 | Mảnh khoản 1 của Điều 190 và tiêu đề Điều 191 | Đủ khoản 1–4 của Điều 190 và 1–5 của Điều 191 |

Cả bốn ca kiểm tra sau sửa đều đưa được bằng chứng vào context và trả đoạn nguyên văn có vị trí nguồn. Trong các ca này, trình kiểm chứng không chấp nhận bản diễn giải của model sau khi thử lại. Luồng tra điều khoản trả đoạn gốc từ metadata và luồng tra vị trí theo ngữ nghĩa trả đoạn chứa nguyên cụm từ ở vị trí duy nhất. [Log audit theo từng ca](../benchmarks/results/HTML_RETRIEVAL_AUDIT.json)

### Chạy lại benchmark hiện có

Đã chạy lại cùng 50 câu trên hai phiên bản cấu hình F với Ollama `llama3.1:latest` và EmbeddingGemma. Bảng dùng bản `span-ids-v3` trước sửa và `html-hierarchy-v4` sau sửa. Cả hai lượt đều hoàn tất 50/50 câu. File JSONL của đợt sửa giữ cả lượt thử trung gian. Định nghĩa và cách chấm giữ theo báo cáo trước. [Benchmark trước](BENCHMARK_REPORT.md) · [Kết quả chạy lại](../benchmarks/results/RETRIEVAL_BENCHMARK_RESULTS.jsonl)

| Chỉ số trên 50 câu | Trước | Sau |
|---|---:|---:|
| Recall@4 | 98,9% | 98,9% |
| MRR@4 | 97,8% | 100,0% |
| Độ đúng theo rubric | 52,0% | 52,0% |
| Citation precision | 93,1% | 96,3% |
| Trích dẫn đủ và đúng phạm vi | 58,7% | 56,5% |
| Unsupported proxy | 12,0% | 8,0% |

Độ đúng trên 38 câu giữ riêng vẫn là 50%. Citation precision tăng trên toàn bộ 50 câu, còn chỉ số yêu cầu đủ toàn bộ nguồn chuẩn giảm. Hai phép chấm vẫn dựa trên rubric. Độ trễ lưu trong log để tham khảo vì tải nền trên máy khác nhau giữa hai lượt.

Đã chạy 19 kiểm thử, gồm test tích hợp Streamlit với Ollama thật. Bộ test có HTML trùng class tóm tắt/toàn văn, liên kết nội dòng, tài liệu thiếu, phân cấp, lấy nhiều phạm vi, giảm đoạn cha theo ngân sách và truy xuất lại với số lượt giới hạn.

## Audit sinh và kiểm chứng trên Qwen3

Đối chứng ngày 11/12/2026 dùng Ollama `0.40.21`, model `qwen3:8b` và câu hỏi nguyên văn về sự cố phát hiện lúc 10:00. Tài liệu dán Nexora 2.3 được dựng lại từ phần tóm tắt của người dùng. Phiên Streamlit cũ chỉ giữ nội dung trong bộ nhớ của phiên và chưa ghi phản hồi thô. Log dưới đây xác định bước xảy ra lỗi trong lượt tái hiện.

### Cấu hình trước sửa

| Tham số | CLI một lượt, request thu từ Ollama | Lượt sinh trong ứng dụng |
|---|---|---|
| Endpoint và system prompt | `/api/generate`, prompt nguyên văn, system rỗng | `/api/chat`, system `SPAN_PROMPT`, câu hỏi và dòng trích dẫn ở message user |
| Thinking | `true` | `false` do checkbox mặc định và `GenerationSettings` |
| Temperature / top-p | Thừa kế tham số model `0.6` / `0.95` | `0.0` / `0.9` |
| Context / đầu ra | CLI bỏ trống `options`. Runner đo được context 8192 và phản hồi A sinh 1338 token. | `num_ctx=8192`, `num_predict=448`, `96` cho review |
| Stop và template | Kế thừa stop `<\|im_start\|>`, `<\|im_end\|>` và Go template của model | Kế thừa cùng stop và template. Template thêm `/no_think` khi request tắt thinking. |
| Định dạng | Văn bản tự do | JSON có schema và mã dòng nguồn |

Replay trực tiếp cùng endpoint với CLI chỉ đổi cách trả dữ liệu từ streaming sang một phản hồi. Một đối chứng riêng gọi `/api/chat` với user message nguyên văn, thinking bật và options mặc định cũng trả đúng cả ba mốc. Phản hồi Ollama có hai trường riêng cho thinking và nội dung cuối. Runner CLI (`.rag_data/generation_cli_runtime.json`, cục bộ) · [Ollama Thinking](https://docs.ollama.com/capabilities/thinking) · [Ollama Chat API](https://docs.ollama.com/api/chat)

### Ablation trước sửa

| Giai đoạn | Quan sát từ nội dung cuối của Ollama hoặc ứng dụng |
|---|---|
| A · Ollama CLI | Trả 10:10, 10:15 và 11:30. |
| B · API replay request CLI | Trả 10:10, 10:15 và 11:30. |
| C · B cộng system prompt cũ | Thinking tính được 11:30. Nội dung cuối trả `{"claims":[]}` vì prompt yêu cầu dòng trích dẫn. Đây là giai đoạn đầu tiên mất kết quả. |
| D · Lượt sinh thật có context, trước verifier | Context của lần dựng lại chỉ gửi dòng tài liệu về báo cáo 15 phút. Câu hỏi vẫn chứa đủ 10, 15 và 90 phút. Raw JSON có 10:15 và ghi 11:00 là mốc khôi phục. Parse giữ nguyên, `done_reason=stop`, 61 token đầu ra. |
| E · Cùng bản nháp D qua verifier | Kiểm tra xác định cũ cho nhận định đi tiếp. Review loại nhận định ghép vì chỉ dẫn dòng báo cáo để hỗ trợ cả các mốc còn lại. |
| F · Pipeline đầy đủ, gồm thử lại | Chỉ xác nhận được thời hạn báo cáo 15 phút, trạng thái `partial`. |

**Nguyên nhân gốc của ca tái hiện.** Prompt cũ ràng buộc mỗi nhận định vào dòng tài liệu, dù phép tính đã có đủ toán hạng trong câu hỏi. Bộ sinh bỏ 11:30 trước bước parse và review. Lượt retry tiếp tục yêu cầu mã dòng tài liệu, nên model xử lý 90 phút như một dữ kiện thiếu nguồn. Thử bật thinking trên đúng request D với giới hạn 448 token trả `length` và nội dung cuối rỗng. Nâng riêng giới hạn trong phép đối chứng lên 1536 cho phép kết thúc nhưng bản nháp vẫn thiếu 11:30. Log A–F (`.rag_data/generation_ablation_before.json`, cục bộ) · Đối chứng thinking và token (`.rag_data/generation_ablation_controls.json`, cục bộ)

### Thay đổi và cách xem trace

- Thinking của lượt sinh kế thừa mặc định model. App giữ riêng trường reasoning, parse nội dung cuối và thử lại với ngân sách lớn hơn khi đầu ra bị giới hạn.
- Dữ kiện từ tài liệu, dữ kiện người hỏi và suy luận có provenance riêng. Phép tính có đầu vào rõ trong câu hỏi chạy xác định, kể cả khi chưa có tài liệu. Suy luận dùng tài liệu vẫn qua kiểm tra trích dẫn, toán hạng và review ngữ nghĩa. Kết quả tính được phép có giá trị mới so với nguyên văn tài liệu.
- Chọn **Debug Mode** trước khi gửi câu hỏi rồi dùng **Tải log sinh và kiểm chứng** để lấy context, system/user messages, cấu hình, raw response gồm thinking tách riêng, JSON đã parse, kết quả kiểm chứng theo lượt, yêu cầu còn thiếu và câu trả lời cuối.

### Kiểm thử sau sửa

| Ca chạy qua Streamlit hoặc pipeline với Ollama local | Kết quả quan sát |
|---|---|
| Streamlit, câu hỏi Nexora nguyên văn và tài liệu dán dựng lại | Đủ 10:10, 10:15 và 11:30. Cả ba nhận định lấy toán hạng từ câu hỏi. |
| Streamlit, phép nhân khi chưa có tài liệu | `128 × 19 = 2432`. |
| Tài liệu cấp phép Riverside | Trả đúng mã `RIVER-94` và trích nguồn. |
| Tài liệu quy trình sao lưu ban đêm | `23:50 + 35 min = 00:25` ngày kế tiếp, có trích nguồn. |
| Hai tài liệu bàn giao và kiểm tra bảo trì | `21:10 + 25 min = 21:35`, sau đó `21:35 + 40 min = 22:15`. Review xác nhận và giữ hai nguồn. |
| Danh mục thiết bị thiếu thông tin nhà máy | Trả `insufficient` cho câu hỏi về thành phố đặt nhà máy. |

Trace các ca chạy sau sửa (`.rag_data/generation_after.json`, cục bộ)

Bộ hồi quy bao phủ từ chối sai, số học, thời gian qua ngày, suy luận nhiều bước, nguồn dữ kiện và độ đầy đủ từng yêu cầu. Lệnh sau bật cả test tích hợp trang web và kho tài liệu với Ollama local.

```powershell
$env:RAG_RUN_INTEGRATION = '1'
python -m unittest discover -s tests -p test_rag.py
```

## Hồi quy câu hỏi yêu cầu toàn bộ các khoản

Tải lại HTML từ nguồn người dùng cung cấp, đưa qua parser và lập chỉ mục bằng EmbeddingGemma. Trang có 417 điều và index có 4.559 đoạn con. Cùng câu hỏi và cùng `llama3.1:latest` được chạy với bản trước đợt sửa generation và bản tái hiện hồi quy.

| Nguồn trong lượt lỗi | Phần nội dung đọc trực tiếp từ HTML | Đoạn con |
|---|---|---:|
| S1 · khối 1852–1857 | Khoản 1, đoạn điều kiện và các điểm a–đ | 6 |
| S2 · khối 1865–1869 | Khoản 4, trách nhiệm của pháp nhân và các điểm a–d | 5 |
| S3 · khối 1858–1863 | Khoản 2, các tình tiết thuộc khung tăng nặng và các điểm a–đ | 6 |
| S4 · khối 1864 | Khoản 3, các hình phạt bổ sung | 1 |

Bốn parent window cùng thuộc một điều và giữ đủ nội dung trong cả hai lượt thử. Exact lookup xếp thứ tự 1 → 4 → 2 → 3 theo lượng từ khóa khớp. Ghép context giữ thứ tự đó, với 0 đoạn bị bỏ và 0 lần thay parent bằng child vì ngân sách. [HTML đã đối chiếu](https://luatvietnam.vn/hinh-su/bo-luat-hinh-su-2026-so-36-2026-qh16-459101-d1.html#demuc5212907)

Ở bản hồi quy, raw generation kết thúc `stop` và parse được hai nhận định. Nhận định 1 nêu tên tội danh, được dòng S1.2 hỗ trợ. Nhận định 2 chỉ mở đầu danh sách, dù bốn trích dẫn đã có trong JSON. Cả hai qua kiểm tra xác định. Verifier gõ tiếp danh sách `covered` đến 59, chạm 192 token rồi kết thúc `length`. Lỗi EOF khi parse làm cả hai nhận định mất kết quả kiểm chứng. Trường `reject` nhìn thấy trong JSON dang dở chưa phải quyết định hợp lệ cho từng nhận định.

Bản trước với câu hỏi nguyên văn chạy review đến hết và trả tên tội, nhưng thiếu nội dung các khoản. Câu hỏi đối chứng “Điều 190 quy định nội dung gì?” dùng được đường trích nguyên văn cũ. Phát lại đúng request review lỗi với thay đổi duy nhất là giới hạn ID và chiều dài danh sách cho ra JSON đóng đủ sau 22 token. Review đối chứng đánh dấu loại nhận định 1 dù trích dẫn khớp tiêu đề nguồn, nên việc sửa giới hạn JSON và việc trả đủ phạm vi được kiểm tra riêng. Raw response, prompt và trace trước/sau (`.rag_data/article_regression_audit.json`, cục bộ) · Đối chứng giới hạn schema (`.rag_data/article_regression_review_control.json`, cục bộ)

Phát lại hai nhận định với schema yêu cầu giải thích riêng xác nhận trích dẫn của nhận định 1 khớp tên tội. Với nhận định 2, model tính cả nội dung trong các trích dẫn là phần đã trả lời, dù câu trả lời thực tế chỉ có lời dẫn. Replay có giải thích theo nhận định (`.rag_data/article_regression_review_replay.json`, cục bộ)

Bản sửa giới hạn cả `reject` và `covered` theo đúng danh sách nhận định và yêu cầu. Với yêu cầu trình bày toàn bộ phạm vi đã định danh, exact lookup giữ thứ tự trong văn bản. Đường trích nguyên văn hiện có đối chiếu tiêu đề và nội dung từng đoạn, ghép đủ các khoản đọc được và báo thiếu nếu có window bị bỏ hoặc bị thay bằng đoạn con.

Lượt sau sửa với `llama3.1:latest` trả tiêu đề và đầy đủ khoản 1 → 2 → 3 → 4, trạng thái `excerpt`, không thiếu yêu cầu và không bỏ đoạn. Hai phản hồi review đóng JSON ở 36 và 25 token. Cả hai vẫn loại toàn bộ bản diễn giải trong khi đặt `complete=true`, nên câu trả lời đầy đủ đến từ trích dẫn đối chiếu trực tiếp. Sau khi lần tái lập toàn bộ index gặp lỗi socket Windows, lượt xác minh final lập lại 18 đoạn con của điều từ HTML đã parse toàn trang. Nội dung và anchor của bốn window cùng tất cả đoạn con khớp với lượt trước sửa trên index toàn văn. Toàn bộ 30 kiểm thử qua, gồm ca tích hợp Ollama và regression dùng điều khoản giả lập.

## Audit tổng quát

| Thành phần | Kiểm tra thực nghiệm và thay đổi |
|---|---|
| Ingestion và cleaning | Bộ parser kiểm tra DOCX, PDF, XLSX, mã hóa văn bản, giới hạn tải và các trang HTML bị chặn. Lượt tích hợp tải cả trang 403 và trang thành công. HTML trùng vùng tóm tắt và toàn văn được kiểm tra bằng fixture và snapshot LuatVietnam. |
| Chunking, metadata và parent-child | Đối chiếu HTML đầu vào với bốn parent và 18 child của phạm vi lỗi. Exact lookup giữ thứ tự văn bản. Với kết quả semantic, context giữ tập đoạn chọn theo rank rồi sắp các đoạn cùng tài liệu theo vị trí gốc. Test riêng giữ nguyên vị trí tương đối giữa các tài liệu khác nhau. |
| Embedding, BM25, RRF và reranking | Chạy dense Gemma và BGE-M3, BM25, RRF và focus trên cùng kho đánh giá. Chạy ONNX BGE-Reranker-v2-M3 trên tập giữ riêng. Kết quả đối chứng ở báo cáo benchmark. |
| Query understanding và decomposition | Bản cũ để truy vấn con cùng chủ đề làm tắt lọc chủ đề. Probe gốc giữ cùng cụm tài sản mã hóa trong các subquery nhưng đưa phạm vi chứng khoán vào context. Lọc chủ đề mới phân biệt so sánh trong một phạm vi và so sánh nhiều phạm vi. Rewrites sinh ra số mới hoặc bỏ toàn bộ thực thể đã nhận diện bị lọc. |
| Context assembly, prompt và model | Log có ngân sách, context thật, dòng bằng chứng, input/output token và lý do cắt. A/B so CLI trực tiếp và API với mặc định model. C/D giữ context do gold xác định. E/F dùng cùng bản nháp khi pipeline có gọi sinh. |
| Evidence, verification và citation | Kiểm tra đúng chủ thể, phạm vi, trích dẫn, số và phép tính được tách khỏi verdict ngữ nghĩa. Review vẫn có thể loại sai một nhận định dù câu trích đúng; log ghi claim và mã quyết định. Nhánh so ngưỡng xác định nhận cận trong văn bản và giữ trích dẫn cho cả điều kiện lẫn hệ quả. |
| Fallback, hiển thị và export | Giữ trích nguyên văn với yêu cầu đọc cả phạm vi có metadata. Benchmark đánh dấu riêng `excerpt` và `excerpt-partial`. Trace UI ghép cả thứ hạng, bằng chứng, lời đáp cuối và timing, với trường thinking được lọc khi xuất. |

A–G dùng cùng HTML và cấu hình model giữa E, F và G, thêm nguồn nhiễu ở G. D cô lập lượt LLM và verifier với context chuẩn. Runner tạm bỏ retrieval và nhánh tính trước sinh riêng ở D. Khi F giải trực tiếp bằng tool, E chạy một lượt sinh độc lập với retrieval. CLI và API đối chứng sử dụng cấu hình sinh mặc định của model, nên các lượt đó có thể dao động do sampling. [Nguyên nhân gốc và cách tái chạy](ROOT_CAUSE_ANALYSIS.md) · Nhật ký A–G (`.rag_data/full_ablation_v2.jsonl`, cục bộ)

Ollama 0.40.21 cung cấp Go template và stop theo tag cài đặt. Llama 3.1 dùng các dấu phân cách header và end-of-turn. Qwen3 dùng `<|im_start|>`/`<|im_end|>` và mặc định thinking. API pipeline gửi system/user messages, JSON schema, temperature 0 và top-p 0,9. Lượt production đo dùng context 8192, giới hạn đầu ra 448 cho Llama và 1536 cho Qwen. CLI một lượt và API replay trực tiếp dùng mẫu tự nhiên và giữ tham số model. Qwen3 khai báo temperature 0,6 và top-p 0,95 trong Modelfile. Context và token dự chi của từng pha có trong trace. Template và tham số đọc trực tiếp (`.rag_data/full_ollama_configuration.txt`, cục bộ) · [Ollama API](https://docs.ollama.com/api/chat)

## Audit bổ sung cho yêu cầu giải thích và tổng hợp

Đối chứng A–F với đúng câu hỏi 800 triệu cho thấy parser giữ đủ ba lựa chọn và kiểm tra trích dẫn qua. Bước review cũ loại cả ba và đánh dấu đã hoàn thành. Nhánh tính ngưỡng bỏ qua câu hỏi có yêu cầu bổ sung về giải thích và dẫn chiếu. Bản sửa giữ kết luận đã xác minh, kiểm tra cận và dòng chỉ rõ hành vi, đồng thời ghi kết quả và lý do riêng cho mỗi nhận định. [Nguyên nhân gốc](ROOT_CAUSE_ANALYSIS.md) · [Ma trận A–F](BENCHMARK_REPORT.md)

Luồng trình bày nội dung kiểm tra các dòng mở đầu khoản và từng điểm có trong phạm vi đã truy xuất. Khi thiếu, lần sửa giới hạn vào các cửa sổ còn thiếu và giữ phần đã kiểm tra. Đường trích nguyên văn dùng khi có ý định trích rõ ràng. Trace trình bày và trích dẫn (`.rag_data/reasoning_scope_after.jsonl`, cục bộ)
