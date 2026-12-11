# Nguyên nhân gốc của các ca RAG bị lỗi

Đối chứng dùng `llama3.1:latest`, `qwen3:8b` và Ollama local. Ca pháp luật dùng văn bản kiểm thử số 36/2026/QH16 và các giả định trong câu hỏi. Ngày hiệu lực chung được công bố là 01/03/2027. [Công bố của Chính phủ](https://xaydungchinhsach.chinhphu.vn/cong-bo-lenh-cua-chu-tich-nuoc-ve-19-luat-da-duoc-quoc-hoi-thong-qua-119261211154140066.htm)

## 1. Có đủ các khoản nhưng từ chối

Index toàn trang chứa 417 điều và 4.559 đoạn con. Bốn window của điều đích có 18 đoạn con, giữ đủ nội dung khi ghép context. Bản lỗi xếp theo trùng từ khóa thành 1 → 4 → 2 → 3. Generation viết được tiêu đề và câu dẫn danh sách. Hai nhận định qua kiểm tra trích dẫn, nhưng verifier sinh trường `covered` tới ID 59 dù có hai yêu cầu. Phản hồi dừng tại 192 token và JSON không đóng. Cả hai nhận định mất verdict hợp lệ.

Giới hạn ID và số phần tử trong schema review. Với yêu cầu đọc đầy đủ phạm vi đã định danh, sử dụng toàn văn các window đã đối chiếu và giữ thứ tự nguồn. Khi cửa sổ nguồn bị bỏ hoặc chỉ có child, kết quả trích dẫn ghi thiếu phạm vi. Tỷ lệ sử dụng đường này được đo riêng. Trace trước và sau (`.rag_data/article_regression_audit.json`, cục bộ)

## 2. Khung chứa 800 triệu đồng bị trả thiếu

Llama tìm được đúng khoản 1. Bản nháp có ba lựa chọn và cùng trích đúng đoạn. Kiểm tra xác định chấp nhận cả ba. Review đánh dấu loại riêng nhận định về phạt tiền rồi đánh dấu đã trả lời đủ. Câu cuối còn hai lựa chọn. Qwen giữ phần phạt tiền và tù, nhưng bản nháp trả thiếu cải tạo không giam giữ và đề cập hình phạt bổ sung.

Bộ luật thử nghiệm ghi rõ ngưỡng và khung tại cùng phạm vi. Bộ tính đọc ngưỡng từ đoạn trích, chuẩn hóa đơn vị tiền bằng Decimal và ghi kết quả dưới giả định người hỏi đưa ra. Nội dung khung được trích từ đoạn đã chọn. Việc so ngưỡng xác định được nhánh định lượng. Việc đánh giá điều kiện khác còn phụ thuộc nguồn và giả định của câu hỏi. Trace baseline của hai model (`.rag_data/comprehensive_root_before.json`, cục bộ)

## 3. Nhầm tài sản mã hóa với chứng khoán và sai cận

Bản nháp đầu của Llama đã chọn đúng thực thể nhưng gán cả hai khoản tiền vào cùng một khung. Kiểm tra xác định coi số 1.999.999.999 là số lạ do bản nháp gắn nó là dữ kiện tài liệu. Ở lượt thử lại, các truy vấn con vẫn cùng hỏi về tài sản mã hóa. Logic cũ vô hiệu hóa lọc chủ đề khi có truy vấn con, nên hai window về chứng khoán lọt vào context. Bản nháp thêm tiêu đề về chứng khoán. Verifier giữ tiêu đề sai phạm vi. Qwen cũng bỏ phần so sánh thứ hai sau khi nhận định về cận bị kiểm tra xác định loại.

Lọc chủ đề tiếp tục áp dụng khi các truy vấn con đều chứa chủ đề đã đối chiếu với nguồn. Truy vấn mở rộng được kiểm tra theo thực thể, điều kiện và số từ câu hỏi. Nhánh tính định lượng chỉ dùng một phạm vi ưu thế, nhận diện đại lượng đo chung và từ chối chọn nếu ngưỡng chồng lấn hoặc có nhiều phạm vi ngang nhau. Cận “đến dưới” loại đúng giá trị tại biên, còn “trở lên” bao gồm giá trị đó. Trace baseline (`.rag_data/comprehensive_root_before.json`, cục bộ)

## 4. Mất mốc 11:30

Lượt tái hiện đầu tiên dùng câu hỏi nguyên văn và tài liệu Nexora dựng từ bản tóm tắt. CLI và API trực tiếp trả đủ ba mốc. Khi thêm system prompt cũ, Qwen vẫn tính được 11:30 trong reasoning nhưng trả danh sách nhận định rỗng vì thiếu dòng tài liệu. Khi chạy RAG, raw generation ghi sai mốc khôi phục thành 11:00 trước khi kiểm chứng. Bật thinking trên ngân sách cũ còn làm câu trả lời bị cắt. Lượt RAG không có raw context của phiên người dùng ban đầu để so từng byte.

Với phép tính có đủ dữ kiện trong câu hỏi, calculator trả kết quả kèm biểu thức xác định. Khi phép tính cần tài liệu, app kiểm tra toán hạng, đơn vị và nguồn trước review ngữ nghĩa. So sánh CLI/API, template, stop, context và ngân sách chi tiết nằm trong audit. Trace điều tra ban đầu (`.rag_data/generation_ablation_before.json`, cục bộ)

## Giới hạn đã tái hiện ở verifier tổng quát

Một schema đối chứng với verdict riêng theo từng claim giữ được nhận định đúng bị review cũ loại ở ca 800 triệu. Khi thử claim âm, cùng schema lại đánh dấu mã OR-Z là được hỗ trợ dù đoạn trích ghi OR-N. Vì vậy schema thử nghiệm chưa được đưa vào pipeline chính. Tỷ lệ từ chối trên tập giữ riêng được đo riêng với độ phủ retrieval, để tránh dùng Recall@10 thay cho chất lượng trả lời. Đối chứng verdict theo từng claim (`.rag_data/full_review_shape_control.json`, cục bộ) · Đối chứng âm (`.rag_data/full_review_negative_control.json`, cục bộ)

## Tái chạy

Chạy từ gốc repo. A–G cần bản HTML gốc lưu tại `.rag_data/article-regression-source.html` hoặc một đường dẫn chỉ định bằng `--legal-html`. [Trang nguồn](https://luatvietnam.vn/hinh-su/bo-luat-hinh-su-2026-so-36-2026-qh16-459101-d1.html)

```powershell
python -m benchmarks.rag_ablation --legal-html .rag_data/article-regression-source.html --output .rag_data/benchmarks/ablation.json
python -m benchmarks.rag_eval --profile retrieval --embedding embeddinggemma:latest --revision local --output .rag_data/benchmarks/retrieval.jsonl
python -m benchmarks.rag_eval --profile answer --revision local --output .rag_data/benchmarks/answers.jsonl
```

`benchmarks/rag_ablation.py` nhận bản HTML kiểm thử qua `--legal-html`. `benchmarks/rag_eval.py` nhận bản nguồn đối chứng qua `--pipeline-dir`. Nhật ký phát sinh lưu cục bộ trong `.rag_data`. A–G (`.rag_data/full_ablation_v2.jsonl`, cục bộ) · [Phương pháp benchmark](BENCHMARK_REPORT.md)

## Yêu cầu giải thích và dẫn chiếu làm mất câu trả lời

Với câu hỏi 800 triệu có phần “Giải thích lý do và dẫn chiếu điều, khoản, điểm”, baseline Llama tách thành hai yêu cầu. Điều kiện `len(requirements) == 1` trong `answer_question()` khiến nhánh đối chiếu ngưỡng bị bỏ qua. Hai lượt sinh đều kết thúc `stop`, giữ đúng ba lựa chọn hình phạt trong JSON. Cả ba qua kiểm tra xác định. `Review` trả `reject=[1,2,3]`, `complete=true` và `covered=[1,2]` trong mỗi lượt. Sau kết quả mâu thuẫn này, `answer_question()` không còn claim để hiển thị. `render_answer()` trả hằng `INSUFFICIENT`. Chuỗi từ chối do backend tạo ra.

Request Llama dùng `num_ctx=8192`, `num_predict=448`, temperature 0 và top-p 0,9. Review dùng 192 token và yêu cầu tắt thinking. Context chứa đoạn về ngưỡng, hình phạt và điểm mô tả hành vi. Các lượt điều kiện trước sửa có `done_reason=stop`, parser nhận JSON, và log không có đoạn bị cắt. Với câu hỏi trình bày cả điều, một lượt sinh riêng có `done_reason=length`. Lỗi ở đó là ngân sách của bản tóm tắt, kết hợp nhánh luôn thay kết quả bằng đoạn trích khi exact lookup gặp yêu cầu đọc đủ.

Nhánh xác định cho phép yêu cầu bổ sung về giải thích và dẫn chiếu. Nó kiểm tra cận, khung, và dòng hành vi khớp trong cùng khoản. Khi câu hỏi đòi điểm cụ thể, điểm được gắn từ dấu hiệu đã đọc trong dòng dẫn. Thiếu bằng chứng về điểm thì giữ phần khung đã xác minh và báo phần căn cứ còn thiếu. Nguồn pháp luật ở đây là fixture để kiểm thử cách suy luận theo giả định, không phải xác định quy định áp dụng cho một vụ việc thực tế. [Đoạn nguồn kiểm thử](https://luatvietnam.vn/hinh-su/bo-luat-hinh-su-2026-so-36-2026-qh16-459101-d1.html#demuc5212907)

Review mới trả verdict riêng cho từng claim và cờ riêng cho từng yêu cầu. Kiểm tra xác định tiếp tục đối chiếu nguồn, toán hạng, số và mã định danh. Đối chứng âm với Llama loại ba nhận định sai hoặc thiếu căn cứ, đồng thời giữ hai nhận định đúng trong hai yêu cầu thử nghiệm. Kết quả này kiểm tra được các ví dụ cụ thể, chưa đo đủ độ tin cậy của verifier trên toàn bộ các dạng suy luận. Khi review hoặc parse thất bại, pipeline thử lại tối đa một lượt và lưu lý do cùng những nhận định đã xác minh.

Trích nguyên văn là một lựa chọn theo ý định người dùng. Khi người dùng yêu cầu giải thích hoặc trình bày, pipeline trả bản diễn giải được kiểm tra, giữ phần đạt và tách phạm vi còn thiếu. Với yêu cầu trình bày toàn bộ, lượt sửa giới hạn dữ liệu sinh vào các phần bị bỏ qua rồi kiểm tra lại với các claim đã giữ. Nhánh tìm vị trí theo cụm nguồn vẫn dùng cho câu hỏi hỏi vị trí. Raw trước sửa (`.rag_data/reasoning_controls_before.jsonl`, cục bộ) · Raw sau sửa (`.rag_data/reasoning_controls_after.jsonl`, cục bộ) · Đối chứng âm (`.rag_data/reasoning_negative_control.json`, cục bộ)

Hai dạng lỗi còn xuất hiện sau thay đổi. Llama đôi khi sinh tiêu đề mở danh sách và đính các ID điểm vào tiêu đề, nên parser đọc được JSON nhưng bản trả lời chưa có nội dung của những điểm đó. Qwen từng gộp ID thành chuỗi không hợp lệ. Schema cho bản tổng hợp giới hạn ID theo các dòng thật và độ phủ được đối chiếu theo dòng mở đầu và từng điểm. Bản diễn giải Điều 190 vẫn thiếu một số phần ở các lượt live. Với tài liệu Aurora, verifier vẫn loại câu diễn giải có trích dẫn đúng. Hai hạn chế này được ghi riêng với ca áp dụng ngưỡng đã đạt. Trace trình bày (`.rag_data/reasoning_scope_after.jsonl`, cục bộ) · Trace tài liệu mới (`.rag_data/reasoning_unseen.json`, cục bộ)

38 kiểm thử qua trong lượt cuối với `RAG_RUN_INTEGRATION=1`, gồm hai bài tích hợp Streamlit và Ollama. Các bài hồi quy kiểm tra ngưỡng, dẫn chiếu, phép tính số học và thời gian, nhiều nguồn, phạm vi từng mục và từ chối khi thiếu bằng chứng. Kiểm tra hash sáu module retrieval, query, reranking, tài liệu, HTML và phân cấp cho kết quả trùng snapshot trước đợt sửa này. [Benchmark và ma trận đối chứng](BENCHMARK_REPORT.md)
