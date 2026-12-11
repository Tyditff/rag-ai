# Kết quả benchmark RAG

Đo bằng Ollama local với generation `llama3.1` và embedding `embeddinggemma`. Bảng dùng 300 lượt đo, trong đó 0 lượt lỗi. Cấu hình F dùng phiên bản `span-ids-v3`.

## Cấu hình

- **A** LLM đọc tài liệu liên quan ở mức tài liệu, được chọn bằng nhãn chuẩn. Context vẫn có giới hạn.
- **B** App cũ, chia đoạn ký tự, cosine top 4 và trả lời tự do.
- **C** Dense với đoạn cha/con và đầu ra có cấu trúc.
- **D** C + BM25, RRF và tách câu hỏi khi cần.
- **E** D + rerank cục bộ bằng cùng model chat.
- **F** E + sinh câu trả lời theo ID dòng bằng chứng, kiểm chứng và sửa có giới hạn.

## Tất cả 50 câu

| Config | N | Correctness | Recall@4 | Precision@4 | MRR@4 | Citation P | Citation R | Citation exact | Faithfulness proxy | Unsupported proxy | Abstention accuracy | p50 / p95 s | Tokens in / out | Lượt bị cắt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 50 | 56.0% | 60.9% | 18.5% | 26.1% | 93.2% | 64.5% | 54.3% | 45.7% | 18.0% | 68.0% | 1.68 / 3.15 | 827 / 59 | 0 |
| B | 50 | 74.0% | 95.7% | 26.1% | 90.9% | 80.8% | 69.6% | 67.4% | 60.9% | 36.0% | 82.0% | 1.54 / 5.09 | 978 / 47 | 1 |
| C | 50 | 38.0% | 100.0% | 29.9% | 100.0% | 82.1% | 44.9% | 30.4% | 23.9% | 20.0% | 50.0% | 0.55 / 3.88 | 496 / 61 | 1 |
| D | 50 | 44.0% | 96.0% | 28.3% | 97.3% | 86.9% | 45.7% | 34.8% | 32.6% | 12.0% | 50.0% | 0.58 / 4.13 | 497 / 63 | 1 |
| E | 50 | 46.0% | 98.9% | 29.9% | 98.9% | 81.5% | 48.6% | 34.8% | 32.6% | 16.0% | 54.0% | 2.61 / 6.06 | 768 / 95 | 1 |
| F | 50 | 52.0% | 98.9% | 30.4% | 97.8% | 93.1% | 58.7% | 58.7% | 50.0% | 12.0% | 62.0% | 3.45 / 5.69 | 1464 / 95 | 0 |

## Tập giữ riêng

| Config | N | Correctness | Recall@4 | Precision@4 | MRR@4 | Citation P | Citation R | Citation exact | Faithfulness proxy | Unsupported proxy | Abstention accuracy | p50 / p95 s | Tokens in / out | Lượt bị cắt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 38 | 57.9% | 60.0% | 18.6% | 25.5% | 93.6% | 67.6% | 57.1% | 48.6% | 18.4% | 71.1% | 1.71 / 3.02 | 848 / 60 | 0 |
| B | 38 | 76.3% | 97.1% | 27.1% | 91.0% | 78.3% | 68.6% | 65.7% | 62.9% | 36.8% | 84.2% | 1.53 / 4.19 | 981 / 48 | 1 |
| C | 38 | 34.2% | 100.0% | 30.7% | 100.0% | 83.9% | 39.0% | 28.6% | 20.0% | 18.4% | 44.7% | 0.55 / 4.10 | 497 / 59 | 1 |
| D | 38 | 39.5% | 94.8% | 28.6% | 96.4% | 89.3% | 40.0% | 31.4% | 28.6% | 10.5% | 44.7% | 0.56 / 3.63 | 498 / 59 | 1 |
| E | 38 | 44.7% | 98.6% | 30.7% | 100.0% | 79.4% | 46.7% | 31.4% | 28.6% | 18.4% | 52.6% | 1.45 / 4.88 | 770 / 85 | 0 |
| F | 38 | 50.0% | 98.6% | 31.4% | 98.6% | 95.2% | 57.1% | 57.1% | 48.6% | 10.5% | 57.9% | 3.66 / 5.59 | 1508 / 99 | 0 |

## Cách chấm

Corpus và rubric nằm trong `benchmarks/benchmark_cases.py`. Có 12 câu dev và 38 câu giữ riêng. Tập giữ riêng do cùng người triển khai soạn và không phải đánh giá mù độc lập. Tài liệu chỉ chứa dữ kiện, không chứa câu hỏi hay rubric. Dữ liệu thô lưu trong `BENCHMARK_RESULTS.jsonl` và giữ cả phép đo của các phiên bản F trước để đối chiếu.

Correctness kiểm tra cụm bắt buộc và cụm loại trừ sau khi chuẩn hóa. Phụ lục trích dẫn mà baseline thường chép ở cuối được loại khỏi phần câu trả lời khi chấm. Recall, Precision và MRR dùng bốn đoạn đầu của context đã đưa vào model, với mẫu số Precision là 4. Các chỉ số retrieval bỏ qua câu không có nguồn chuẩn. Citation P/R so nguồn tham chiếu với nguồn chuẩn. Citation exact yêu cầu đủ nguồn chuẩn và mọi trích dẫn có liên quan theo rubric.

Faithfulness proxy yêu cầu cả correctness và citation exact. Unsupported proxy đánh dấu câu có trả lời nhưng sai rubric, thiếu trích dẫn hoặc có trích dẫn ngoài nguồn chuẩn. Hai proxy không thay thế việc chấm ngữ nghĩa độc lập ở cấp nhận định và không phải tỷ lệ hallucination đã được xác nhận bằng người chấm.

Độ trễ là thời gian đo từng câu, không gồm lập chỉ mục ban đầu. Số token là số trung bình từ Ollama, gồm sinh trả lời và các lượt rerank, review mà adapter nhận về; các cấu hình không chạy lượt bổ sung sẽ không có chi phí đó. Không đo RAM/VRAM đỉnh cho từng lượt. Máy kiểm thử báo khoảng 16 GiB RAM và GPU RTX 4060 Laptop 8 GiB.

## Đối chiếu mục tiêu

- Đúng theo rubric B → F 74.0% → 52.0%.
- Điều kiện biên F 6/6 câu đúng theo rubric.
- Recall@4 F 98.9% so với mục tiêu 95%. Correctness F 52.0% so với mục tiêu 90%. Citation exact F 58.7% so với mục tiêu 95%.
- Unsupported proxy không đủ để nghiệm thu mục tiêu hallucination dưới 5%.
- F từ chối 17 câu có đáp án dù đủ nguồn chuẩn trong bốn đoạn đầu. Mẫu này ưu tiên cải thiện generation và ngưỡng kiểm chứng trước khi tăng Top-K.
- Cấu hình mặc định giao diện dùng Hybrid và kiểm chứng với rerank tắt để tránh một lượt model bổ sung. Cấu hình F trong bảng bật rerank, nên kết quả đo của F không đại diện chính xác cho chế độ mặc định.

BGE-M3 chưa được cài trên máy đo. Phép đo này dùng EmbeddingGemma và không suy ra điểm của BGE-M3.

## Bộ đánh giá tổng quát 110 câu

Đợt mới dùng 49 tài liệu local. 50 câu đã có là tập dev. Tập giữ riêng có 60 câu và 24 nguồn mới về pháp luật giả lập, nội quy, kỹ thuật, tài chính giả lập, phần mềm và nghiên cứu giả lập. Ground truth, cụm đáp án và ID nguồn được chốt trong `benchmarks/rag_eval_cases.py` trước khi sửa các ca định lượng. Tập giữ riêng do cùng nhóm triển khai soạn. Kết quả phản ánh tái lập trên fixture, chưa phải đánh giá mù của người chấm độc lập.

IR dùng thứ hạng tài liệu khác nhau trong top 10, gain nhị phân, mẫu số precision cố định 10 và bỏ câu không có nguồn chuẩn. Full pipeline báo Recall@10 của danh sách ứng viên riêng với Evidence Coverage của context thực tế. Answer Correctness chấm các phần và các cụm sai đã định trước. Answer Completeness là tỷ lệ phần cần có xuất hiện trong nội dung. False Refusal chấm trạng thái từ chối trên câu có đáp án. Correct Abstention chấm trạng thái từ chối trên câu không đủ bằng chứng. Fallback đo riêng các trạng thái `excerpt` và `excerpt-partial`.

Citation Accuracy là proxy dựa trên ID nguồn chuẩn và trích dẫn có mặt trong đoạn được dẫn. Faithfulness và Hallucination là proxy kết hợp nội dung rubric với trích dẫn. Proxy bỏ sót quan hệ ngữ nghĩa sai bên trong một trích dẫn có vẻ đúng, nên không dùng để chứng nhận mục tiêu hallucination. Latency đo theo từng câu. Tokens là số Ollama trả về cho các bước model được tính trong pipeline. RAM là RSS tiến trình Python và bộ nhớ đã dùng toàn máy, còn VRAM là số dùng trên GPU từ `nvidia-smi`. Mức đỉnh được lấy mẫu mỗi 2 giây và có thể gồm tiến trình đang chạy khác.

### Truy xuất trên tập giữ riêng

IR dùng 54 câu có nguồn, trong tổng số 60 câu giữ riêng. Nhóm phân biệt thực thể, nguồn nhiễu và xung đột gồm 13 câu. Cột cuối tính tài liệu đứng đầu thuộc nguồn đúng trong 13 câu đó.

| Cấu hình | Recall@10 | Precision@10 | MRR@10 | nDCG@10 | Nguồn đúng hạng 1 |
|---|---:|---:|---:|---:|---:|
| BM25 | 100% | 12,22% | 0,95370 | 0,96285 | 11/13 |
| Gemma dense | 100% | 12,22% | 0,98148 | 0,98488 | 13/13 |
| Gemma RRF | 100% | 12,22% | 0,99074 | 0,99135 | 13/13 |
| Gemma focus | 100% | 12,22% | 0,98148 | 0,98633 | 13/13 |
| BGE-M3 dense | 100% | 12,22% | 0,99074 | 0,99284 | 13/13 |
| BGE-M3 RRF | 100% | 12,22% | 0,98148 | 0,98749 | 12/13 |
| BGE-M3 focus | 100% | 12,22% | 0,97222 | 0,97950 | 12/13 |
| BGE-M3 RRF + BGE-Reranker-v2-M3 | 100% | 12,22% | 0,97840 | 0,98209 | 13/13 |

Reranker chạy trên 59 ca, một ca dùng exact lookup. P95 rerank là 1,419 giây trong lượt này, so với 0,060 giây cho BGE-M3 RRF. Máy có workload Ollama khác trong lượt rerank. Reranking đưa nguồn đúng lên hạng đầu ở một ca khó. nDCG chung giảm từ 0,98749 xuống 0,98209. Cỡ kho nhỏ và Recall@10 ở trần trên bộ fixture này, nên kết quả không đủ để đổi embedding hoặc bật reranker mặc định. [Các lượt truy xuất](../benchmarks/results/full_eval_retrieval_before.summary.json) · [Đo BGE reranker](../benchmarks/results/full_eval_reranker_after.summary.json)

Chạy lại hai cấu hình focus trên toàn bộ 110 câu sau sửa. Cả bốn chỉ số IR@10 trên tập giữ riêng khớp số trước sửa của từng embedding. Đây là đối chứng retrieval với tách truy vấn theo bề mặt và không gọi model phân tích truy vấn. Ca lệch chủ đề do truy vấn con của model được kiểm tra riêng trong A–G. [Focus sau sửa](../benchmarks/results/full_eval_retrieval_after.summary.json)

### A–G trên ca thực tế

A là CLI, B là API một lượt dùng cấu hình mặc định của model. C và D dùng context được chọn bởi nhãn chuẩn, rồi đối chiếu bản nháp với kết quả qua verifier. E và F dùng retrieval thực tế; bản nháp E được lấy trước verifier từ lượt F khi khả dụng. G thêm đoạn nhiễu cùng chủ đề. Với câu tự đủ toán hạng, F/G dùng calculator; E chạy một lượt sinh riêng. Chấm kết quả trả ra, không chấm nội dung reasoning.

Log A–G theo model và ca (`.rag_data/full_ablation_v2.jsonl`, cục bộ) · [Nguyên nhân gốc](ROOT_CAUSE_ANALYSIS.md)

| Model và ca | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Llama 3.1 · tên và các khoản | Sai | Sai | Sai | Sai | Sai | Chỉ trích nguyên văn | Chỉ trích nguyên văn |
| Llama 3.1 · điều kiện 800 triệu | Sai | Sai | Đúng | Sai | Đúng | Đúng | Đúng |
| Llama 3.1 · ngưỡng 2 tỷ | Sai | Sai | Sai | Sai | Sai | Đúng | Đúng |
| Llama 3.1 · ba mốc thời gian | Đúng | Sai | Đúng | Sai | Sai | Đúng | Đúng |
| Qwen3 · tên và các khoản | Sai | Sai | Đúng | Sai | Đúng | Chỉ trích nguyên văn | Chỉ trích nguyên văn |
| Qwen3 · điều kiện 800 triệu | Sai | Sai | Sai | Sai | Đúng | Đúng | Đúng |
| Qwen3 · ngưỡng 2 tỷ | Sai | Sai | Sai | Sai | Sai | Đúng | Đúng |
| Qwen3 · ba mốc thời gian | Đúng | Đúng | Đúng | Đúng | Đúng | Đúng | Đúng |

56 kết quả được ghi lại trong đợt trước. Khi dùng tiêu chí định dạng hiện tại, F và G đạt 6/8 ca mỗi cấu hình. Hai lượt trích nguyên văn trong mỗi cấu hình thuộc yêu cầu trình bày đủ các khoản và bị loại khỏi số ca đạt. Ba mốc thời gian ở F/G dùng calculator trực tiếp. Hai ca tiền tệ dùng cận và khung có trích dẫn từ context đã truy xuất. Đối chứng C → D làm mất kết quả đúng ở ca 800 triệu và ca thời gian của Llama, cũng như ca trả đủ các khoản của Qwen. Kết quả Llama A và B dao động ở ca thời gian khi sinh theo tham số mặc định.

### Chất lượng end-to-end trên 60 câu giữ riêng

Cấu hình phục vụ dùng Llama 3.1, EmbeddingGemma, Hybrid, kiểm chứng bật và rerank tắt. 60 câu hoàn tất không có lỗi thực thi.

| Chỉ số | Kết quả | Mẫu số |
|---|---:|---:|
| Recall@10 | 100% | 54 câu có nguồn |
| Precision@10 | 12,22% | 54 câu có nguồn |
| MRR@10 / nDCG@10 | 0,99074 / 0,99135 | 54 câu có nguồn |
| Evidence Coverage trong context | 97,22% | 54 câu có nguồn |
| Answer Correctness | 20,00% | 12/60 câu đúng |
| Answer Completeness | 20,06% | 54 câu có đáp án |
| Faithfulness proxy | 75,00% | 20 câu có trả lời |
| Citation Accuracy proxy | 100% | 20 câu có trích dẫn |
| Hallucination proxy | 25,00% | 20 câu có trả lời |
| False Refusal | 62,96% | 34/54 câu có đáp án |
| Correct Abstention | 100% | 6/6 câu không đủ dữ kiện |
| Fallback | 0% | 0/60 câu |
| Latency p50 / p95 | 8,06 / 18,84 giây | 60 câu |
| Token đầu vào / đầu ra trung bình | 2.439,9 / 309,1 | 60 câu |

Recall cao cùng độ đầy đủ thấp xác định chênh lệch sau retrieval ở bộ này. Ví dụ `fin05` áp dụng đúng cận mở/đóng ngoài lĩnh vực pháp luật. `org07` lọt đủ hai nguồn vào context nhưng chỉ giữ một tiền tố mã. `tech03` và `fin02` thất bại khi bản nháp dùng toán hạng chưa đủ căn cứ cho phép tính. Mục tiêu Answer Correctness, False Refusal và Hallucination proxy chưa đạt. Citation Accuracy là điểm của nhóm câu có trích dẫn. [Kết quả từng câu](../benchmarks/results/full_eval_answers_after_v2.jsonl)

Đọc lại cả 20 đầu ra có phần trả lời cùng với tài liệu được dẫn. 17 đầu ra nêu dữ kiện khớp nguồn, thường chỉ trả lời một phần. Ba đầu ra có citation nhưng chỉ lặp lại câu hỏi hoặc đề mục, nên điểm citation theo ID nguồn cao hơn khả năng trả lời hữu ích. Chưa thấy nhận định thực tế bị bịa trong 17 đầu ra có dữ kiện. Mẫu nhỏ và tỷ lệ từ chối cao khiến con số quan sát này chưa đủ để xác nhận mục tiêu hallucination trên dữ liệu khác. [Đối chiếu từng đầu ra với nguồn](../benchmarks/results/full_faithfulness_review.json)

### Tổng hợp toàn bộ 110 câu

Llama 3.1 hoàn tất 110/110 câu với 0 lỗi thực thi. Kết quả sau sửa trên cả dev và held-out có Recall@10 100%, Precision@10 12,00%, MRR@10 0,98250 và nDCG@10 0,98264 trên 100 câu có nguồn. Evidence Coverage 97,00%.

Answer Correctness là 18/110 (16,36%), Answer Completeness 15,67%, False Refusal 71/100, Correct Abstention 10/10 và Fallback 0/110. Trong 29 đầu ra trả lời, Faithfulness proxy là 79,31%, Citation Accuracy proxy 100% và Hallucination proxy 20,69%. Phân tích trực tiếp 20 câu held-out có trả lời được ghi riêng ở trên.

P50/P95 là 7,24/17,98 giây và trung bình 2.343,3 token vào / 288,4 token ra mỗi câu. Mức đỉnh lấy mẫu là 78,4 MiB RSS của tiến trình Python, 15.396,8 MiB RAM toàn máy và 7.586 MiB VRAM trên GPU. Các số tổng hợp theo tập và mẫu số của từng chỉ số nằm trong JSON. [Tổng hợp và tài nguyên](../benchmarks/results/full_eval_answers_after_v2.summary.json)

### Đối chứng trước và sau trên 20 câu giống nhau

Lấy mỗi ba câu theo thứ tự đã chốt của tập giữ riêng. Hai lượt dùng cùng model, embedding, corpus và rubric. Cả hai hoàn tất 20/20 câu, mỗi lượt có 19 câu có đáp án và một câu cần từ chối.

| Chỉ số | Trước | Sau |
|---|---:|---:|
| Answer Correctness | 2/20 | 2/20 |
| Answer Completeness | 15,79% | 15,79% |
| False Refusal | 12/19 | 11/19 |
| Correct Abstention | 1/1 | 1/1 |
| Evidence Coverage | 97,37% | 97,37% |
| Recall@10 | 100% | 100% |
| MRR@10 | 0,95789 | 1,00000 |
| nDCG@10 | 0,96773 | 1,00000 |
| Citation Accuracy proxy | 92,86% | 100% |
| Faithfulness proxy | 71,43% | 62,50% |
| Hallucination proxy | 28,57% | 37,50% |
| Fallback | 0/20 | 0/20 |
| P50/P95 | 9,06/17,27 s | 10,06/22,27 s |
| Token vào/ra trung bình | 2.588,1 / 353,9 | 2.565,4 / 357,1 |

Một câu có đáp án được giữ lại sau sửa, nhưng tổng số câu đúng giữ nguyên. Các proxy trên phần có trả lời có mẫu số 7 trước và 8 sau. Các số này không chứng minh chất lượng trả lời tổng quát tăng. Bốn ca hồi quy có sửa và bằng chứng riêng trong ma trận A–G. [Kết quả trước](../benchmarks/results/full_eval_answers_before.jsonl) · [Đối chứng theo ID câu](../benchmarks/results/full_eval_paired.summary.json)

## Đối chứng A–F cho câu hỏi 800 triệu kèm giải thích và dẫn chiếu

Dùng nguyên văn câu hỏi của người dùng, Ollama local và cùng bản HTML. A và B dùng cùng prompt chứa đủ bốn khoản, không ép JSON và giữ tham số model. C thêm system prompt và schema của dự án. D và E dùng bản nháp từ context thực tế và quyết định kiểm chứng của cùng lượt chạy. Khi F chọn nhánh tính ngưỡng, D và E được chạy trong một đối chứng riêng với nhánh đó tạm bỏ trong runner. A/B là đối chứng dùng chung hai phiên bản vì bản sửa không thay đổi giao diện hoặc cấu hình gọi trực tiếp đó.

Tiêu chí đạt gồm đủ ba hình phạt chính, lập luận `500 triệu ≤ 800 triệu < 2 tỷ` và đúng điểm d khoản 1 Điều 190 theo giả định. Các lời giải có kết luận sai về phạm vi hoặc dùng trích đoạn thay cho lập luận được xếp thiếu hoặc sai.

| Model và phiên bản | A · CLI | B · API | C · Prompt dự án | D · Raw generation | E · Sau verifier | F · Full |
|---|---|---|---|---|---|---|
| Llama trước | Thiếu điểm, thêm “Bảng số 1” | Thiếu điểm, dùng mốc 1 tỷ để diễn giải | Đủ 3 lựa chọn, thiếu lý do và điểm | Đủ 3 lựa chọn, thiếu lý do và điểm | Mất cả 3 | Từ chối |
| Llama sau | Đối chứng A | Đối chứng B | Đủ 3 lựa chọn và cận, thiếu điểm | Lẫn phạm vi chứng khoán | Không giữ nhận định | Đạt |
| Qwen trước | Đủ 3 lựa chọn, thêm khẳng định về khoản 4 | Đủ 3 trong thân bài, kết luận thiếu 1 và nhầm căn cứ khoản 3 | Thiếu cải tạo không giam giữ | Đạt | Đạt | Đạt |
| Qwen sau | Đối chứng A | Đối chứng B | Chạm 1.536 token, JSON rỗng | Đạt | Đạt | Đạt |

Llama mất ba nhận định về hình phạt ở D → E trước sửa. Chúng có trích dẫn hợp lệ và được parser giữ, dù D còn thiếu lý do và điểm. Ở đối chứng sau sửa, Llama sinh thêm claim sai phạm vi ở D và E loại chúng, đồng thời vẫn loại nhầm claim đúng về ba lựa chọn. Full pipeline trả đúng nhờ áp dụng cận và căn cứ trực tiếp bằng phép so sánh xác định. Thời gian F ghi được là 26,93 → 17,51 giây ở Llama và 44,45 → 25,13 giây ở Qwen. Đây là các lượt đơn lẻ, gồm thời gian truy xuất và các lượt phụ trợ. Trace trước (`.rag_data/reasoning_controls_before.jsonl`, cục bộ) · Trace sau (`.rag_data/reasoning_controls_after.jsonl`, cục bộ) · Đối chứng âm (`.rag_data/reasoning_negative_control.json`, cục bộ)

Ollama trả capability `thinking` cho Qwen3. Lượt sinh chính của app để `think=None` theo mặc định model, còn lượt review gửi `think=false`. CLI/API dùng stop và template theo tag model. Llama khai báo `<|start_header_id|>`, `<|end_header_id|>` và `<|eot_id|>`. Qwen khai báo `<|im_start|>` và `<|im_end|>`. App đặt temperature 0, top-p 0,9 và `num_ctx=8192`, không ghi đè stop. Ngân sách `num_predict` thường là 448 với Llama và 1.536 với Qwen, 192 cho lượt review. Qwen tại A/B dùng temperature 0,6 và top-p 0,95 mặc định của Modelfile. Cấu hình Ollama (`.rag_data/full_ollama_configuration.txt`, cục bộ)

### Đối chiếu 20 câu giữ riêng sau khi sửa generation và verifier

Cùng 20 ID từ sáu lĩnh vực, Llama 3.1, EmbeddingGemma, Hybrid, rerank tắt. Ba lượt hoàn tất 20/20. Cùng rubric có kiểm tra loại đầu ra và loại mốc thời gian chỉ xuất hiện dưới dạng toán hạng. Lượt sau đầu tiên ghi trước khi thêm kiểm tra phép cộng thời gian chưa có kết quả vào runtime.

| Chỉ số | Trước | Sau, lượt đầu | Bản cuối |
|---|---:|---:|---:|
| Answer Correctness | 2/20 · 10% | 9/20 · 45% | 10/20 · 50% |
| Answer Completeness | 15,79% | 44,74% | 50,00% |
| False Refusal | 11/19 · 57,89% | 7/19 · 36,84% | 7/19 · 36,84% |
| Correct Abstention | 1/1 | 1/1 | 1/1 |
| Citation Accuracy proxy | 100% trên 8 lượt có dẫn | 95,83% trên 12 lượt có dẫn | 87,50% trên 12 lượt có dẫn |
| Hallucination proxy | 3/8 · 37,50% | 4/12 · 33,33% | 3/12 · 25,00% |
| Fallback | 0/20 | 0/20 | 0/20 |
| Evidence Coverage | 97,37% | 97,37% | 97,37% |
| Latency p50 / p95 | 10,06 / 22,27 s | 6,74 / 26,84 s | 6,50 / 55,75 s |

Hallucination proxy tính cả câu trả lời thiếu từ khóa vàng hoặc trích dẫn lệch. Đọc lại đầu ra cho thấy một lỗi thực tế ở `law10`, khi app nhầm hạn báo hư hỏng với thời hạn giữ hiện vật rồi trả `09:45 + 14 ngày`. Bản chấm ban đầu tính đúng vì thấy `09:45`; bảng đã bỏ điểm đó. `org06` dùng đúng nguồn nhưng gọi “bàn An ninh” là “bộ phận An ninh”. `acad02` lặp tiền đề mà không tính sĩ số. `law04` trả đúng một nửa và thêm một nguồn ngoài tập vàng. Các trường hợp này có tác động khác nhau đến chất lượng trả lời. [Dữ liệu trước](../benchmarks/results/full_eval_answers_after_v2.jsonl) · [Dữ liệu sau](../benchmarks/results/reasoning_eval_after.jsonl) · [Kết quả chấm lại](../benchmarks/results/reasoning_eval_paired.summary.json)

Trong lượt bản cuối, `law10` từ chối sau khi không xác minh được phép tính. `org06` trả sai thành Kế toán và dẫn quy định chứng từ công tác phí `travel.receipt`, trong khi nguồn đúng là `orchid-return`. `law04` và `acad02` vẫn thiếu nội dung. Các yêu cầu chạy cùng thời điểm trên Ollama làm tăng thời gian chờ ở một số lượt bản cuối, nên số p95 này là quan sát khi có tác vụ đồng thời. [Dữ liệu bản cuối](../benchmarks/results/reasoning_eval_final.jsonl) · [Đối chứng ghép theo ID](../benchmarks/results/reasoning_eval_final_paired.summary.json)

### Tổng hợp nhiều khoản và tài liệu chưa dùng để điều chỉnh prompt

HTML kiểm thử chứa đủ bốn khoản và 18 đoạn con. Lượt Llama mới giữ được tên tội và một số khung hình phạt nhưng sinh các lời dẫn danh sách rỗng thay cho nội dung ở một số điểm. Lượt Qwen độc lập cuối chạm giới hạn đầu ra ở một lần sinh và thiếu phần điểm d, đ của hai khoản đầu cùng khoản 4. Cả hai có kết quả `partial` cho yêu cầu trình bày đủ. Yêu cầu riêng “Trích nguyên văn Điều 190” trả đủ bốn khoản trên cả hai model. Lượt chạy tổng hợp và trích nguyên văn có log riêng. Trace theo model (`.rag_data/reasoning_scope_after.jsonl`, cục bộ)

Llama chạy bốn câu trên năm tài liệu giả lập kỹ thuật và quy định kho mới. Câu không có dữ kiện được từ chối đúng. Câu áp dụng quy định mượn xe nâng nêu đúng giấy tờ và thời hạn, nhưng chỉ dẫn quy định và bỏ nguồn xác định nhà thầu. Ở câu đèn báo Aurora, generation trích đúng câu trong sổ tay ở cả hai lượt và verifier vẫn loại. Câu tính giờ bàn giao không xác minh đủ hai chặng và trả về phần thời lượng của một chặng. Kết quả theo rubric văn bản là 2/4, với giới hạn về bằng chứng đa nguồn đã nêu trên. Thời gian chạy của nhóm này có lượt chờ do nhiều bài kiểm thử dùng Ollama cùng lúc. Tài liệu và trace từng ca (`.rag_data/reasoning_unseen.json`, cục bộ)
