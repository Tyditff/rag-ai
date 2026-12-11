# Kiến trúc Local Document RAG

## Luồng dữ liệu

```mermaid
flowchart LR
    U[URL hoặc văn bản dán] --> P[Bộ phân tích]
    F[PDF DOCX TXT MD XLSX] --> P
    P --> S[Đoạn nguồn và vị trí]
    S --> K[(SQLite cho kho nội bộ)]
    K --> I[Đoạn cha và đoạn con]
    S --> I
    I --> V[Embedding Ollama]
    I --> B[BM25]
    V --> R[RRF và rerank tùy chọn]
    B --> R
    R --> C[Context theo ngân sách]
    U --> M[Phép tính từ câu hỏi]
    M --> A
    C --> N[Đối chiếu ngưỡng định lượng]
    N --> A
    C --> L[Ollama sinh nhận định kèm trích dẫn]
    L --> X[Kiểm chứng và thử lại tối đa một lần]
    X --> A[Trả lời, trích dẫn và trạng thái thiếu căn cứ]
```

## Kho và lập chỉ mục

- `rag/documents.py` đọc nội dung theo trang PDF, đoạn và bảng DOCX, các dòng văn bản/Markdown, hoặc sheet và hàng XLSX. File Office cũng được giới hạn kích thước giải nén. SQLite lưu tài liệu đã phân tích theo ID, cập nhật và xóa trong transaction. Các định dạng có cấu trúc không cung cấp đủ thông tin vị trí sẽ có trường tương ứng rỗng.
- `rag/retrieval.py` gom nội dung theo cây tiêu đề, chương, mục, điều, khoản, điểm và trang đã nhận diện. Đoạn con mang ID và hash riêng, liên kết đoạn cha. Với tập đoạn văn thuần đủ ngắn và không có tiêu đề, hệ thống tìm điểm chuyển chủ đề bằng cosine giữa embedding liền kề. Các đoạn có cấu trúc dùng ranh giới của nguồn.
- Index vector và BM25 sống trong từng phiên. Chữ ký index gồm hash tài liệu, model embedding và digest Ollama, chunk size và overlap. Thay đổi chữ ký vô hiệu hóa index cũ. Các cập nhật nguồn tạm thời chỉ thay index đang dùng sau khi embedding thành công.

## Truy xuất và kiểm chứng

- Câu hỏi đơn chạy một truy vấn. Các nhánh nối rõ ràng có thể tách tối đa hai truy vấn con và giữ câu hỏi gốc. Dense cosine và BM25 tiếng Việt chuẩn hóa dấu được hợp nhất bằng RRF trên các đoạn cha, lọc metadata và loại trùng. Nếu chọn reranker, model Ollama xếp lại danh sách tối đa tám đoạn. Danh sách còn được giới hạn theo Top-K, độ dài câu hỏi và ngân sách context.
- Model sinh JSON gồm nhận định, loại dữ kiện, ID dòng tài liệu và trích dẫn từ câu hỏi khi cần. App ánh xạ ID dòng về đoạn trích và kiểm tra số liệu, giờ, vị trí và các toán hạng đối với đúng tập bằng chứng của nhận định.
- `rag/calculator.py` tính số học và giờ từ các toán hạng có căn cứ. Phép tính độc lập có cú pháp rõ chạy trực tiếp. Với suy luận dựa thêm vào tài liệu, app xác nhận kết quả và dùng review Ollama để kiểm tra quan hệ giữa các dữ kiện và phạm vi của trích dẫn.
- Review đánh giá các yêu cầu trong câu hỏi riêng với tính đúng của từng nhận định. Hệ thống có thể truy xuất thêm và thử lại một lần, đồng thời giữ câu trả lời từng phần đã được xác nhận nếu lượt sau kém đầy đủ hơn.
- Giao diện phục vụ và so sánh model dùng kiểm chứng. Runner A–G có pha đối chứng đọc bản nháp trước verifier để đo riêng chất lượng sinh.
- Review gán nhãn kiểm chứng riêng cho từng claim và xác định độ đầy đủ từng yêu cầu bằng các trường có giới hạn. Trace lưu cả nhận định đưa vào, số bị loại, lý do và bản cuối do backend hiển thị.
- App lấy thinking mặc định của model cho lượt sinh chính. Bộ parse chỉ đọc nội dung cuối. Debug Mode xuất câu hỏi gốc, truy vấn triển khai, thứ hạng, nguồn được chọn, prompt, nội dung cuối Ollama, kết quả parse, kiểm chứng và thời gian từng bước. Bản xuất trên giao diện bỏ trường thinking.
- `rag/rules.py` chuẩn hóa số tiền, chọn phạm vi nguồn theo cụm từ có căn cứ và kiểm tra từng cận. Với quy tắc dạng văn xuôi, phép đối chiếu cần ngưỡng gắn cùng đại lượng và giả định rõ trong câu hỏi. Nếu có nhiều khung phù hợp hoặc phạm vi mơ hồ, luồng sinh và kiểm chứng xử lý tiếp.
- Yêu cầu giải thích hoặc dẫn chiếu có thể đi cùng phép đối chiếu ngưỡng. Pipeline dùng dòng hành vi trong cùng phạm vi nguồn để dẫn chiếu điểm khi có đối sánh rõ ràng. Căn cứ được giữ riêng với dữ kiện người dùng và kết luận suy ra.
- Trích nguyên văn chỉ là đầu ra trực tiếp cho yêu cầu trích văn bản. Với yêu cầu đầy đủ từng phần, pipeline ưu tiên bản diễn giải có trích dẫn. Lượt thử lại có thể sinh riêng các phần còn thiếu, rồi kiểm tra kết quả ghép với các nhận định hợp lệ.
- Truy vấn con được kiểm tra theo thực thể và số có trong câu hỏi. Truy vấn mở rộng bổ sung giữ cả điều kiện được nhận diện. Khi mọi truy vấn con vẫn cùng chủ đề, context giữ lọc theo chủ đề dù câu hỏi là so sánh.

## Truy xuất HTML theo cấu trúc tài liệu

- `rag/html.py` chọn vùng toàn văn, giữ cấu trúc block và địa chỉ HTML, loại giao diện, kiểm tra các dấu hiệu hạn chế truy cập và đối chiếu mục lục hoặc số điều công bố nếu có.
- `rag/hierarchy.py` xây nút tài liệu, chương, mục, điều, khoản, điểm. Tiêu đề tạo nút phân cấp và được đưa vào metadata của các đoạn nội dung. Vector chỉ đại diện cho đoạn có nội dung.
- Tham chiếu như khoản 2 của một điều đi qua lookup metadata. Nhiều phạm vi được gửi xen kẽ để mỗi phạm vi có cơ hội vào context. Truy vấn ngữ nghĩa giữ dense/BM25/RRF và mở rộng từ đoạn trúng sang khoản liên quan cùng điều. Context sử dụng đoạn con khi đoạn cha không vừa ngân sách.
- Yêu cầu trích nguyên văn có thể đọc trực tiếp từ đúng phạm vi metadata. Yêu cầu trình bày đầy đủ được kiểm tra theo dòng mở đầu và mục con trước khi báo hoàn tất. Debug ghi phạm vi exact, mã cha/con, các đoạn bị loại, context và trường hợp vượt ngân sách.

## Giới hạn

Kho hỗ trợ text đã trích xuất từ PDF. XLSX đọc giá trị được lưu của công thức. Trình tách heading và đa truy vấn nhận diện một số mẫu phổ biến. Kiểm chứng ngữ nghĩa và rerank dùng model cục bộ nên vẫn có thể bỏ sót hoặc từ chối nhầm. Ngân sách token phía app dùng giới hạn bảo thủ theo số byte UTF-8, còn token đo được lấy từ phản hồi Ollama.

Các cấu hình Ollama được đọc qua API local. Số liệu RAM và VRAM trống giúp ước lượng điều kiện chạy, với VRAM chỉ hiển thị khi `nvidia-smi` khả dụng. Vận hành một người dùng local và bind loopback. [Tài liệu chat của Ollama](https://docs.ollama.com/api/chat)
