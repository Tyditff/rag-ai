# Changelog

## 2026-12-11

- Kiểm chứng ngay phép đối chiếu ngưỡng khi câu hỏi còn yêu cầu giải thích hoặc dẫn chiếu. Đối chiếu điểm được dẫn với dòng nguồn và khoản tương ứng.
- Dùng verdict riêng theo nhận định và cờ hoàn thành riêng theo yêu cầu. Giữ trace của parser, kiểm chứng và post-processing, với lượt sửa giới hạn khi thiếu nội dung.
- Tách yêu cầu trích nguyên văn khỏi yêu cầu giải thích hoặc tóm tắt. Không lấy phần trích nguyên văn thay cho bản diễn giải bị thiếu.

- Chặn đoạn cùng từ khóa nhưng khác chủ đề khi các truy vấn con so sánh cùng một đối tượng. Xác thực thực thể, điều kiện và số ở bước tạo truy vấn mở rộng.
- Đối chiếu ngưỡng tiền với Decimal, cận mở/đóng và trích dẫn cùng phạm vi. Lưu riêng trace phép tính và trace trích nguyên văn.
- Bổ sung báo cáo nguyên nhân, 110 câu đánh giá với tập giữ riêng ngoài corpus cũ, runner A–G và trace export gồm thời gian, ngân sách và nhận định bị loại.
- Giữ kiểm chứng trong chế độ so sánh của dashboard. Sửa lỗi expander lồng nhau khi hiển thị nguồn hoặc debug cho kết quả so sánh.

- Giữ entry point Streamlit, chế độ tải URL, chế độ dán văn bản, xử lý Cloudflare, tải theo giới hạn và xem nguồn.
- Thêm kho tài liệu SQLite cục bộ và bộ đọc PDF, DOCX, TXT, Markdown, XLSX. Index tái tạo khi dữ liệu hoặc model embedding thay đổi.
- Thêm metadata nguồn, tách theo cấu trúc, ngữ nghĩa cho tài liệu văn xuôi phù hợp, đoạn cha và đoạn con.
- Thêm dense cosine, BM25, RRF, lọc metadata, truy vấn con giới hạn và rerank local tùy chọn.
- Thêm đầu ra JSON, kiểm tra nguồn trích, đơn vị, phép tính cơ bản, điều kiện biên và một lượt sửa tối đa.
- Thêm danh sách model theo Ollama API, tài nguyên máy, tham số, đối chiếu hai cấu hình và debug.
- Thêm kiểm thử parser, kho, retrieval và verification. Giữ bộ cố định 50 câu và mã baseline để chạy đối chiếu A–F.

- Sửa hồi quy HTML làm đứt liên kết nội dòng và sai metadata điều. Phân biệt vùng toàn văn với bản tóm tắt và kiểm tra dấu hiệu tài liệu bị thiếu.
- Thêm hierarchy, exact lookup nhiều điều khoản, mở rộng theo cha và lựa chọn đoạn con theo ngân sách context. Loại văn bản giao diện và tiêu đề độc lập khỏi vector.
- Vô hiệu hóa index cũ, reindex URL từ HTML nguồn, bổ sung log cha/con và chạy lại kiểm thử trên tài liệu thực cùng 50 câu benchmark với model trước đó.
