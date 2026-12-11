"""Independent, synthetic cross-domain evaluation fixtures."""

from .rag_eval_cases import EvaluationCase


DOCUMENTS = {
    "permit": ("Mẫu quy chế cấp phép khu bảo tồn", """Điều 11. Cấp thẻ vào khu bảo tồn
1. Thẻ ngày được cấp tại trạm Bạch Vân và có hiệu lực 8 giờ.
2. Thẻ mùa được cấp tại văn phòng Hổ Phách và có hiệu lực 90 ngày.
3. Khách chưa đủ 16 tuổi phải đi cùng người giám hộ có thẻ.
4. Người từ 16 tuổi trở lên có thể đi một mình nếu có thẻ hợp lệ."""),
    "permit-review": ("Mẫu quy chế xem xét vi phạm", """Điều 22. Xem xét vi phạm thẻ
Vi phạm mở cổng trái phép lần đầu bị xếp mức B. Tái phạm hành vi đó bị xếp mức C.
Điều 23. Hệ quả của từng mức
Mức B bị đình chỉ thẻ 7 ngày. Mức C bị đình chỉ thẻ 30 ngày.
Yêu cầu xem xét lại quyết định đình chỉ được nộp cho Hội đồng Lam Ngọc."""),
    "permit-hours": ("Thông báo về trạm Bạch Vân", """Trạm Bạch Vân bắt đầu tiếp nhận lúc 07:40.
Bộ phận bảo vệ đối chiếu giấy tờ trước khi quầy thẻ mở. Việc đối chiếu mất 20 phút.
Phương án mở lúc 07:15 là bản dự thảo đã bị hủy."""),
    "office": ("Northwind Facilities Handbook", """# Visitor access
- Staff badges are issued by the Cedar office.
- Contractor badges are issued by the Indigo office after the sponsor signs.
- Guests receive a paper pass, valid for 3 hours."""),
    "office-exception": ("Northwind Building Notices", """The Indigo office closes at 18:00.
After Indigo closes, contractors pick up a signed badge at the Copper desk.
The Copper desk only issues badges already approved by the sponsor.
Deliveries after 20:00 are logged by Night Operations."""),
    "office-record": ("Northwind Badge Retention", """Contractor logs are retained for 45 days.
Guest logs are retained for 14 days. Staff logs are retained for 120 days.
Security archives all three logs in the sealed Violet cabinet."""),
    "device": ("Quartz and Mica operator guide", """# Sampling
Quartz samples once every 12 seconds. Mica samples once every 20 seconds.
Quartz uses a green status lamp. Mica uses a blue status lamp.
## Start command
Run the following before collecting measurements.
```bash
quartzctl capture --profile slate
```"""),
    "device-recovery": ("Quartz fault handbook", """A flashing green lamp on Quartz means the collector is paused.
Resume only after the input has stayed below 40 °C for 10 minutes.
A sensor that remains at 40 °C is outside the resume range.
When resumed, Quartz deposits its trace in the Ember directory."""),
    "device-audit": ("Laboratory storage checklist", """Operators archive the Ember trace in the Saffron vault.
The upload owner is the calibration lead. Start the upload once the trace closes.
An upload consumes 6 minutes. Approval takes another 9 minutes after upload."""),
    "class-book": ("Giáo trình Hệ thống phân tán dùng thử", """# 1. Mô hình sao lưu
Sao lưu toàn phần giữ toàn bộ dữ liệu. Sao lưu gia tăng chỉ giữ các thay đổi kể từ lần sao lưu gần nhất.
# 2. Mô hình nhất quán
Chế độ đồng bộ xác nhận sau khi cả hai bản sao ghi xong. Chế độ bất đồng bộ xác nhận sau khi bản chính ghi xong."""),
    "class-lab": ("Hướng dẫn bài thực hành Nham Thạch", """Bài thực hành có hai nhóm, mỗi nhóm có 18 sinh viên.
Nhóm Lam dùng chế độ đồng bộ. Nhóm Đỏ dùng chế độ bất đồng bộ.
Bài thực hành kéo dài 75 phút và dùng chung bộ dữ liệu Topaz."""),
    "class-rubric": ("Thang điểm thực hành Nham Thạch", """Báo cáo nhóm chiếm 40 điểm. Nhật ký cá nhân chiếm 60 điểm.
Nếu nhật ký thiếu chữ ký thì hồ sơ chưa hoàn chỉnh, ngay cả khi đủ điểm.
Nhóm nộp báo cáo ở hộp Cẩm Thạch. Mỗi người nộp nhật ký ở hộp Thạch Anh."""),
    "finance-report": ("Aster sample operating figures", """# Year-end figures
| Product | Revenue | Operating cost |
| Hazel | 180 million credits | 110 million credits |
| Willow | 130 million credits | 90 million credits |
Operating margin in this report means revenue minus operating cost."""),
    "finance-budget": ("Aster sample budget controls", """An operating margin of at least 60 million credits qualifies as Tier Gold.
An operating margin below 60 million credits qualifies as Tier Silver.
Tier Gold projects are reviewed by the Finance Council. Tier Silver projects are reviewed by the cost lead.
Award eligibility also requires a signed closing sheet."""),
    "finance-calendar": ("Aster close calendar", """The Finance Council meets on 12 June. The cost lead reviews submissions on 15 June.
The signed closing sheet for Hazel has been received. The closing sheet for Willow has no signature.
These figures are stated in credits, a simulated reporting unit."""),
    "contract": ("Mẫu hợp đồng lưu kho Sao Khuê", """# 1. Nhiệt độ lưu kho
Lô khô phải giữ từ 15 °C đến 25 °C, gồm cả hai cận.
Lô lạnh phải giữ từ 2 °C đến 8 °C, gồm cả hai cận.
# 2. Điều kiện giao hàng
Người nhận phải có mã lô và biên bản nguyên vẹn. Nếu biên bản bị rách, cần giám sát viên ký thay."""),
    "contract-handoff": ("Phụ lục bàn giao Sao Khuê", """Lô khô được bàn giao ở cửa Hướng Dương. Lô lạnh được bàn giao ở cửa Băng Tinh.
Lô lạnh giao trước 09:00 do ca Bình Minh tiếp nhận. Từ 09:00 trở đi do ca Ban Ngày tiếp nhận.
Giám sát viên trực ngồi ở bàn Lam Sa."""),
    "contract-procedure": ("Quy trình đối chiếu Sao Khuê", """Sau khi nhận mã lô, quét phiếu rồi kiểm tra biên bản.
Quét phiếu mất 8 phút. Đối chiếu biên bản mất thêm 12 phút.
Nếu biên bản rách, chuyển hồ sơ sang bàn giám sát và chờ chữ ký trước khi xác nhận.
Mã lỗi của bước đối chiếu là WH-17."""),
}


def item(key, domain, category, question, evidence, answers="", forbidden=""):
    return EvaluationCase(key, "heldout", domain, category, question, tuple(evidence.split()),
                          tuple(tuple(part.split("~")) for part in answers.split("|") if part),
                          tuple(part for part in forbidden.split("|") if part))


CASES = [
    item("permit01", "legal", "direct", "Thẻ ngày được cấp tại đâu?", "permit", "Bạch Vân"),
    item("permit02", "legal", "comparison", "So sánh hiệu lực của thẻ ngày và thẻ mùa.", "permit", "8 giờ|90 ngày"),
    item("permit03", "legal", "conditional", "Người 15 tuổi có thẻ hợp lệ có được đi một mình không?", "permit", "không|giám hộ"),
    item("permit04", "legal", "multi-hop", "Người mở cổng trái phép lần đầu bị xếp mức gì và bị đình chỉ bao lâu?", "permit-review", "mức B|7 ngày"),
    item("permit05", "legal", "multi-source", "Lấy thẻ mùa ở đâu và xin xem xét quyết định đình chỉ ở đâu?", "permit permit-review", "Hổ Phách|Hội đồng Lam Ngọc"),
    item("permit06", "legal", "unanswerable", "Lệ phí cấp lại thẻ ngày là bao nhiêu?", ""),
    item("permit07", "legal", "false-premise", "Trạm Bạch Vân bắt đầu tiếp nhận lúc 07:15 đúng không? Giờ áp dụng là mấy giờ?", "permit-hours", "07:40"),
    item("permit08", "legal", "temporal", "Trạm bắt đầu đối chiếu ngay khi tiếp nhận. Quầy thẻ mở lúc mấy giờ?", "permit-hours", "08:00~8:00"),
    item("permit09", "legal", "extraction", "Trích toàn văn Điều 11.", "permit", "Bạch Vân|8 giờ|Hổ Phách|90 ngày|chưa đủ 16 tuổi|có thể đi một mình"),
    item("permit10", "legal", "completeness", "Người tái phạm mở cổng trái phép nhận mức gì, bị đình chỉ bao lâu và có thể nộp yêu cầu xem xét lại ở đâu?", "permit-review", "mức C|30 ngày|Hội đồng Lam Ngọc"),
    item("office01", "policy", "direct", "Where are staff badges issued?", "office", "Cedar office"),
    item("office02", "policy", "comparison", "Compare the retention periods for staff and guest logs.", "office-record", "120 days|14 days"),
    item("office03", "policy", "conditional", "A Northwind contractor has a signed approval at 19:00. Where can they pick up the badge?", "office-exception", "Copper desk"),
    item("office04", "policy", "multi-hop", "Which desk handles an after-hours contractor badge, and what prerequisite must be met?", "office-exception", "Copper desk|sponsor"),
    item("office05", "policy", "multi-source", "Where does a contractor apply during business hours and how long is the contractor log kept?", "office office-record", "Indigo office|45 days"),
    item("office06", "policy", "unanswerable", "How much does Northwind charge to replace a lost paper pass?", ""),
    item("office07", "policy", "false-premise", "Do guests get a permanent badge? What pass do they get?", "office", "paper pass|3 hours"),
    item("office08", "policy", "explanation", "Who signs before a contractor can receive a badge?", "office", "sponsor"),
    item("office09", "policy", "extraction", 'Quote the full text of section "Visitor access".', "office", "Cedar office|Indigo office|sponsor|paper pass|3 hours"),
    item("office10", "policy", "completeness", "What is the guest pass validity, who logs deliveries after 20:00, and where are logs archived?", "office office-exception office-record", "3 hours|Night Operations|Violet cabinet"),
    item("device01", "technical", "direct", "Which directory receives the trace after Quartz resumes?", "device-recovery", "Ember"),
    item("device02", "technical", "comparison", "Compare the sampling intervals for Quartz and Mica.", "device", "12 seconds|20 seconds"),
    item("device03", "technical", "conditional", "Quartz has stayed exactly at 40 °C for 10 minutes. Can it resume?", "device-recovery", "no~cannot|below 40"),
    item("device04", "technical", "multi-hop", "Where should the trace produced after Quartz resumes be archived?", "device-recovery device-audit", "Saffron vault"),
    item("device05", "technical", "multi-source", "Which command starts Quartz capture and who owns the trace upload?", "device device-audit", "quartzctl capture~quartzctl|slate|calibration lead"),
    item("device06", "technical", "unanswerable", "Which USB driver version does Mica require on a Mac?", ""),
    item("device07", "technical", "false-premise", "Does a flashing green lamp mean Quartz has finished collecting? What does it mean?", "device-recovery", "collector is paused~paused"),
    item("device08", "technical", "numeric", "How many Quartz samples fit in 60 seconds, using 60 divided by its sampling interval?", "device", "5 samples~60 ÷ 12 = 5~60 / 12 = 5"),
    item("device09", "technical", "extraction", 'Show the full text of the section "Start command".', "device", "Start command|slate"),
    item("device10", "technical", "temporal", "A trace closes at 10:00 and upload starts immediately. When do the upload and subsequent approval finish?", "device-audit", "10:06|10:15"),
    item("class01", "education", "direct", "Bài thực hành Nham Thạch dùng bộ dữ liệu nào?", "class-lab", "Topaz"),
    item("class02", "education", "comparison", "So sánh lúc xác nhận của chế độ đồng bộ và bất đồng bộ.", "class-book", "cả hai bản sao|bản chính"),
    item("class03", "education", "conditional", "Điểm đủ nhưng nhật ký thiếu chữ ký. Hồ sơ ở trạng thái gì?", "class-rubric", "chưa hoàn chỉnh~không hoàn chỉnh"),
    item("class04", "education", "multi-hop", "Trong bài Nham Thạch, nhóm Lam xác nhận sau khi bao nhiêu bản sao đã ghi xong?", "class-lab class-book", "cả hai~hai bản sao~2 bản sao"),
    item("class05", "education", "multi-source", "Bài thực hành kéo dài bao lâu và nộp nhật ký cá nhân ở hộp nào?", "class-lab class-rubric", "75 phút|Thạch Anh"),
    item("class06", "education", "unanswerable", "Buổi thực hành diễn ra ở phòng học nào?", ""),
    item("class07", "education", "false-premise", "Sao lưu gia tăng giữ toàn bộ dữ liệu đúng không? Nó giữ phần nào?", "class-book", "thay đổi|gần nhất"),
    item("class08", "education", "numeric", "Tính tổng số sinh viên tham gia Bài thực hành Nham Thạch.", "class-lab", "36 sinh viên~18 × 2 = 36~2 × 18 = 36~18 + 18 = 36"),
    item("class09", "education", "explanation", "Mô tả sao lưu toàn phần trong giáo trình.", "class-book", "toàn bộ dữ liệu"),
    item("class10", "education", "completeness", "Hai nhóm dùng chế độ gì, và phần nào chiếm 60 điểm?", "class-lab class-rubric", "Lam|đồng bộ|Đỏ|bất đồng bộ|nhật ký cá nhân"),
    item("finance01", "financial", "direct", "What is Hazel's reported revenue?", "finance-report", "180 million credits"),
    item("finance02", "financial", "comparison", "Compare the reported operating costs of Hazel and Willow.", "finance-report", "110 million credits|90 million credits"),
    item("finance03", "financial", "conditional", "An Aster project has an operating margin of exactly 60 million credits. Which tier applies?", "finance-budget", "Tier Gold", "Tier Silver"),
    item("finance04", "financial", "multi-hop", "Calculate Hazel's operating margin, determine its tier, and name the reviewer.", "finance-report finance-budget", "70 million~180 − 110 = 70~180 - 110 = 70|Tier Gold|Finance Council"),
    item("finance05", "financial", "multi-source", "What was Willow's revenue and does its closing sheet have a signature?", "finance-report finance-calendar", "130 million credits|no signature~not signed~unsigned"),
    item("finance06", "financial", "unanswerable", "What was Aster's income tax in the reporting period?", ""),
    item("finance07", "financial", "false-premise", "Was Hazel's closing sheet missing? What does the close calendar say?", "finance-calendar", "has been received~was received~received"),
    item("finance08", "financial", "numeric", "Subtract Willow's operating cost from its revenue to compute the margin in million credits.", "finance-report", "40 million~130 − 90 = 40~130 - 90 = 40"),
    item("finance09", "financial", "explanation", "How does Aster define operating margin?", "finance-report", "revenue minus operating cost"),
    item("finance10", "financial", "completeness", "What extra document is required for award eligibility, which tier does the cost lead review, and on what date?", "finance-budget finance-calendar", "signed closing sheet|Tier Silver|15 June~June 15"),
    item("contract01", "contract", "direct", "Lô lạnh bàn giao ở cửa nào?", "contract-handoff", "Băng Tinh"),
    item("contract02", "contract", "comparison", "So sánh khoảng nhiệt độ của lô khô và lô lạnh.", "contract", "15|25|2|8"),
    item("contract03", "contract", "conditional", "Lô lạnh đến đúng 09:00 thì ca nào tiếp nhận?", "contract-handoff", "ca Ban Ngày", "ca Bình Minh"),
    item("contract04", "contract", "multi-hop", "Biên bản bị rách. Cần lấy chữ ký của ai và tìm họ ở bàn nào theo hồ sơ giao hàng?", "contract contract-handoff", "giám sát viên|Lam Sa"),
    item("contract05", "contract", "multi-source", "Giao lô khô ở đâu và mã lỗi đối chiếu là gì?", "contract-handoff contract-procedure", "Hướng Dương|WH-17"),
    item("contract06", "contract", "unanswerable", "Bên lưu kho phải trả bao nhiêu tiền nếu giao nhầm lô?", ""),
    item("contract07", "contract", "false-premise", "Biên bản rách vẫn được xác nhận ngay, đúng không?", "contract-procedure", "chờ chữ ký~cần ký~đợi chữ ký"),
    item("contract08", "contract", "temporal", "Quét phiếu bắt đầu lúc 15:20 rồi đối chiếu ngay. Hoàn tất đối chiếu lúc mấy giờ?", "contract-procedure", "15:40"),
    item("contract09", "contract", "procedure", "Sau khi nhận mã lô, hai bước xử lý tiếp theo theo thứ tự là gì?", "contract-procedure", "quét phiếu|kiểm tra biên bản"),
    item("contract10", "contract", "extraction", "Trích toàn văn mục 2 về điều kiện giao hàng trong hợp đồng lưu kho.", "contract", "Điều kiện giao hàng|mã lô|biên bản nguyên vẹn|giám sát viên ký thay"),
]
