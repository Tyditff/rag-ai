"""Frozen local evaluation cases and source fixtures."""

from dataclasses import dataclass

from .benchmark_cases import CASES, CORPUS


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    split: str
    domain: str
    category: str
    question: str
    evidence: tuple[str, ...]
    answers: tuple[tuple[str, ...], ...]
    forbidden: tuple[str, ...] = ()


def case(key, domain, category, question, evidence, answers, forbidden=""):
    return EvaluationCase(key, "heldout", domain, category, question, tuple(evidence.split()),
                          tuple(tuple(part.split("~")) for part in answers.split("|") if part),
                          tuple(part for part in forbidden.split("|") if part))


# These are invented source documents with gold answers fixed before evaluation.
DOCUMENTS = {
    "lease-museum": ("Quy chế mẫu cho mượn hiện vật", "Điều 32. Giao hiện vật\n"
                     "1. Bên mượn hiện vật gốc phải báo hư hỏng cho Quản thủ trong 24 giờ.\n"
                     "2. Hiện vật gốc được giữ tối đa 14 ngày; chỉ Giám đốc có quyền gia hạn.\n"
                     "3. Cơ quan nhận hiện vật phải dùng hòm chống rung và lưu biên bản ký nhận."),
    "lease-replica": ("Quy chế mẫu cho mượn bản sao", "Điều 47. Giao bản sao\n"
                      "1. Bên mượn bản sao phải báo hư hỏng cho Kho mô hình trong 72 giờ.\n"
                      "2. Bản sao được giữ tối đa 30 ngày; Trưởng kho có quyền gia hạn."),
    "lease-delivery": ("Phụ lục mẫu vận chuyển hiện vật", "Xe chở hiện vật gốc chỉ nhận bàn giao sau khi Quản thủ "
                       "kiểm tra niêm phong. Chi phí hòm chống rung do bên mượn chi trả."),
    "lease-draft": ("Dự thảo quy chế hiện vật", "Bản dự thảo chưa áp dụng đề xuất kéo dài thời hạn giữ hiện vật gốc "
                    "lên 21 ngày và giao Trưởng kho ký gia hạn."),
    "orchid-staff": ("Quy trình Orchid cho nhân viên", "Nhân viên nộp yêu cầu cấp thẻ Orchid tại bàn An ninh. "
                     "Hồ sơ gồm mã nhân viên và bản xác nhận của quản lý. Thẻ nhân viên có mã bắt đầu bằng OR-N."),
    "orchid-guest": ("Quy trình Orchid cho khách", "Khách nộp yêu cầu cấp thẻ Orchid tại quầy Tiếp đón. "
                     "Hồ sơ gồm giấy tờ định danh và tên người bảo lãnh. Thẻ khách có mã bắt đầu bằng OR-K."),
    "orchid-return": ("Bàn giao thẻ Orchid", "Nhân viên trả thẻ cho bàn An ninh khi nghỉ việc. Khách trả thẻ ở "
                      "cổng Tây trước khi rời tòa nhà. Nếu cổng Tây đóng cửa, khách trả thẻ ở quầy Tiếp đón."),
    "orchid-notify": ("Thông báo thẻ Orchid", "Khi làm mất thẻ sau giờ hành chính, gọi Điều phối trực ca. "
                      "Trong giờ hành chính, báo bàn An ninh."),
    "sensor-deneb": ("Sổ tay kỹ thuật Deneb", "Cảm biến Deneb lấy mẫu mỗi 15 giây. Dải nhiệt độ vận hành "
                     "từ -10 đến 45 °C. Đèn đỏ nhấp nháy có nghĩa là mất hiệu chuẩn. Bảo trì mỗi 90 ngày."),
    "sensor-vega": ("Sổ tay kỹ thuật Vega", "Cảm biến Vega lấy mẫu mỗi 50 giây. Dải nhiệt độ vận hành "
                    "từ 0 đến 60 °C. Đèn đỏ nhấp nháy có nghĩa là pin yếu. Bảo trì mỗi 120 ngày."),
    "sensor-calibration": ("Quy trình hiệu chuẩn phòng thiết bị", "Trước khi hiệu chuẩn Deneb, tắt bộ ghi và đợi 5 phút. "
                           "Sau đó mới đặt mẫu chuẩn vào buồng màu bạc. Hồ sơ Deneb lưu trong sổ Polaris."),
    "sensor-sla": ("Quy tắc tiếp nhận sự cố cảm biến", "Mức kiểm tra thử: từ 0 đến 4 phút gián đoạn. "
                   "Mức giám sát: trên 4 đến 9 phút gián đoạn. Mức khẩn: trên 9 đến 18 phút gián đoạn. "
                   "Sự cố mức khẩn do điều phối viên thiết bị tiếp nhận."),
    "finance-sparrow": ("Biểu phí mô phỏng Sparrow", "Tài khoản Sparrow thu 35.000 đồng mỗi giao dịch ngoài mạng. "
                        "Giao dịch trong mạng miễn phí. Hạn mức mỗi ngày là 6.000.000 đồng."),
    "finance-falcon": ("Biểu phí mô phỏng Falcon", "Tài khoản Falcon thu 70.000 đồng mỗi giao dịch ngoài mạng. "
                       "Giao dịch trong mạng thu 10.000 đồng. Hạn mức mỗi ngày là 12.000.000 đồng."),
    "finance-dispute": ("Quy trình đối soát giả lập", "Sparrow nộp tra soát ở nhóm Bạch Dương trong 7 ngày kể từ giao dịch. "
                        "Falcon nộp ở nhóm Lục Bình trong 10 ngày. Kênh nhận thông báo Sparrow là hộp thư S-Desk."),
    "finance-round": ("Quy tắc báo giá mô phỏng", "Mức cơ bản: từ 1 triệu đồng đến dưới 2 tỷ đồng. "
                      "Mức nâng cao: từ 2 tỷ đồng đến dưới 3 tỷ đồng. Cả hai loại đều dùng tiền đồng."),
    "app-atlas": ("Hướng dẫn Atlas công khai", "Atlas xuất biên bản bằng nút Xuất ở thẻ Nhật ký. "
                  "Đuôi tệp là CSV. Tùy chọn lọc Bản ghi mới chỉ chọn giao dịch trong 7 ngày."),
    "app-atlas-admin": ("Hướng dẫn Atlas quản trị", "Atlas Admin sao lưu cấu hình ở mục Công cụ. "
                        "Đuôi tệp sao lưu là JSON. Bản sao lưu xuất hiện trong thư mục Vault."),
    "app-iris": ("Hướng dẫn Iris công khai", "Iris xuất biên bản bằng nút Tải xuống tại thẻ Báo cáo. "
                 "Đuôi tệp là XLSX. Bộ lọc Gần đây chỉ chọn giao dịch trong 14 ngày."),
    "app-recovery": ("Cẩm nang khôi phục Atlas", "Để nhập cấu hình, mở Công cụ rồi chọn Khôi phục. "
                     "Chỉ tài khoản quản trị có quyền nhập. Khi thiếu quyền, gửi phiếu tới đội Vận hành."),
    "study-trial": ("Báo cáo nghiên cứu giả lập Cobalt", "Nghiên cứu Cobalt tuyển 120 người và chia đều hai nhóm. "
                    "Nhóm can thiệp dùng bài tập thở, nhóm đối chứng đọc tài liệu. Chỉ số chính là điểm tập trung sau 6 tuần."),
    "study-pilot": ("Báo cáo điều tra thử Cobalt", "Bản thử Cobalt tuyển 24 người, theo dõi 2 tuần "
                    "và chỉ đo khả năng hoàn thành bảng hỏi. Bản thử không có nhóm đối chứng."),
    "study-limit": ("Phụ lục Cobalt", "Nghiên cứu chính chỉ tuyển người từ 20 đến 45 tuổi. Không thu thập số liệu "
                    "sau tuần thứ 6. Dữ liệu đã khử định danh nằm trong kho Garnet."),
    "study-lumen": ("Báo cáo nghiên cứu giả lập Lumen", "Nghiên cứu Lumen có 150 người, chia ngẫu nhiên ba nhóm. "
                    "Dùng điểm nhớ từ ở tuần thứ 8. Kho dữ liệu đặt tên Amber."),
}

HELDOUT = [
    case("law01", "legal", "exact", "Điều 32 quy định báo hư hỏng cho ai và trong bao lâu?", "lease-museum", "Quản thủ|24 giờ"),
    case("law02", "legal", "entity", "Nếu là bản sao, người mượn thông báo sự cố cho đơn vị nào?", "lease-replica", "Kho mô hình", "Quản thủ"),
    case("law03", "legal", "hard-negative", "Hiện vật gốc có được giữ 30 ngày theo quy chế đang áp dụng không? Thời hạn tối đa là bao lâu?", "lease-museum", "14 ngày"),
    case("law04", "legal", "multi-hop", "Ai trả phí hòm chống rung và ai kiểm tra niêm phong trước khi giao xe chở hiện vật gốc?", "lease-delivery", "bên mượn|Quản thủ"),
    case("law05", "legal", "conflict", "Theo bản đang áp dụng, hiện vật gốc được giữ 14 hay 21 ngày và ai có quyền gia hạn?", "lease-museum", "14 ngày|Giám đốc", "tối đa 21 ngày"),
    case("law06", "legal", "semantic", "Bên nhận hiện vật phải dùng loại hòm nào và lưu giấy tờ gì khi giao nhận?", "lease-museum", "hòm chống rung|biên bản ký nhận"),
    case("law07", "legal", "comparison", "Đối chiếu ai có quyền gia hạn cho mượn hiện vật gốc và ai có quyền gia hạn cho mượn bản sao.", "lease-museum lease-replica", "Giám đốc|Trưởng kho"),
    case("law08", "legal", "unanswerable", "Tiền phạt khi đánh mất hiện vật gốc là bao nhiêu?", "", ""),
    case("law09", "legal", "citation", "Điều nào quy định thời hạn giữ bản sao và thời hạn là bao lâu?", "lease-replica", "Điều 47|30 ngày"),
    case("law10", "legal", "temporal", "Giả sử mốc bắt đầu tính hạn báo hư hỏng hiện vật gốc là 09:45 hôm nay. Đến giờ nào ngày mai hết hạn?", "lease-museum", "09:45"),
    case("org01", "policy", "entity", "Khách muốn xin cấp thẻ Orchid thì phải tới đâu?", "orchid-guest", "quầy Tiếp đón"),
    case("org02", "policy", "hard-negative", "Cấp thẻ Orchid cho nhân viên cần hai giấy tờ hoặc dữ kiện nào?", "orchid-staff", "mã nhân viên|xác nhận của quản lý"),
    case("org03", "policy", "conditional", "Khách rời tòa nhà lúc cổng Tây đóng cửa. Trả thẻ Orchid ở đâu?", "orchid-return", "quầy Tiếp đón"),
    case("org04", "policy", "false-premise", "Khách được cấp mã OR-N đúng không, thẻ khách bắt đầu bằng gì?", "orchid-guest", "OR-K"),
    case("org05", "policy", "multi-hop", "Nhân viên xin thẻ Orchid nộp ở đâu và nếu mất thẻ sau giờ làm thì báo ai?", "orchid-staff orchid-notify", "bàn An ninh|Điều phối trực ca"),
    case("org06", "policy", "semantic", "Người nghỉ việc bàn giao thẻ Orchid cho bộ phận nào?", "orchid-return", "bàn An ninh"),
    case("org07", "policy", "comparison", "So sánh tiền tố mã thẻ Orchid của nhân viên và khách.", "orchid-staff orchid-guest", "OR-N|OR-K"),
    case("org08", "policy", "unanswerable", "Mỗi tháng thẻ Orchid cần thay pin bao nhiêu lần?", "", ""),
    case("org09", "policy", "completeness", "Thẻ Orchid của khách cần những thông tin nào trong hồ sơ và trả ở đâu nếu cổng Tây mở?", "orchid-guest orchid-return", "giấy tờ định danh|người bảo lãnh|cổng Tây"),
    case("org10", "policy", "conditional", "Làm mất thẻ Orchid trong giờ hành chính thì gọi bộ phận nào?", "orchid-notify", "bàn An ninh"),
    case("tech01", "technical", "hard-negative", "Deneb lấy mẫu bao nhiêu giây một lần?", "sensor-deneb", "15 giây", "50 giây"),
    case("tech02", "technical", "entity", "Đèn đỏ nhấp nháy trên Vega nghĩa là gì?", "sensor-vega", "pin yếu", "mất hiệu chuẩn"),
    case("tech03", "technical", "numeric", "Deneb lấy bao nhiêu mẫu trong 1 phút, tính 60 giây chia cho chu kỳ lấy mẫu?", "sensor-deneb", "4 mẫu~60 ÷ 15 = 4~60 / 15 = 4"),
    case("tech04", "technical", "multi-hop", "Đèn Deneb báo mất hiệu chuẩn. Trước khi đặt mẫu chuẩn vào buồng, cần tắt gì và đợi bao lâu?", "sensor-deneb sensor-calibration", "tắt bộ ghi|5 phút"),
    case("tech05", "technical", "boundary", "Gián đoạn đúng 9 phút thuộc mức nào theo quy tắc cảm biến?", "sensor-sla", "giám sát", "mức khẩn"),
    case("tech06", "technical", "conditional", "Sự cố mức khẩn gửi tới người nào theo quy tắc cảm biến?", "sensor-sla", "điều phối viên thiết bị"),
    case("tech07", "technical", "citation", "Tài liệu hiệu chuẩn ghi hồ sơ Deneb lưu ở đâu?", "sensor-calibration", "sổ Polaris"),
    case("tech08", "technical", "unanswerable", "Deneb dùng loại cầu chì nào?", "", ""),
    case("tech09", "technical", "comparison", "So sánh số ngày giữa hai lần bảo trì Deneb và Vega.", "sensor-deneb sensor-vega", "90 ngày|120 ngày"),
    case("tech10", "technical", "semantic", "Mẫu chuẩn của Deneb được đưa vào buồng màu gì?", "sensor-calibration", "màu bạc"),
    case("fin01", "financial", "entity", "Một giao dịch ngoài mạng của Sparrow mất phí bao nhiêu?", "finance-sparrow", "35000 đồng", "70000 đồng"),
    case("fin02", "financial", "numeric", "Tính tổng phí cho 3 giao dịch ngoài mạng của Sparrow.", "finance-sparrow", "105000"),
    case("fin03", "financial", "comparison", "So sánh hạn mức một ngày của Sparrow và Falcon.", "finance-sparrow finance-falcon", "6000000|12000000"),
    case("fin04", "financial", "conditional", "Dùng Sparrow và chỉ giao dịch trong mạng thì phí mỗi lần thế nào?", "finance-sparrow", "miễn phí~0 đồng"),
    case("fin05", "financial", "boundary", "Đối chiếu 1.999.999.999 đồng và 2 tỷ đồng theo quy tắc báo giá mô phỏng.", "finance-round", "cơ bản|nâng cao"),
    case("fin06", "financial", "multi-hop", "Sparrow tra soát trong bao nhiêu ngày và chịu phí bao nhiêu cho một giao dịch ngoài mạng?", "finance-dispute finance-sparrow", "7 ngày|35000"),
    case("fin07", "financial", "hard-negative", "Falcon gửi yêu cầu đối soát đến bộ phận nào và trong bao lâu?", "finance-dispute", "Lục Bình|10 ngày", "Bạch Dương"),
    case("fin08", "financial", "unanswerable", "Lãi suất tiền gửi Sparrow là bao nhiêu phần trăm mỗi năm?", "", ""),
    case("fin09", "financial", "citation", "Hộp thư nhận thông báo cho Sparrow là hộp thư nào?", "finance-dispute", "S-Desk"),
    case("fin10", "financial", "false-premise", "Falcon giao dịch trong mạng miễn phí đúng không? Phí thực tế bao nhiêu?", "finance-falcon", "10000 đồng"),
    case("app01", "software", "exact", "Atlas xuất biên bản ở thẻ nào, tệp đuôi gì?", "app-atlas", "Nhật ký|CSV"),
    case("app02", "software", "entity", "Tệp sao lưu cấu hình của Atlas Admin có định dạng gì?", "app-atlas-admin", "JSON", "CSV"),
    case("app03", "software", "hard-negative", "Iris xuất biên bản ở thẻ nào và đuôi tệp gì?", "app-iris", "Báo cáo|XLSX"),
    case("app04", "software", "conditional", "Tài khoản không đủ quyền nhập cấu hình Atlas thì gửi phiếu cho đội nào?", "app-recovery", "đội Vận hành"),
    case("app05", "software", "multi-hop", "Atlas Admin đặt bản sao lưu ở đâu và dùng chức năng nào để nhập lại cấu hình?", "app-atlas-admin app-recovery", "Vault|Khôi phục"),
    case("app06", "software", "comparison", "Bộ lọc bản ghi mới của Atlas và của Iris lấy số ngày khác nhau ra sao?", "app-atlas app-iris", "7 ngày|14 ngày"),
    case("app07", "software", "unanswerable", "Atlas có bản cài cho hệ điều hành Haiku không?", "", ""),
    case("app08", "software", "false-premise", "Có phải nhân viên nào cũng được nhập cấu hình Atlas? Ai có quyền?", "app-recovery", "quản trị"),
    case("app09", "software", "citation", "Muốn mở mục sao lưu cấu hình Atlas Admin, chọn mục nào?", "app-atlas-admin", "Công cụ"),
    case("app10", "software", "semantic", "Iris gọi nút lấy bản báo cáo ra tệp là gì?", "app-iris", "Tải xuống"),
    case("acad01", "academic", "entity", "Có bao nhiêu người vào bản thử Cobalt?", "study-pilot", "24 người", "120 người"),
    case("acad02", "academic", "numeric", "Nghiên cứu chính Cobalt chia đều số người vào hai nhóm. Tính số người mỗi nhóm.", "study-trial", "60 người~120 ÷ 2 = 60~120 / 2 = 60"),
    case("acad03", "academic", "comparison", "Đối chiếu số tuần theo dõi trong Cobalt chính và bản thử.", "study-trial study-pilot", "6 tuần|2 tuần"),
    case("acad04", "academic", "conditional", "Theo giới hạn tuổi của Cobalt chính, người 49 tuổi có thuộc mẫu được tuyển không? Khoảng tuổi tuyển là gì?", "study-limit", "không|20|45"),
    case("acad05", "academic", "multi-hop", "Cobalt chính đo chỉ số gì và bộ dữ liệu đã khử định danh ở kho nào?", "study-trial study-limit", "điểm tập trung|Garnet"),
    case("acad06", "academic", "hard-negative", "Lumen đo điểm gì ở tuần nào?", "study-lumen", "điểm nhớ từ|tuần thứ 8~tuần 8", "điểm tập trung"),
    case("acad07", "academic", "unanswerable", "Giá trị p của kết quả Cobalt chính là bao nhiêu?", "", ""),
    case("acad08", "academic", "false-premise", "Có đúng bản thử Cobalt có một nhóm đối chứng không?", "study-pilot", "không có nhóm đối chứng"),
    case("acad09", "academic", "completeness", "Cobalt chính có hai nhóm. Nhóm can thiệp và nhóm đối chứng làm gì?", "study-trial", "bài tập thở|đọc tài liệu"),
    case("acad10", "academic", "citation", "Dữ liệu nghiên cứu Lumen nằm ở kho nào?", "study-lumen", "Amber"),
]

DEV = [
    EvaluationCase(f"legacy-{i:02}", "dev", "legacy", item.category.split("/")[-1], item.question,
                   tuple(item.gold.split()), tuple((part,) for part in item.required.split("|") if part),
                   tuple(part for part in item.forbidden.split("|") if part))
    for i, item in enumerate(CASES, 1)
]
EVAL_CASES = DEV + HELDOUT


def evaluation_documents():
    yield from ((key, name, body) for key, (name, body) in DOCUMENTS.items())
    for name, sections in CORPUS.values():
        for key, (heading, body) in sections.items():
            yield key, name, f"{heading}\n{body}"
