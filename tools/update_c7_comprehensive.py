# -*- coding: utf-8 -*-
"""Script to comprehensively upgrade Section C.7 in Bao_Cao_Tong_The_Mo_Hinh_FatFormer_XLA.docx
Based on in-depth reviewer feedback (7.2 -> 9.5+).
"""
import copy
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT

DOC_PATH = 'docs/bao_cao/overall/final/Bao_Cao_Tong_The_Mo_Hinh_FatFormer_XLA.docx'

def main():
    doc = docx.Document(DOC_PATH)

    # 1. Locate C.7 start and D start
    c7_start = None
    d_start = None
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().startswith('7 Luồng suy luận từ ảnh đến nhãn') and 'Heading 2' in p.style.name:
            c7_start = i
        if p.text.strip().startswith('D Kết quả và đánh giá') and 'Heading 1' in p.style.name:
            d_start = i
            break

    assert c7_start is not None and d_start is not None, "Cannot find C.7 or D section"
    print(f"Removing old C.7 between index {c7_start} and {d_start}")

    # Remove Table 13 (the table in C.7)
    # Let's find table 13 by checking its header text
    c7_table = None
    for tbl in doc.tables:
        if len(tbl.rows) > 0 and 'Chặng suy luận' in tbl.rows[0].cells[0].text:
            c7_table = tbl
            break
    if c7_table is not None:
        c7_table._element.getparent().remove(c7_table._element)
        print("Removed old C.7 table successfully.")

    # Remove paragraphs from c7_start to d_start - 1 (in reverse order)
    for idx in range(d_start - 1, c7_start - 1, -1):
        p_elem = doc.paragraphs[idx]._element
        p_elem.getparent().remove(p_elem)

    # Now paragraph c7_start is paragraph D start
    target_p = doc.paragraphs[c7_start]
    assert target_p.text.strip().startswith('D Kết quả và đánh giá'), "Target paragraph mismatch!"

    # Template border from table 12 for styling
    ref_table = doc.tables[12]
    tblBorders = ref_table._tbl.tblPr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tblBorders')

    def add_p(text='', style='Normal', bold_prefix=''):
        p = target_p.insert_paragraph_before(style=style)
        if bold_prefix:
            r = p.add_run(bold_prefix)
            r.bold = True
        if text:
            p.add_run(text)
        return p

    def add_bullet(bold_prefix, text):
        p = target_p.insert_paragraph_before(style='Normal')
        p.paragraph_format.left_indent = docx.shared.Inches(0.25)
        r_bullet = p.add_run('• ')
        r_bullet.bold = True
        if bold_prefix:
            r_bold = p.add_run(bold_prefix)
            r_bold.bold = True
        if text:
            p.add_run(text)
        return p

    def add_table_data(headers, rows_data):
        tbl = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        if tblBorders is not None:
            tbl._tbl.tblPr.append(copy.deepcopy(tblBorders))
        # Header
        for c_idx, h in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            cell.text = h
            for p in cell.paragraphs:
                for r in p.runs:
                    r.bold = True
        # Rows
        for r_idx, row in enumerate(rows_data):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx + 1, c_idx).text = val
        # Move table before target_p
        target_p._p.addprevious(tbl._tbl)
        return tbl

    # === INSERT C.7 HEADLINE & OVERVIEW ===
    add_p('7 Luồng suy luận từ ảnh đến nhãn', style='Heading 2')
    add_p('Tóm tắt toàn bộ đường đi của một ảnh qua mô hình cuối, từ tệp ảnh thô đến nhãn phân loại Real/Fake, nhằm liên kết và giải thích sự phối hợp chức năng giữa các thành phần kỹ thuật đã trình bày độc lập tại C.1, C.2, C.5 và C.6.', bold_prefix='Ý tưởng. ')
    add_p('Cung cấp một bức tranh toàn cảnh trực quan, giúp người đọc nắm được dữ liệu biến đổi qua từng tầng mạng, phân biệt rõ vai trò của từng khối kiến trúc và hiểu được cơ chế ra quyết định phân loại khi triển khai thực tế.', bold_prefix='Mục tiêu. ')

    add_p('Bản đồ tư duy luồng suy luận:', bold_prefix='Tổng quan quy trình. ')
    add_p('Quá trình suy luận của FatFormer XLA là một chuỗi biến đổi tuyến tính qua 6 chặng liên kết chặt chẽ. Mỗi thành phần đảm nhiệm một vai trò chuyên biệt:')
    add_bullet('Tiền xử lý (C.7.1): ', 'Chuẩn hóa kích thước và giá trị pixel về không gian đầu vào phù hợp cho mạng nơ-ron.')
    add_bullet('Token hóa ảnh (C.7.2): ', 'Chuyển đổi dữ liệu ảnh 2D liên tục thành chuỗi 257 vector đặc trưng (token) cho Transformer.')
    add_bullet('Trích xuất & Bổ sung dấu vết (C.7.3): ', 'Bộ mã hóa CLIP kết hợp 3 adapter FAA khai thác đồng thời ngữ cảnh không gian, vết sai phân vi mô và thông tin tần số đa dải.')
    add_bullet('Căn chỉnh đa phương thức LGA (C.7.4): ', 'Đối chiếu đặc trưng ảnh với biểu diễn ngôn ngữ để tạo hai điểm số log-odds (logits) cho lớp Real và Fake.')
    add_bullet('Hiệu chuẩn & Ra quyết định (C.7.5): ', 'Điều chỉnh độ tự tin bằng Softmax với nhiệt độ T và so sánh xác suất Fake với ngưỡng cố định t.')
    add_bullet('Xuất kết quả & Kiểm chứng (C.7.6): ', 'Trả về nhãn phân loại toàn ảnh, xác suất Fake và bản đồ độ nhạy che ô thực nghiệm.')
    add_p('Lưu ý rằng lúc suy luận, mô hình hoạt động ở chế độ đánh giá (eval), hoàn toàn không sử dụng mô hình giáo viên (teacher), các hàm tổn thất (loss) hay bộ định tuyến suy biến (router). Toàn bộ luồng được thực thi trong một lượt lan truyền xuôi (single-forward pass).')

    # === 7.1 TIỀN XỬ LÝ ===
    add_p('7.1 Tiền xử lý ảnh đầu vào', style='Heading 3')
    add_p('Chuẩn hóa mọi tệp ảnh có định dạng và kích thước bất kỳ về tensor 3 chiều cố định với phân phối số học tương thích với bộ mã hóa CLIP.', bold_prefix='Mục đích. ')
    add_p('Tệp ảnh tĩnh RGB ở các định dạng phổ biến (JPEG, PNG, WebP) với kích thước bất kỳ và dung lượng không vượt quá 32 MiB.', bold_prefix='Dữ liệu vào. ')
    add_p('Quá trình tiền xử lý thực hiện tuần tự qua ba bước:', bold_prefix='Quá trình xử lý. ')
    add_bullet('1. Thay đổi kích thước (Resize): ', 'Cạnh ngắn nhất của ảnh được co hoặc dãn về đúng 224 pixel bằng phép nội suy bicubic, giữ nguyên tỉ lệ khung hình (aspect ratio) ban đầu để hạn chế tối đa sự biến dạng hình học của vật thể trong ảnh.')
    add_bullet('2. Cắt vùng trung tâm (Center Crop): ', 'Trích xuất một khung hình vuông 224×224 pixel nằm chính giữa ảnh. Thao tác này loại bỏ phần rìa của cạnh dài để đảm bảo kích thước đầu vào đồng nhất cho mạng nơ-ron.')
    add_bullet('3. Chuẩn hóa pixel (Normalize): ', 'Chuyển đổi giá trị pixel từ dải nguyên [0, 255] sang số thực [0, 1], sau đó trừ đi giá trị trung bình (mean) và chia cho độ lệch chuẩn (std) theo từng kênh màu độc lập (RGB). Phép tính này đưa phân phối dữ liệu về miền chuẩn hóa của CLIP với mean = (0,4815; 0,4578; 0,4082) và std = (0,2686; 0,2613; 0,2758).')
    add_p('Tensor ảnh đã chuẩn hóa I ∈ ℝ³ˣ²²⁴ˣ²²⁴ (định dạng tensor PyTorch [1, 3, 224, 224] với batch size B = 1).', bold_prefix='Đầu ra. ')
    add_p('Hai điểm kỹ thuật quan trọng cần lưu ý:', bold_prefix='Lưu ý & Giới hạn kỹ thuật. ')
    add_bullet('(1) Giới hạn vùng phân tích: ', 'Mô hình chỉ phân tích vùng cắt vuông 224×224 ở trung tâm. Nếu dấu vết chỉnh sửa hoặc bất thường sinh ảnh nằm ở phần rìa cạnh dài bị cắt bỏ, mô hình sẽ hoàn toàn không nhận được dấu hiệu đó trên toàn ảnh ban đầu.')
    add_bullet('(2) Sai lệch phân phối chuẩn hóa: ', 'Lúc huấn luyện mô hình dùng bộ tham số chuẩn hóa của ImageNet, nhưng công cụ suy luận kế thừa mã nguồn triển khai chuẩn hóa theo CLIP (Bảng 23). Hai bộ tham số khác nhau khiến tensor đầu vào bị dịch chuyển phân phối giá trị. Báo cáo ghi nhận đây là một giới hạn triển khai chưa được đo lường tác động độc lập lên logits hay AUC (D.7).')

    # === 7.2 CHIA ẢNH THÀNH CHUỖI TOKEN ===
    add_p('7.2 Chia ảnh thành chuỗi token', style='Heading 3')
    add_p('Chuyển đổi dữ liệu ảnh từ dạng lưới 2D liên tục sang chuỗi các vector đặc trưng rời rạc (token) để kiến trúc Transformer có thể xử lý quan hệ ngữ cảnh thông qua cơ chế self-attention.', bold_prefix='Mục đích. ')
    add_p('Tensor ảnh đã tiền xử lý I ∈ ℝ³ˣ²²⁴ˣ²²⁴.', bold_prefix='Dữ liệu vào. ')
    add_p('Quá trình token hóa diễn ra qua bốn bước phối hợp:', bold_prefix='Quá trình xử lý. ')
    add_bullet('1. Chia mảnh và chiếu tuyến tính: ', 'Bộ mã hóa ViT-L/14 sử dụng một tầng tích chập Conv2d(3, 1024, kernel_size=14, stride=14). Tầng này đồng thời chia lưới ảnh thành 16×16 = 256 mảnh nhỏ (patch) kích thước 14×14 pixel, và chiếu tuyến tính mỗi patch thành một vector đặc trưng có số chiều d = 1.024.')
    add_bullet('2. Bổ sung token phân loại (CLS token): ', 'Một vector học được có chiều 1.024 (gọi là token CLS) được chèn vào vị trí đầu tiên của chuỗi. Trong khi 256 patch token mang thông tin chi tiết của từng vùng ảnh, token CLS được thiết kế để tương tác với tất cả các patch và tổng hợp thông tin ngữ nghĩa toàn khung hình qua các khối Transformer.')
    add_bullet('3. Nhúng vị trí (Positional Embedding): ', 'Do cơ chế self-attention của Transformer có tính chất bất biến với thứ tự hoán vị, mô hình cộng thêm một vector nhúng vị trí (học sẵn) vào từng token trong chuỗi 257 token nhằm bảo toàn tọa độ không gian tương đối giữa các mảnh ảnh.')
    add_bullet('4. Chuẩn hóa LayerNorm: ', 'Chuỗi token sau khi cộng nhúng vị trí được đưa qua tầng LayerNorm để ổn định phân phối số học trước khi đi vào các khối Transformer.')
    add_p('Chuỗi 257 token, mỗi token có số chiều nhúng 1.024 (tensor PyTorch dạng [257, 1, 1024]). Dữ liệu lúc này không còn là các điểm ảnh RGB mà là các biểu diễn tiềm ẩn trừu tượng trong không gian đặc trưng đa chiều.', bold_prefix='Đầu ra. ')

    # === 7.3 ĐI QUA 24 KHỐI VIT VÀ 3 KHỐI FAA ===
    add_p('7.3 Đi qua 24 khối ViT và 3 khối Forgery-Aware Adapter (FAA)', style='Heading 3')
    add_p('Trích xuất đặc trưng thị giác đa tầng và bổ sung các dấu vết pháp y đặc thù (vết vi sai điểm ảnh và dấu vết tần số) giúp nhận diện ảnh tổng hợp trong điều kiện chất lượng suy biến.', bold_prefix='Mục đích. ')
    add_p('Chuỗi token X ∈ ℝ²⁵⁷ˣ¹ˣ¹⁰²⁴ và tensor ảnh đầu vào đã chuẩn hóa I ∈ ℝ³ˣ²²⁴ˣ²²⁴.', bold_prefix='Dữ liệu vào. ')
    add_p('Cơ chế hoạt động và phối hợp ba nhánh:', bold_prefix='Quá trình xử lý. ')
    add_bullet('Phân định trạng thái đóng băng và huấn luyện: ', 'Toàn bộ trọng số của bộ mã hóa nền CLIP ViT-L/14 được đóng băng hoàn toàn (freeze, không cập nhật gradient). Ba adapter FAA được gắn tại các Transformer block có chỉ số 7, 15 và 23 (đánh số từ 0, tương ứng block thứ 8, 16 và 24 nếu đếm từ 1). Các adapter này cùng tầng chiếu thích nghi có tham số học được. Các bộ lọc vi sai SRM là cố định (không tốn tham số huấn luyện), nhưng các tầng chiếu nén và giải nén phía sau SRM có trọng số học được.')
    add_bullet('Cơ chế phối hợp ba nhánh trong FAA: ', 'Tại mỗi adapter, dữ liệu được phân nhánh xử lý đồng thời theo ba góc độ bổ trợ lẫn nhau:')
    add_p('  (a) Nhánh không gian (Spatial): Đưa chuỗi token qua hai lớp Conv1d (1024 → 64 → 1024) xen giữa là hàm ReLU, nhân hệ số thu nhỏ scale = 0,1 được tích hợp sẵn bên trong nhánh. Nhánh này kế thừa từ FatFormer gốc, giữ nhiệm vụ tinh chỉnh đặc trưng ngữ cảnh không gian giữa các token (xem C.2.1).')
    add_p('  (b) Nhánh vết dư không gian SRM (Spatial Rich Model): Bổ sung dấu vết vi mô mà nhánh Spatial dễ bỏ sót do phép chiếu patch 14×14 đã làm mờ chi tiết. Nhánh nhận trực tiếp tensor ảnh đầu vào I ∈ ℝ³ˣ²²⁴ˣ²²⁴ (đã chuẩn hóa), áp dụng 3 bộ lọc vi sai cố định (bậc 1, Laplacian bậc 2, Square 5×5) trên 3 kênh màu tạo 9 bản đồ vết dư. Các vết dư này phản ánh sự biến thiên điểm ảnh cục bộ (vùng đồng nhất có sai phân nhỏ; vết ghép nối biên hoặc nội suy phóng đại upsampling tạo sai phân dị thường). Chín bản đồ được chiếu qua Conv2d về 64 kênh, gộp qua AdaptiveAvgPool2d về lưới 16×16, chiếu qua Conv2d 1×1 lên 1.024 chiều (256 token) và nhân hệ số 0,1 trước khi cộng vào nhánh không gian (xem C.2.2).')
    add_p('  (c) Nhánh tần số thích ứng (Frequency): Xếp 256 patch token thành lưới 16×16, áp dụng biến đổi sóng con DWT Haar để tách thành 4 dải tần (LL, LH, HL, HH). Mô hình thực hiện self-attention trong dải (intra-band) và giữa các dải (inter-band) rồi hoàn nguyên không gian bằng IDWT. Kết quả được nhân với hệ số học λ và cổng động thích ứng g(X) ∈ [0, 2]. Cổng g(X) tính từ trung bình 257 token qua mạng MLP nhỏ: g(X) = 2·σ(MLP(GAP(X))). Với ảnh nén JPEG nặng (chứa nhiễu khối 8×8), cổng tự động thu hẹp (g < 1) để ngăn nhiễu tràn vào; với ảnh sạch, cổng mở rộng (g ≥ 1) để khai thác trọn vẹn dải tần (xem C.2.3).')

    add_p('Bảng so sánh vai trò ba nhánh trong Forgery-Aware Adapter:')
    add_table_data(
        ['Nhánh', 'Dữ liệu đầu vào', 'Bản chất thông tin khai thác', 'Vai trò đóng góp'],
        [
            ['Spatial (Không gian)', 'Chuỗi 257 token', 'Đặc trưng ngữ cảnh vùng ảnh qua Conv1d', 'Kế thừa FatFormer gốc; duy trì đặc trưng ngữ nghĩa'],
            ['SRM (Vết dư vi sai)', 'Tensor ảnh I (3×224×224)', 'Sai phân vi sai điểm ảnh qua 3 kernel vi sai', 'Bổ sung vết nội suy AI/upsampling mà patch 14×14 bỏ sót'],
            ['Frequency (Tần số)', '256 patch token', 'Dải tần số DWT Haar đa hướng + cổng động g(X)', 'Bắt bất thường tần số cao; đóng bớt cổng khi ảnh nén JPEG']
        ]
    )

    add_p('Theo đúng thứ tự thực thi trong mã nguồn, adapter được tích hợp vào khối Transformer qua công thức residual hai chặng:', bold_prefix='Kết nối Residual trong khối Transformer. ')
    add_p('X_attn = X_in + Attention(LN₁(X_in))')
    add_p('X_out = X_attn + MLP(LN₂(X_attn)) + FAA(X_attn, I)')
    add_p('trong đó FAA(X_attn, I) = A_spatial + 0,1·SRM(I) + λ·g(X_attn)·A_freq, với A_spatial đã chứa sẵn hệ số scale 0,1 bên trong.')

    add_p('Tensor đặc trưng hình ảnh hoàn chỉnh F_img ∈ ℝ²⁵⁷ˣ¹ˣ¹⁰²⁴ sau 24 khối ViT (gồm 1 token CLS và 256 patch token đã được làm giàu thông tin pháp y).', bold_prefix='Đầu ra. ')
    add_p('Tại bước khởi tạo 0, lớp chiếu cuối của SRM có trọng số bằng 0 (nên SRM = 0), cổng g(X) = 2·σ(0) = 1,0 và λ giữ giá trị nạp từ checkpoint tiền huấn luyện. Nhờ vậy, adapter mở rộng bảo toàn tuyệt đối hành vi của FatFormer gốc trước khi bắt đầu tinh chỉnh (C.2.4).', bold_prefix='Lưu ý khởi tạo bảo toàn (Zero-init). ')

    # === 7.4 CĂN CHỈNH NGÔN NGỮ LGA ===
    add_p('7.4 Căn chỉnh ngôn ngữ LGA và tính hai điểm logits', style='Heading 3')
    add_p('Tận dụng không gian đa phương thức (ảnh - chữ) của CLIP để đối chiếu đặc trưng ảnh với biểu diễn ngôn ngữ của hai lớp Real và Fake, tạo ra hai điểm số log-odds (logits) thể hiện mức độ tương đồng.', bold_prefix='Mục đích. ')
    add_p('Đặc trưng ảnh F_img ∈ ℝ²⁵⁷ˣ¹ˣ¹⁰²⁴ gồm token CLS và 256 patch token.', bold_prefix='Dữ liệu vào. ')
    add_p('Cơ chế căn chỉnh ngôn ngữ và tính điểm:', bold_prefix='Quá trình xử lý. ')
    add_p('Logits là hai điểm số thực thô (chưa qua chuẩn hóa xác suất). Logits lớn hơn thể hiện mức độ tương đồng của ảnh với lớp đó cao hơn. LGA tạo ra các vector văn bản thích ứng có điều kiện theo hình ảnh qua hai luồng tính toán song song:')
    add_bullet('Luồng 1 - Toàn cục (tương ứng Eq. 1 trong [1]): ', 'Token CLS đã chuẩn hóa được nhân tích vô hướng (cosine similarity) với vector đặc trưng văn bản, tạo ra 2 điểm số sơ bộ: z_CLS = [z_Real^CLS, z_Fake^CLS]. Luồng này đánh giá thông tin tổng hợp trên toàn khung hình.')
    add_bullet('Luồng 2 - Cục bộ (tương ứng Eq. 9 trong [1]): ', '256 patch token (loại bỏ token CLS) được đưa qua Text-Guided Interactor (cross-attention với vector văn bản), lấy trung bình theo chiều chuỗi, chuẩn hóa và nhân cosine similarity với vector văn bản để tạo ra 2 điểm số bổ sung: z_Patch = [z_Real^Patch, z_Fake^Patch]. Luồng này rà soát bằng chứng vi mô ở từng vùng ảnh.')
    add_p('Hai luồng được cộng trực tiếp theo từng lớp tương ứng để tạo ra hai logits cuối cùng:')
    add_p('z_Real = z_Real^CLS + z_Real^Patch')
    add_p('z_Fake = z_Fake^CLS + z_Fake^Patch')
    add_p('Vector hai điểm số logits [z_Real, z_Fake] ∈ ℝ².', bold_prefix='Đầu ra. ')
    add_p('Sự kết hợp giữa luồng CLS (nhìn bao quát toàn ảnh) và luồng Patch Interactor (quét chi tiết từng vùng) giúp mô hình không bị đánh lừa bởi những bức ảnh nhìn tự nhiên về bố cục tổng thể nhưng chứa các lỗi giả mạo cục bộ.', bold_prefix='Lưu ý kỹ thuật. ')

    # === 7.5 HIỆU CHUẨN NHIỆT ĐỘ VÀ QUYẾT ĐỊNH THEO NGƯỠNG ===
    add_p('7.5 Hiệu chuẩn nhiệt độ và quyết định theo ngưỡng', style='Heading 3')
    add_p('Chuyển đổi hai điểm số logits thô thành xác suất có ý nghĩa xác thực và áp dụng quy tắc ngưỡng để đưa ra nhãn phân loại cuối cùng.', bold_prefix='Mục đích. ')
    add_p('Hai logits z_Real và z_Fake.', bold_prefix='Dữ liệu vào. ')
    add_p('Quá trình hiệu chuẩn và ra quyết định gồm hai bước:', bold_prefix='Quá trình xử lý. ')
    add_bullet('1. Hiệu chuẩn xác suất qua Softmax có nhiệt độ (Temperature Scaling): ', 'Hai logits chưa phải là xác suất. Mô hình chia logits cho tham số nhiệt độ hiệu chuẩn T = 2,7832 (dạng đầy đủ T ≈ 2,7832491398) rồi tính xác suất giả mạo bằng hàm Softmax:')
    add_p('p_Fake = exp(z_Fake / T) / [exp(z_Real / T) + exp(z_Fake / T)]')
    add_p('Vì T > 1, hàm phân phối xác suất được "làm mềm" (softened), giảm thiểu sự tự tin thái quá (overconfidence) của mạng nơ-ron sâu. Cần nhấn mạnh rằng temperature scaling là phép biến đổi đơn điệu trên logits nên bảo toàn nguyên vẹn thứ tự xếp hạng của mô hình trên tập kiểm thử (AUC không thay đổi).')
    add_bullet('2. Quy tắc quyết định nhãn (Decision Rule): ', 'Xác suất p_Fake sau đó được so sánh trực tiếp với ngưỡng quyết định cố định t = 0,7919 (dạng đầy đủ t ≈ 0,7918508649) theo công thức nhị phân:')
    add_p('ŷ = FAKE  khi p_Fake ≥ 0,7919')
    add_p('ŷ = REAL  khi p_Fake < 0,7919')
    add_p('Xác suất dự đoán p_Fake ∈ [0, 1] và nhãn phân loại nhị phân ŷ ∈ {REAL, FAKE}.', bold_prefix='Đầu ra. ')
    add_p('Hai lưu ý quan trọng về ngưỡng quyết định:', bold_prefix='Lưu ý & Giới hạn kỹ thuật. ')
    add_bullet('(1) Bản chất của ngưỡng 0,7919: ', 'Mô hình không dùng ngưỡng mặc định 0,5 (50%). Ngưỡng 0,7919 được lựa chọn dựa trên tiêu chuẩn thực nghiệm nhằm khống chế tỉ lệ báo nhầm ảnh thật FPR = FP / (FP + TN) ≤ 5% trên tập hiệu chuẩn gồm 200 ảnh Real (CFE). Ngưỡng cao thể hiện chiến lược bảo thủ: mô hình chỉ kết luận ảnh giả khi xác suất vượt trội để hạn chế báo oan ảnh thật.')
    add_bullet('(2) Giới hạn ngoại suy: ', 'Việc đạt FPR ≤ 5% trên tập hiệu chuẩn không đảm bảo FPR dưới 5% khi chuyển sang các miền dữ liệu khác. Thực nghiệm ở D.4 cho thấy trên nhóm 18 tập dữ liệu độc lập, FPR tăng lên 9,59% với ảnh sạch và 14,55% với ảnh nén JPEG Q30.')

    # === 7.6 ĐẦU RA MÔ HÌNH, KIỂM CHUẨN VÀ VÍ DỤ MINH HỌA ===
    add_p('7.6 Đầu ra mô hình, kiểm chuẩn và ví dụ minh họa', style='Heading 3')
    add_p('Cung cấp kết quả trực quan cho người sử dụng qua giao diện demo và kiểm chứng tính toàn vẹn của pipeline thực thi.', bold_prefix='Mục đích. ')
    add_p('Thông tin trả về cho người dùng gồm:', bold_prefix='Thành phẩm đầu ra. ')
    add_bullet('Nhãn phân loại và điểm xác suất: ', 'Nhãn ŷ (REAL hoặc FAKE) và điểm xác suất p_Fake (hiển thị dưới dạng %).')
    add_bullet('Phân tích độ nhạy che ô thực nghiệm (Occlusion Sensitivity 4×4): ', 'Mô hình chia vùng crop 224×224 thành 16 ô vuông (56×56 pixel). Lần lượt che từng ô bằng giá trị màu trung bình của CLIP và chạy lại mô hình để đo mức sụt giảm của p_Fake (Δp_Fake). Ô nào có Δp_Fake dương càng lớn thì sự hiện diện của vùng đó càng đóng góp nhiều vào dự đoán FAKE. Cần lưu ý: Đây là phép đo độ nhạy thực nghiệm với phép che, không phải mặt nạ phân đoạn vùng giả mạo (tampering segmentation) và không khẳng định chi tiết trong ô đã bị chỉnh sửa.')

    add_p('Ví dụ minh họa xuyên suốt luồng tính toán của một ảnh giả định:', bold_prefix='Ví dụ minh họa luồng tính toán. ')
    add_table_data(
        ['Chặng xử lý', 'Giá trị minh họa', 'Ý nghĩa'],
        [
            ['1. Ảnh đầu vào', 'File JPEG kích thước 1920×1080', 'Ảnh chụp/sinh có độ phân giải gốc cao'],
            ['2. Tiền xử lý', 'Tensor I kích thước 3×224×224', 'Resize bicubic cạnh ngắn, Center Crop, chuẩn hóa CLIP'],
            ['3. Chuỗi token ViT', '257 token, mỗi token 1.024 chiều', '1 CLS token + 256 patch token 14×14'],
            ['4. Sau 3 FAA & LGA', 'z_Real = 1,42 ; z_Fake = 4,86', 'Hai điểm logits chưa chuẩn hóa'],
            ['5. Hiệu chuẩn T = 2,7832', 'z_Real/T = 0,510 ; z_Fake/T = 1,746', 'Làm mềm phân phối, giảm overconfidence'],
            ['6. Tính Softmax', 'p_Fake = exp(1,746) / [exp(0,510) + exp(1,746)] = 77,49%', 'Xác suất Fake đạt 77,49%'],
            ['7. So ngưỡng t = 0,7919', '77,49% < 79,19% → Kết luận: REAL', 'Dù p_Fake > 50%, mô hình vẫn trả nhãn REAL vì chưa đủ vượt ngưỡng']
        ]
    )
    add_p('Ví dụ trên làm rõ lý do tại sao ngưỡng cao 0,7919 giúp bảo vệ ảnh thật: dù mô hình nghiêng về phía Fake (77,49%), nó vẫn từ chối kết luận giả mạo khi độ tin cậy chưa vượt qua ngưỡng khắt khe 79,19%.')

    add_p('Bảng tổng hợp các chặng dữ liệu trong luồng suy luận:', bold_prefix='Đầu ra và kiểm chứng. ')
    add_table_data(
        ['Chặng suy luận', 'Dạng dữ liệu & Kích thước', 'Thành phần xử lý', 'Mục chi tiết'],
        [
            ['Ảnh đầu vào', 'Bất kỳ (JPEG, PNG, WebP)', 'Đọc file PIL và kiểm tra định dạng an toàn', 'C.1'],
            ['Sau tiền xử lý', '3 × 224 × 224', 'Resize bicubic, CenterCrop, Normalize (CLIP)', 'C.1'],
            ['Chuỗi token ViT', '257 × 1.024 (1 CLS + 256 patch)', 'Conv2d 14×14, Positional Embedding, LayerNorm', 'C.2.1'],
            ['Vết dư SRM', '9 kênh → 256 token × 1.024', '3 kernel vi sai cố định, Conv2d, Pool 16×16', 'C.2.2'],
            ['Sau 3 FAA', '257 × 1.024', 'Spatial (scale 0,1) + SRM (0,1) + Freq (λ×g)', 'C.2'],
            ['Đầu ra LGA', '2 logits (z_Real, z_Fake)', 'Eq. 1 & Eq. 9 trong [1] (CLS + Patch Interactor)', 'C.2.5'],
            ['Sau hiệu chuẩn', '1 xác suất p_Fake ∈ [0, 1]', 'Softmax với nhiệt độ T = 2,7832', 'C.5'],
            ['Kết luận nhãn', 'Nhãn REAL hoặc FAKE', 'So sánh nhị phân với ngưỡng t = 0,7919', 'C.5 & C.6']
        ]
    )

    add_p('Kiểm chứng độc lập trên 40 lượt đối chiếu của 20 ảnh kiểm chuẩn xác nhận tính nhất quán 100% giữa pipeline demo và hàm suy luận chuẩn (lưu ý: 100% ở đây là độ trùng khớp hoàn toàn giữa hai quy trình thực thi, không phải độ chính xác phân loại của mô hình).')

    add_p('Ba kết luận kỹ thuật cốt lõi cần ghi nhớ:', bold_prefix='Lưu ý kỹ thuật tổng kết. ')
    add_bullet('(1) Phân loại toàn ảnh: ', 'Mô hình chỉ đưa ra nhãn cho toàn khung hình cắt giữa 224×224, không định vị vùng giả mạo chi tiết.')
    add_bullet('(2) Tỉ lệ báo nhầm thực tế: ', 'Trên 18 tập dữ liệu độc lập, FPR thực tế là 9,59% với ảnh sạch và 14,55% với ảnh nén JPEG Q30, đều cao hơn mục tiêu 5% trên tập hiệu chuẩn (D.4).')
    add_bullet('(3) Bản chất Zero-init: ', 'Lúc khởi tạo, các mô-đun mới không làm đổi đầu ra tham chiếu (đã kiểm tra số học với dung sai 10⁻⁵ trên các mẫu thử, C.2.4); sau khi huấn luyện, mô hình đã hình thành không gian đặc trưng riêng khác biệt với bản gốc.')

    # Blank spacing paragraph before Section D
    add_p('')

    doc.save(DOC_PATH)
    print("Successfully upgraded Section C.7 in", DOC_PATH)

if __name__ == '__main__':
    main()
