"""
build_slide_v2.py
Tạo FatFormer_XLA_v2.pptx (29 slide, 6 khối) theo hệ thống thiết kế trực quan của PDF mẫu:
- Cover (Slide 1) & Closing (Slide 29): Dark Navy (#0D1829), chữ trắng, eyebrow Teal, thanh nhấn cam.
- Content (Slides 2–28): Nền sáng (#F8FAFC), eyebrow Teal viết hoa, thẻ bo góc viền mảnh,
  hộp công thức, sơ đồ khối vector, thanh tiến trình ngang, bảng header Navy đậm, font Segoe UI.
- Giữ lại 6 hình minh họa từ bản PPTX gốc và đối chiếu 100% số liệu với báo cáo .docx.
"""

import io
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# ─── Bảng màu đồng bộ theo PDF mẫu ───────────────────────────────────────────
C_NAVY         = RGBColor(0x0D, 0x18, 0x29)  # Nền Cover/Closing & Header bảng
C_NAVY_CARD    = RGBColor(0x16, 0x24, 0x38)  # Card tối trên nền Navy
C_NAVY_BORDER  = RGBColor(0x2B, 0x3D, 0x55)  # Viền card tối / hairline tối
C_BG           = RGBColor(0xF8, 0xFA, 0xFC)  # Nền slide nội dung
C_WHITE        = RGBColor(0xFF, 0xFF, 0xFF)  # Nền card trắng
C_SLATE        = RGBColor(0xF1, 0xF5, 0xF9)  # Hộp công thức / callout xám nhạt
C_BORDER       = RGBColor(0xD8, 0xE1, 0xEB)  # Viền card mảnh
C_DARK         = RGBColor(0x0F, 0x17, 0x2A)  # Tiêu đề chính / chữ đậm
C_BODY         = RGBColor(0x33, 0x41, 0x55)  # Nội dung văn bản
C_MUTED        = RGBColor(0x64, 0x74, 0x8B)  # Chú thích / chân trang
C_TEAL         = RGBColor(0x0D, 0x94, 0x88)  # Accent xanh Teal
C_TEAL_LIGHT   = RGBColor(0x2D, 0xD4, 0xBF)  # Teal sáng trên nền tối
C_MINT_BG      = RGBColor(0xEC, 0xFD, 0xF8)  # Nền thẻ nổi bật XLA / thành công
C_MINT_BORDER  = RGBColor(0x14, 0xB8, 0xA6)  # Viền thẻ nổi bật
C_ORANGE       = RGBColor(0xD9, 0x77, 0x06)  # Accent cam / Q30 / cảnh báo
C_ORANGE_BAR   = RGBColor(0xE0, 0x7A, 0x2B)  # Thanh nhấn cam ở Cover
C_AMBER_BG     = RGBColor(0xFF, 0xFB, 0xEB)  # Nền thẻ cảnh báo / giới hạn
C_AMBER_BORDER = RGBColor(0xF5, 0x9E, 0x0B)  # Viền thẻ cảnh báo
C_TRACK        = RGBColor(0xE2, 0xE8, 0xF0)  # Track thanh tiến trình

FONT_MAIN = "Segoe UI"

SRC_PATH = r"docs\bao_cao\overall\final\slide\FatFormer_XLA_Thuyet_Trinh_Du_An.pptx"
OUT_PATH = r"docs\bao_cao\overall\final\slide\FatFormer_XLA_v2.pptx"


# ─── Low-level XML & Styling Helpers ──────────────────────────────────────────
def set_slide_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _set_letter_spacing(run, spc_hundredths=80):
    rPr = run._r.get_or_add_rPr()
    rPr.set("spc", str(spc_hundredths))


def _set_border_zero_shadow(shape, border_color=None, border_pt=1.0):
    shape.shadow.inherit = False
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()


def add_rounded_box(slide, left, top, width, height,
                    fill_color=C_WHITE, border_color=C_BORDER,
                    border_pt=1.0, corner_radius_in=0.10, name="card-box"):
    """Vẽ hình chữ nhật bo góc chuẩn PDF, không đổ bóng thô."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.name = name
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    _set_border_zero_shadow(shape, border_color, border_pt)
    min_side = min(width, height)
    if min_side > 0:
        adj = min(0.25, max(0.02, Inches(corner_radius_in) / min_side))
        shape.adjustments[0] = adj
    # Clear default shape text padding
    tf = shape.text_frame
    tf.word_wrap = True
    return shape


def add_divider(slide, left, top, length, vertical=True, color=C_BORDER, pt=1.0):
    """Vẽ đường kẻ chia cột / phân tách nội dung."""
    w = Pt(pt) if vertical else length
    h = length if vertical else Pt(pt)
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, w, h)
    shape.name = "divider"
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_text(slide, text, left, top, width, height,
             size=Pt(14), bold=False, color=C_BODY,
             align=PP_ALIGN.LEFT, name=None, italic=False,
             space_after=Pt(4), anchor=MSO_ANCHOR.TOP, tracking=None,
             line_spacing=1.15):
    """Thêm textbox sạch với font Segoe UI (gán defRPr & lnSpc tường minh để không bị đè dòng)."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    if name:
        txBox.name = name
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = Pt(2)
    tf.margin_right = Pt(2)
    tf.margin_top = Pt(1)
    tf.margin_bottom = Pt(1)

    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.line_spacing = line_spacing
        para.space_before = Pt(0)
        para.space_after = space_after
        para.font.name = FONT_MAIN
        para.font.size = size
        para.font.bold = bold
        run = para.add_run()
        run.text = line
        run.font.name = FONT_MAIN
        run.font.size = size
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
        if tracking is not None:
            _set_letter_spacing(run, tracking)
    return txBox


def add_multi_para(slide, paras, left, top, width, height,
                   align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None,
                   line_spacing=1.15):
    """Gộp nhiều đoạn định dạng khác nhau vào cùng 1 text_frame; gán defRPr theo cỡ từng đoạn."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    if name:
        txBox.name = name
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = Pt(2)
    tf.margin_right = Pt(2)
    tf.margin_top = Pt(1)
    tf.margin_bottom = Pt(1)

    for i, item in enumerate(paras):
        txt, sz, is_bold, col, sp_after, p_align, trk = item[:7]
        sp_before = item[7] if len(item) > 7 else Pt(0)
        ls = item[8] if len(item) > 8 else line_spacing
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = p_align if p_align is not None else align
        para.line_spacing = ls
        para.space_before = sp_before
        para.space_after = sp_after
        para.font.name = FONT_MAIN
        para.font.size = sz
        para.font.bold = is_bold
        run = para.add_run()
        run.text = txt
        run.font.name = FONT_MAIN
        run.font.size = sz
        run.font.bold = is_bold
        run.font.color.rgb = col
        if trk is not None:
            _set_letter_spacing(run, trk)
    return txBox


def add_rich_bullets(slide, items, left, top, width, height,
                     size=Pt(14.5), color=C_BODY, lead_color=C_DARK,
                     space_after=Pt(8), bullet="• "):
    """Thêm danh sách bullet có phần đầu in đậm ('Tiêu đề: Nội dung')."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    txBox.name = "bullet-list"
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = Pt(2)
    tf.margin_right = Pt(2)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)

    for i, item in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.line_spacing = 1.15
        para.space_before = Pt(0)
        para.space_after = space_after
        para.font.name = FONT_MAIN
        para.font.size = size
        if isinstance(item, tuple):
            lead, body = item
            r0 = para.add_run()
            r0.text = bullet + lead + " "
            r0.font.name = FONT_MAIN
            r0.font.size = size
            r0.font.bold = True
            r0.font.color.rgb = lead_color
            r1 = para.add_run()
            r1.text = body
            r1.font.name = FONT_MAIN
            r1.font.size = size
            r1.font.bold = False
            r1.font.color.rgb = color
        else:
            r = para.add_run()
            r.text = bullet + item
            r.font.name = FONT_MAIN
            r.font.size = size
            r.font.color.rgb = color
    return txBox


def add_rich_paragraph(slide, segments, left, top, width, height,
                       size=Pt(13.5), align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
                       name="rich-text"):
    """Thêm 1 đoạn văn gồm nhiều cặp (text, bold, color)."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    txBox.name = name
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    para = tf.paragraphs[0]
    para.alignment = align
    para.line_spacing = 1.15
    para.font.name = FONT_MAIN
    para.font.size = size
    for idx, seg in enumerate(segments):
        if len(seg) == 2:
            txt, col = seg
            is_bold = (idx == 0)
        else:
            txt, is_bold, col = seg
        r = para.add_run()
        r.text = txt
        r.font.name = FONT_MAIN
        r.font.size = size
        r.font.bold = is_bold
        r.font.color.rgb = col
    return txBox


def add_header(slide, eyebrow, title, source_text, slide_num):
    """Header & Footer chuẩn PDF cho các slide nội dung (2–28). Gộp eyebrow + title vào 1 text_frame."""
    set_slide_bg(slide, C_BG)
    add_multi_para(slide, [
        (eyebrow.upper(), Pt(10.5), True, C_TEAL, Pt(10), PP_ALIGN.LEFT, 90, Pt(0), 1.20),
        (title, Pt(24.5), True, C_DARK, Pt(0), PP_ALIGN.LEFT, None, Pt(3), 1.15),
    ], left=Inches(0.67), top=Inches(0.28), width=Inches(12.0), height=Inches(0.98),
       anchor=MSO_ANCHOR.TOP, name="slide-header")
    # Footer mờ gọn
    add_text(slide, source_text,
             left=Inches(0.67), top=Inches(7.08), width=Inches(11.3), height=Inches(0.26),
             size=Pt(10.5), color=C_MUTED, name="source-caption")
    add_text(slide, str(slide_num).zfill(2),
             left=Inches(12.15), top=Inches(7.06), width=Inches(0.52), height=Inches(0.28),
             size=Pt(12), bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT, name="slide-number")


def add_callout(slide, segments, left, top, width, height,
                variant="slate", size=Pt(13.5), align=PP_ALIGN.LEFT):
    """Hộp callout bo góc giống PDF trang 4, 9, 14, 16."""
    styles = {
        "slate": (C_SLATE, C_BORDER),
        "mint":  (C_MINT_BG, C_MINT_BORDER),
        "amber": (C_AMBER_BG, C_AMBER_BORDER),
        "white": (C_WHITE, C_BORDER),
    }
    fill_c, bord_c = styles[variant]
    add_rounded_box(slide, left, top, width, height,
                    fill_color=fill_c, border_color=bord_c, border_pt=1.0,
                    corner_radius_in=0.10, name="callout-bg")
    pad = Inches(0.18)
    add_rich_paragraph(slide, segments,
                       left=left + pad, top=top + Inches(0.04),
                       width=width - 2 * pad, height=height - Inches(0.08),
                       size=size, align=align, anchor=MSO_ANCHOR.MIDDLE, name="callout-text")


def add_formula_pill(slide, formula, left, top, width, height,
                     variant="slate", size=Pt(17), color=C_DARK):
    """Hộp công thức bo góc căn giữa."""
    fill_c = C_AMBER_BG if variant == "amber" else C_SLATE
    bord_c = C_AMBER_BORDER if variant == "amber" else C_BORDER
    add_rounded_box(slide, left, top, width, height,
                    fill_color=fill_c, border_color=bord_c, border_pt=1.0,
                    corner_radius_in=0.08, name="formula-bg")
    add_text(slide, formula,
             left=left + Inches(0.12), top=top, width=width - Inches(0.24), height=height,
             size=size, bold=True, color=color, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0), name="formula-text")


def _style_cell_borders(cell, bottom_hex="E2E8F0"):
    """Chỉ kẻ nét ngang mảnh dưới mỗi dòng, bỏ kẻ dọc thô như PDF."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
    for tag in ("a:lnL", "a:lnR", "a:lnT"):
        ln = etree.SubElement(tcPr, qn(tag))
        ln.set("w", "0")
        etree.SubElement(ln, qn("a:noFill"))
    lnB = etree.SubElement(tcPr, qn("a:lnB"))
    lnB.set("w", "12700")  # 1 pt
    sf = etree.SubElement(lnB, qn("a:solidFill"))
    clr = etree.SubElement(sf, qn("a:srgbClr"))
    clr.set("val", bottom_hex)


def _set_cell_bg(cell, rgb_color):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("a:solidFill")):
        tcPr.remove(old)
    solidFill = etree.SubElement(tcPr, qn("a:solidFill"))
    srgbClr = etree.SubElement(solidFill, qn("a:srgbClr"))
    srgbClr.set("val", "%02X%02X%02X" % (rgb_color[0], rgb_color[1], rgb_color[2]))


def add_styled_table(slide, rows, left, top, width, height,
                     col_ratios=None, font_size=Pt(13), first_col_left=True,
                     center_cols=None):
    """Bảng chuẩn PDF: Header Navy #0D1829 chữ trắng, nền trắng sạch, đường kẻ ngang mảnh."""
    n_rows = len(rows)
    n_cols = len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    shape.name = "styled-table"
    tbl = shape.table
    # Disable built-in ugly PowerPoint banded style
    tblPr = tbl._tbl.tblPr
    for attr in ("bandRow", "firstRow", "bandCol", "lastCol"):
        tblPr.set(attr, "0")

    if col_ratios:
        total = sum(col_ratios)
        for i, ratio in enumerate(col_ratios):
            tbl.columns[i].width = int(width * ratio / total)
    else:
        col_w = int(width // n_cols)
        for i in range(n_cols):
            tbl.columns[i].width = col_w

    for r_idx, row in enumerate(rows):
        for c_idx, cell_text in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.12)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.05)
            cell.text = cell_text

            para = cell.text_frame.paragraphs[0]
            if center_cols and c_idx in center_cols:
                para.alignment = PP_ALIGN.CENTER
            elif first_col_left and c_idx == 0:
                para.alignment = PP_ALIGN.LEFT
            elif r_idx == 0:
                para.alignment = PP_ALIGN.LEFT
            else:
                para.alignment = PP_ALIGN.CENTER

            run = para.runs[0] if para.runs else para.add_run()
            para.line_spacing = 1.15
            para.font.name = FONT_MAIN
            para.font.size = font_size
            run.font.name = FONT_MAIN
            run.font.size = font_size

            if r_idx == 0:
                run.font.bold = True
                run.font.color.rgb = C_WHITE
                _set_cell_bg(cell, C_NAVY)
                _style_cell_borders(cell, bottom_hex="0D1829")
            else:
                _set_cell_bg(cell, C_WHITE)
                _style_cell_borders(cell, bottom_hex="E2E8F0")
                # Semantic styling
                txt_l = cell_text.strip()
                if txt_l.startswith(("✅", "Đạt")) or "(Đạt)" in txt_l or "+37,55" in txt_l or "+3,33" in txt_l or "−3,26" in txt_l:
                    run.font.bold = True
                    run.font.color.rgb = C_TEAL
                elif txt_l.startswith(("❌", "⚠️", "Chưa đạt", "Không đạt")):
                    run.font.bold = True
                    run.font.color.rgb = C_ORANGE
                elif c_idx == 0:
                    run.font.bold = True
                    run.font.color.rgb = C_DARK
                else:
                    run.font.color.rgb = C_BODY
    return tbl


def add_progress_row(slide, label, pct, right_text, left, top, width,
                     bar_color=C_TEAL, label_w=Inches(1.25), val_w=Inches(0.95)):
    """Thanh tiến trình ngang giống PDF trang 14."""
    row_h = Inches(0.32)
    add_text(slide, label, left=left, top=top, width=label_w, height=row_h,
             size=Pt(12.5), bold=True, color=bar_color, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))
    track_l = left + label_w + Inches(0.08)
    track_w = width - label_w - val_w - Inches(0.16)
    track_h = Inches(0.22)
    track_t = top + Inches(0.05)
    add_rounded_box(slide, track_l, track_t, track_w, track_h,
                    fill_color=C_TRACK, border_color=None, corner_radius_in=0.05, name="bar-track")
    fill_w = max(Inches(0.2), int(track_w * max(0.0, min(1.0, pct / 100.0))))
    add_rounded_box(slide, track_l, track_t, fill_w, track_h,
                    fill_color=bar_color, border_color=None, corner_radius_in=0.05, name="bar-fill")
    add_text(slide, right_text, left=left + width - val_w, top=top, width=val_w, height=row_h,
             size=Pt(13.5), bold=True, color=C_DARK, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))


def add_image_card(slide, blob, left, top, width, height, caption=None,
                   pad=Inches(0.12), bg=C_WHITE, border=C_BORDER):
    """Đặt ảnh gốc trong khung card bo góc sạch sẽ."""
    add_rounded_box(slide, left, top, width, height,
                    fill_color=bg, border_color=border, corner_radius_in=0.10, name="img-card")
    if blob is None:
        return
    cap_h = Inches(0.42) if caption else Inches(0)
    avail_w = width - 2 * pad
    avail_h = height - 2 * pad - cap_h
    # Fit image preserving aspect ratio using PIL
    from PIL import Image
    im = Image.open(io.BytesIO(blob))
    iw, ih = im.size
    ratio = min(avail_w / iw, avail_h / ih)
    draw_w = int(iw * ratio)
    draw_h = int(ih * ratio)
    img_l = left + int((width - draw_w) / 2)
    img_t = top + pad + int((avail_h - draw_h) / 2)
    slide.shapes.add_picture(io.BytesIO(blob), img_l, img_t, width=draw_w, height=draw_h)
    if caption:
        add_text(slide, caption,
                 left=left + pad, top=top + height - cap_h - Inches(0.04),
                 width=width - 2 * pad, height=cap_h,
                 size=Pt(11), color=C_MUTED, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0), name="img-caption")


# ─── Trích xuất 6 hình minh họa từ PPTX gốc ──────────────────────────────────
prs_orig = Presentation(SRC_PATH)
orig_imgs = {}
for idx in [0, 1, 2, 4, 7, 19]:
    pics = [s for s in prs_orig.slides[idx].shapes if s.shape_type == MSO_SHAPE_TYPE.PICTURE]
    if pics:
        orig_imgs[idx] = pics[0].image.blob

prs = Presentation(SRC_PATH)
# Reset Slide Master otherStyle defaults so 18pt master defRPr never overrides/distorts textbox line height
for master in prs.slide_masters:
    other_style = master.element.find(".//" + qn("p:otherStyle"))
    if other_style is not None:
        for lvl in other_style:
            def_rpr = lvl.find(qn("a:defRPr"))
            if def_rpr is not None:
                def_rpr.set("sz", "100")
            ln_spc = lvl.find(qn("a:lnSpc"))
            if ln_spc is None:
                ln_spc = etree.Element(qn("a:lnSpc"))
                lvl.insert(0, ln_spc)
                spc_pct = etree.SubElement(ln_spc, qn("a:spcPct"))
            else:
                spc_pct = ln_spc.find(qn("a:spcPct")) or etree.SubElement(ln_spc, qn("a:spcPct"))
            spc_pct.set("val", "100000")

for i in range(len(prs.slides) - 1, -1, -1):
    rId = prs.slides._sldIdLst[i].attrib.get(
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    )
    prs.part.drop_rel(rId)
    del prs.slides._sldIdLst[i]

layout = prs.slide_layouts[5]


# ═══════════════════════════════════════════════════════════════════════════════
# KHỐI 1: GIỚI THIỆU (Slides 1–4)
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Slide 1: Cover Dark Navy (PDF Page 1 style + Ảnh mẫu) ───────────────────
sl = prs.slides.add_slide(layout)
set_slide_bg(sl, C_NAVY)

add_multi_para(sl, [
    ("BÁO CÁO TỔNG THỂ MÔ HÌNH  ·  DỰ ÁN FATFORMER XLA", Pt(11.5), True, C_TEAL_LIGHT, Pt(12), PP_ALIGN.LEFT, 100, Pt(0), 1.20),
    ("FATFORMER XLA", Pt(48), True, C_WHITE, Pt(14), PP_ALIGN.LEFT, None, Pt(16), 1.15),
    ("Phát hiện ảnh do AI sinh ra trước suy biến chất lượng:\nNền tảng FatFormer, mở rộng XLA, luồng suy luận và kiểm chuẩn thực nghiệm",
     Pt(16.5), False, RGBColor(0xCB, 0xD5, 0xE1), Pt(0), PP_ALIGN.LEFT, None, Pt(0), 1.20),
], left=Inches(0.75), top=Inches(1.00), width=Inches(7.3), height=Inches(2.90),
   anchor=MSO_ANCHOR.TOP, name="cover-hero")

# Thanh nhấn cam ngắn giống PDF trang 1
add_divider(sl, Inches(0.75), Inches(4.08), Inches(0.85), vertical=False, color=C_ORANGE_BAR, pt=3.0)

# 3 cột chân trang chia vạch dọc
cover_cols = [
    ("KẾ THỪA NỀN TẢNG", "CLIP ViT-L/14 · FAA · LGA"),
    ("KIẾN TRÚC BỔ SUNG (C.2)", "Vết dư SRM · Gating động · Zero-Init"),
    ("ĐÁNH GIÁ & ĐÓNG GÓI", "Data v2 · CFE · 18 tập · Master Audit"),
]
for i, (k, v) in enumerate(cover_cols):
    cx = Inches(0.75 + i * 2.55)
    add_multi_para(sl, [
        (k, Pt(9.5), True, C_MUTED, Pt(5), PP_ALIGN.LEFT, 60),
        (v, Pt(12.5), True, C_WHITE, Pt(0), PP_ALIGN.LEFT, None),
    ], left=cx, top=Inches(4.50), width=Inches(2.4), height=Inches(1.0), anchor=MSO_ANCHOR.TOP)
    if i < 2:
        add_divider(sl, cx + Inches(2.45), Inches(4.55), Inches(0.80),
                    vertical=True, color=C_NAVY_BORDER, pt=1.0)

# Card ảnh mẫu bên phải trên nền tối
add_image_card(sl, orig_imgs.get(0), left=Inches(8.45), top=Inches(1.15),
               width=Inches(4.2), height=Inches(4.75),
               caption="Ảnh minh họa từ bộ mẫu dự án (nhãn nguồn FAKE)",
               bg=C_NAVY_CARD, border=C_NAVY_BORDER)
add_text(sl, "Nhóm 12 · Học viện Công nghệ Bưu chính Viễn thông · Môn Xử lý ảnh",
         left=Inches(0.75), top=Inches(6.85), width=Inches(11.8), height=Inches(0.32),
         size=Pt(11), color=C_MUTED)


# ─── Slide 2: Bài toán & Phân định rõ (PDF Page 2 style + Ảnh REAL) ──────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN A · BỐI CẢNH, BÀI TOÁN & PHẠM VI NGHIÊN CỨU",
           "Phát hiện ảnh tổng hợp dưới suy biến chất lượng",
           "Nguồn: Báo cáo tổng thể, A.1 & Bảng 1", 2)

add_rich_bullets(sl, [
    ("Biến dạng truyền tải:", "Nén JPEG/WebP, làm mờ và thu phóng xóa mờ dấu vết sinh ảnh."),
    ("Dịch chuyển nguồn sinh:", "Nhiều họ GAN, Diffusion và Tự hồi quy khác phân phối học."),
    ("Đánh đổi vận hành:", "Tăng bắt ảnh giả dễ đẩy cao tỷ lệ báo nhầm ảnh thật (FPR)."),
    ("Phạm vi mô hình:", "Nhận diện vùng ảnh 224×224; tách biệt với định vị vùng giả."),
], left=Inches(0.67), top=Inches(1.38), width=Inches(6.45), height=Inches(2.55), size=Pt(14.5))

# Card phân định rõ Bảng 1 dưới cột trái
add_rounded_box(sl, Inches(0.67), Inches(4.05), Inches(6.45), Inches(2.72),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10, name="card-def")
add_text(sl, "PHÂN ĐỊNH RÕ TRONG BÁO CÁO (BẢNG 1)",
         left=Inches(0.88), top=Inches(4.18), width=Inches(6.0), height=Inches(0.28),
         size=Pt(10), bold=True, color=C_ORANGE, tracking=70)
for j, (name_t, desc_t, c_t) in enumerate([
    ("FatFormer gốc (CVPR 2024)", "Kiến trúc, giao thức ProGAN và số đo tác giả công bố.", C_DARK),
    ("Baseline nội bộ", "Mốc đo mô hình tham chiếu lưu trong hồ sơ dự án.", C_DARK),
    ("FatFormer XLA", "Mô hình tinh chỉnh được chọn cho kiểm chuẩn và demo.", C_TEAL),
]):
    yt = Inches(4.50 + j * 0.74)
    add_multi_para(sl, [
        (name_t, Pt(13.5), True, c_t, Pt(1), PP_ALIGN.LEFT, None),
        (desc_t, Pt(12), False, C_MUTED, Pt(0), PP_ALIGN.LEFT, None),
    ], left=Inches(0.88), top=yt, width=Inches(6.0), height=Inches(0.64),
       anchor=MSO_ANCHOR.TOP, name=f"def-item-{j}")
    if j < 2:
        add_divider(sl, Inches(0.88), yt + Inches(0.67), Inches(6.0), vertical=False, color=C_SLATE, pt=1.0)

# Ảnh mẫu REAL bên phải
add_image_card(sl, orig_imgs.get(1), left=Inches(7.45), top=Inches(1.38),
               width=Inches(5.22), height=Inches(5.39),
               caption="Ví dụ ảnh nguồn REAL trong bộ minh họa (nhạy cảm với nén & mờ)")


# ─── Slide 3: Mục tiêu & Phạm vi ─────────────────────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN A · MỤC TIÊU & PHẠM VI NGHIÊN CỨU",
           "Ba mục tiêu cốt lõi và ràng buộc triển khai",
           "Nguồn: Báo cáo tổng thể, A.2", 3)

goals = [
    ("MỤC TIÊU 01", "Tăng độ bền trước suy biến",
     "Duy trì khả năng phân biệt Real/Fake khi ảnh chịu nén JPEG/WebP, làm mờ Gaussian hoặc thu nhỏ rồi phóng lại.",
     C_WHITE, C_BORDER, C_TEAL),
    ("MỤC TIÊU 02", "Kiểm soát báo nhầm ảnh thật",
     "Áp dụng temperature scaling và chọn ngưỡng quyết định để giữ tỷ lệ báo nhầm (FPR) ≤ 5% trên tập hiệu chuẩn.",
     C_MINT_BG, C_MINT_BORDER, C_TEAL),
    ("MỤC TIÊU 03", "Một mô hình cố định cho demo",
     "Đóng gói một bản trọng số thống nhất (đầu vào 224×224), kiểm chuẩn truy xuất SHA-256 và chạy demo CPU/GPU.",
     C_WHITE, C_BORDER, C_ORANGE),
]
for i, (eyeb, ttl, desc, bg_c, bd_c, ac_c) in enumerate(goals):
    cx = Inches(0.67 + i * 4.1)
    add_rounded_box(sl, cx, Inches(1.45), Inches(3.8), Inches(3.75),
                    fill_color=bg_c, border_color=bd_c, border_pt=1.25, corner_radius_in=0.12)
    add_multi_para(sl, [
        (eyeb, Pt(10.5), True, ac_c, Pt(8), PP_ALIGN.LEFT, 80),
        (ttl, Pt(17.5), True, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
    ], left=cx + Inches(0.25), top=Inches(1.68), width=Inches(3.3), height=Inches(1.15), anchor=MSO_ANCHOR.TOP)
    add_divider(sl, cx + Inches(0.25), Inches(2.98), Inches(0.7), vertical=False, color=ac_c, pt=2.0)
    add_text(sl, desc, left=cx + Inches(0.25), top=Inches(3.22), width=Inches(3.3), height=Inches(1.75),
             size=Pt(14.5), color=C_BODY)

add_callout(sl, [
    ("Giới hạn phạm vi A.2: ", C_DARK),
    ("Báo cáo tập trung vào đầu vào 224×224 của gói kiểm chuẩn; nhãn Fake phản ánh các nguồn sinh trong danh mục dữ liệu và không thay thế xác minh pháp chứng độc lập.", C_BODY),
], left=Inches(0.67), top=Inches(5.5), width=Inches(12.0), height=Inches(1.05), variant="slate", size=Pt(13.5))


# ─── Slide 4: Quy trình 6 giai đoạn + C.7 (PDF Page 3 grid style) ─────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN B · QUY TRÌNH TỔNG QUÁT CỦA DỰ ÁN",
           "Sáu giai đoạn hình thành mô hình và luồng suy luận C.7",
           "Nguồn: Báo cáo tổng thể, B.4 & C.1–C.7", 4)

stages = [
    ("GIAI ĐOẠN 01 (C.1)", "Đặc tả dữ liệu & Giao thức", "Định danh 8 kho dữ liệu, nguồn sinh và cách ly split.", C_WHITE, C_BORDER, C_TEAL),
    ("GIAI ĐOẠN 02 (C.2) · TRỌNG TÂM", "Xây dựng kiến trúc XLA", "Tích hợp vết dư SRM, gating động và Zero-Init.", C_MINT_BG, C_MINT_BORDER, C_TEAL),
    ("GIAI ĐOẠN 03 (C.3)", "Dữ liệu tinh chỉnh & Cặp ảnh", "Data v2 (14.400 ảnh), ghép cặp sạch–suy biến.", C_WHITE, C_BORDER, C_TEAL),
    ("GIAI ĐOẠN 04 (C.4) · CHI TIẾT MỚI", "Huấn luyện mô hình có neo", "Teacher cố định, 5 loại loss (6 hạng tử) và Ablation.", C_AMBER_BG, C_AMBER_BORDER, C_ORANGE),
    ("GIAI ĐOẠN 05 (C.5)", "Chọn Checkpoint & Hiệu chuẩn", "Chọn epoch 4 (worst-group); fit T và ngưỡng t.", C_WHITE, C_BORDER, C_TEAL),
    ("GIAI ĐOẠN 06 (C.6)", "Kiểm chuẩn & Đóng gói Demo", "Master audit 37/37 tác vụ, khóa SHA-256.", C_WHITE, C_BORDER, C_TEAL),
]
for i, (eyeb, ttl, desc, bg_c, bd_c, ac_c) in enumerate(stages):
    row, col = divmod(i, 3)
    cx = Inches(0.67 + col * 4.08)
    cy = Inches(1.42 + row * 1.98)
    add_rounded_box(sl, cx, cy, Inches(3.84), Inches(1.75),
                    fill_color=bg_c, border_color=bd_c, border_pt=1.25, corner_radius_in=0.10)
    add_multi_para(sl, [
        (eyeb, Pt(10), True, ac_c, Pt(6), PP_ALIGN.LEFT, 70),
        (ttl, Pt(15.5), True, C_DARK, Pt(6), PP_ALIGN.LEFT, None),
        (desc, Pt(13), False, C_BODY, Pt(0), PP_ALIGN.LEFT, None),
    ], left=cx + Inches(0.22), top=cy + Inches(0.18), width=Inches(3.4), height=Inches(1.42), anchor=MSO_ANCHOR.TOP)

add_callout(sl, [
    ("Mục C.7 · Luồng suy luận từ ảnh đến nhãn: ", C_TEAL),
    ("Tổng hợp thành phẩm cuối khi chạy thực tế (Tiền xử lý → Token hóa → 3 FAA → LGA → Softmax nhiệt độ T → So ngưỡng t). Teacher, loss và bộ định tuyến tắt hoàn toàn.", C_DARK),
], left=Inches(0.67), top=Inches(5.55), width=Inches(12.0), height=Inches(1.1), variant="slate", size=Pt(13.5))


# ═══════════════════════════════════════════════════════════════════════════════
# KHỐI 2: FATFORMER GỐC — CỐT LÕI (Slides 5–9)
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Slide 5: Tổng quan FatFormer gốc ────────────────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "NỀN TẢNG FATFORMER GỐC · CVPR 2024",
           "Tổng quan kiến trúc FatFormer: Căn chỉnh tần số và ngôn ngữ",
           "Nguồn: Liu et al., CVPR 2024 (Hình 3 & mục 3); B.1–B.2", 5)

pillars = [
    ("TRỤ CỘT 1", "CLIP ViT-L/14 (Đóng băng)", "Giữ không gian biểu diễn ảnh–văn bản khái quát hóa tốt.", C_WHITE, C_BORDER),
    ("TRỤ CỘT 2", "FAA (Không gian – Tần số)", "Bổ sung thích nghi 2D và wavelet DWT tại khối 7, 15, 23.", C_MINT_BG, C_MINT_BORDER),
    ("TRỤ CỘT 3", "LGA (Căn chỉnh ngôn ngữ)", "So sánh đặc trưng ảnh với vector văn bản Real / Fake.", C_WHITE, C_BORDER),
]
for i, (eyeb, ttl, desc, bg_c, bd_c) in enumerate(pillars):
    cx = Inches(0.67 + i * 4.08)
    add_rounded_box(sl, cx, Inches(1.36), Inches(3.84), Inches(1.36),
                    fill_color=bg_c, border_color=bd_c, corner_radius_in=0.10)
    add_multi_para(sl, [
        (eyeb, Pt(9.5), True, C_TEAL, Pt(4), PP_ALIGN.LEFT, 70),
        (ttl, Pt(15), True, C_DARK, Pt(4), PP_ALIGN.LEFT, None),
        (desc, Pt(12.5), False, C_BODY, Pt(0), PP_ALIGN.LEFT, None),
    ], left=cx + Inches(0.18), top=Inches(1.46), width=Inches(3.48), height=Inches(1.18), anchor=MSO_ANCHOR.TOP)

add_image_card(sl, orig_imgs.get(2), left=Inches(0.67), top=Inches(2.88),
               width=Inches(12.0), height=Inches(3.95),
               caption="Hình 1 trong báo cáo (trích Hình 3 bài gốc FatFormer): Kiến trúc tổng thể gồm ViT đóng băng, FAA và LGA.")


# ─── Slide 6: Cốt lõi 1 — CLIP ViT-L/14 ───────────────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "FATFORMER GỐC · CỐT LÕI 1",
           "Bộ mã hóa CLIP ViT-L/14 và biểu diễn chuỗi token",
           "Nguồn: Báo cáo tổng thể, B.1 & C.2.1", 6)

add_rounded_box(sl, Inches(0.67), Inches(1.38), Inches(6.2), Inches(3.95),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "CƠ CHẾ BIỂU DIỄN THỊ GIÁC – NGÔN NGỮ",
         left=Inches(0.9), top=Inches(1.56), width=Inches(5.7), height=Inches(0.28),
         size=Pt(10), bold=True, color=C_TEAL, tracking=70)
add_rich_bullets(sl, [
    ("Không gian học sẵn:", "CLIP mang tri thức thị giác–ngôn ngữ khái quát qua nhiều miền ảnh."),
    ("Đóng băng hoàn toàn:", "Giữ nguyên toàn bộ 24 khối ViT-L/14 khi tinh chỉnh để tránh quên tri thức."),
    ("Chia lưới patch:", "Ảnh 224×224 cắt thành 16×16 = 256 patch (14×14 px) + 1 token CLS."),
    ("Chiều đặc trưng:", "257 token × 1.024 chiều bên trong ViT, chiếu sang 768 chiều trước LGA."),
], left=Inches(0.9), top=Inches(1.95), width=Inches(5.7), height=Inches(3.2), size=Pt(14))

add_styled_table(sl, [
    ["Thông số CLIP ViT-L/14", "Giá trị thiết kế"],
    ["Đầu vào chuẩn", "224 × 224 × 3"],
    ["Kích thước mỗi patch", "14 × 14 pixel (lưới 16×16)"],
    ["Chuỗi token nội bộ", "257 token (256 patch + 1 CLS)"],
    ["Số chiều trong ViT / CLIP", "1.024 chiều → 768 chiều"],
    ["Số khối Transformer", "24 khối (index 0 đến 23)"],
    ["Vị trí chèn Adapter FAA", "Khối 7, 15 và 23"],
    ["Trạng thái huấn luyện", "Đóng băng (frozen)"],
], left=Inches(7.15), top=Inches(1.38), width=Inches(5.52), height=Inches(3.95),
    col_ratios=[1.2, 1.1], font_size=Pt(13))

add_callout(sl, [
    ("Ý nghĩa thiết kế: ", C_DARK),
    ("Thay vì huấn luyện bộ phân loại tuyến tính đơn thuần trên đặc trưng đóng băng, FatFormer đưa các adapter gọn nhẹ vào giữa ViT để trích xuất dấu vết giả mạo.", C_BODY),
], left=Inches(0.67), top=Inches(5.55), width=Inches(12.0), height=Inches(1.05), variant="slate", size=Pt(13.5))


# ─── Slide 7: Cốt lõi 2 — FAA ────────────────────────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "FATFORMER GỐC · CỐT LÕI 2",
           "FAA — Bộ thích nghi nhận biết dấu vết không gian và tần số",
           "Nguồn: bài gốc FatFormer mục 3; B.2 & Bảng 13 báo cáo", 7)

# 2 cards side by side
add_rounded_box(sl, Inches(0.67), Inches(1.4), Inches(5.8), Inches(3.4),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("NHÁNH 1 · KHÔNG GIAN (SPATIAL)", Pt(10), True, C_TEAL, Pt(5), PP_ALIGN.LEFT, 70),
    ("Biến đổi đặc trưng kênh tại từng token", Pt(16.5), True, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(0.92), top=Inches(1.58), width=Inches(5.3), height=Inches(0.75), anchor=MSO_ANCHOR.TOP)
add_rich_bullets(sl, [
    ("Đầu vào:", "257 token × 1.024 chiều (gồm CLS và 256 patch)."),
    ("Phép chiếu:", "Conv1d kernel 1: 1.024 → 64 → 1.024, xen ReLU."),
    ("Hệ số tỷ lệ:", "Nhân scale 0,1 để thích nghi ổn định trên đường residual."),
], left=Inches(0.92), top=Inches(2.42), width=Inches(5.3), height=Inches(2.2), size=Pt(14))

add_rounded_box(sl, Inches(6.85), Inches(1.4), Inches(5.82), Inches(3.4),
                fill_color=C_MINT_BG, border_color=C_MINT_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("NHÁNH 2 · TẦN SỐ (DWT WAVELET)", Pt(10), True, C_TEAL, Pt(5), PP_ALIGN.LEFT, 70),
    ("Tương tác trong và giữa các băng tần", Pt(16.5), True, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(7.1), top=Inches(1.58), width=Inches(5.3), height=Inches(0.75), anchor=MSO_ANCHOR.TOP)
add_rich_bullets(sl, [
    ("Xếp lưới & DWT:", "Xếp 256 patch thành lưới 16×16, dùng DWT Haar tách 4 băng LL, LH, HL, HH."),
    ("Attention đa băng:", "Tính attention trong từng băng, giữa các băng và qua FFN, rồi IDWT ghép lại."),
    ("Tham số λ gốc:", "Nhân hệ số λ học được (tĩnh, dùng chung mọi ảnh khi suy luận ở bản gốc)."),
], left=Inches(7.1), top=Inches(2.42), width=Inches(5.3), height=Inches(2.2), size=Pt(14))

add_formula_pill(sl, "X_out  =  X_attn  +  MLP(LN₂(X_attn))  +  FAA(X_attn)     [Chèn tại Block 7, 15, 23]",
                 left=Inches(0.67), top=Inches(5.05), width=Inches(12.0), height=Inches(0.72),
                 variant="slate", size=Pt(16), color=C_DARK)

add_callout(sl, [
    ("Lưu ý kỹ thuật (B.2): ", C_DARK),
    ("Nhánh tần số của FatFormer gốc sử dụng cả băng tần thấp LL chứ không chỉ riêng các băng tần số cao, giúp giữ thông tin cấu trúc tổng thể.", C_BODY),
], left=Inches(0.67), top=Inches(5.95), width=Inches(12.0), height=Inches(0.85), variant="white", size=Pt(13))


# ─── Slide 8: Cốt lõi 3 — LGA ────────────────────────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "FATFORMER GỐC · CỐT LÕI 3",
           "LGA — Căn chỉnh dẫn hướng ngôn ngữ",
           "Nguồn: bài gốc FatFormer mục 3; B.2 & C.7.4 báo cáo", 8)

add_callout(sl, [
    ("Cơ chế LGA: ", C_TEAL),
    ("Tạo cặp vector văn bản thích ứng theo ảnh cho hai lớp Real và Fake, sau đó tính điểm tương đồng với cả thông tin toàn ảnh (CLS) lẫn cục bộ (Patch).", C_DARK),
], left=Inches(0.67), top=Inches(1.35), width=Inches(12.0), height=Inches(0.82), variant="slate", size=Pt(14))

add_rounded_box(sl, Inches(0.67), Inches(2.38), Inches(5.8), Inches(2.75),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "LUỒNG 1 · THÔNG TIN TOÀN ẢNH (CLS)",
         left=Inches(0.92), top=Inches(2.58), width=Inches(5.3), height=Inches(0.28),
         size=Pt(10), bold=True, color=C_TEAL, tracking=70)
add_rich_bullets(sl, [
    ("Chiếu không gian chung:", "LayerNorm + chiếu token CLS từ 1.024 → 768 chiều."),
    ("So khớp văn bản:", "Tính cosine similarity với 2 vector văn bản Real/Fake đã thích ứng."),
    ("Nhân thang đo:", "Nhân với exp(logit_scale) tạo cặp điểm sơ bộ cho toàn ảnh."),
], left=Inches(0.92), top=Inches(2.98), width=Inches(5.3), height=Inches(1.95), size=Pt(14))

add_rounded_box(sl, Inches(6.85), Inches(2.38), Inches(5.82), Inches(2.75),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "LUỒNG 2 · THÔNG TIN VÙNG ẢNH (PATCH)",
         left=Inches(7.1), top=Inches(2.58), width=Inches(5.3), height=Inches(0.28),
         size=Pt(10), bold=True, color=C_TEAL, tracking=70)
add_rich_bullets(sl, [
    ("Bộ tăng cường theo patch:", "256 patch token (768 chiều) cung cấp bằng chứng chi tiết theo vùng."),
    ("Tạo prompt thích ứng:", "Thông tin patch định hình biểu diễn văn bản mục tiêu [1, 2, 768]."),
    ("Tổng hợp điểm:", "Tính điểm patch–văn bản và cộng vào luồng CLS → z_Real, z_Fake."),
], left=Inches(7.1), top=Inches(2.98), width=Inches(5.3), height=Inches(1.95), size=Pt(14))

# Flow vector ở đáy
flow_nodes = [
    ("Token CLS + 256 Patch\n[1, 257, 768]", C_SLATE, C_BORDER, C_DARK),
    ("Tương tác văn bản\nReal / Fake [1, 2, 768]", C_MINT_BG, C_MINT_BORDER, C_DARK),
    ("Cộng 2 luồng × logit_scale\n→ Logits [z_Real, z_Fake]", C_NAVY, C_NAVY, C_WHITE),
]
for i, (txt, bg_c, bd_c, fg_c) in enumerate(flow_nodes):
    nx = Inches(0.67 + i * 4.25)
    add_rounded_box(sl, nx, Inches(5.4), Inches(3.5), Inches(1.18),
                    fill_color=bg_c, border_color=bd_c, corner_radius_in=0.10)
    add_text(sl, txt, left=nx + Inches(0.1), top=Inches(5.4), width=Inches(3.3), height=Inches(1.18),
             size=Pt(13.5), bold=True, color=fg_c, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))
    if i < 2:
        add_text(sl, "→", left=nx + Inches(3.52), top=Inches(5.7), width=Inches(0.7), height=Inches(0.5),
                 size=Pt(22), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER)


# ─── Slide 9: FatFormer gốc — Kết quả công bố & Phân bố Logits ────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "FATFORMER GỐC · GIAO THỨC & KẾT QUẢ CÔNG BỐ",
           "Dữ liệu ProGAN và trực quan khả năng phân tách lớp gốc",
           "Nguồn: bài gốc FatFormer Hình 2 & Bảng 1–2; B.3 báo cáo", 9)

add_rounded_box(sl, Inches(0.67), Inches(1.38), Inches(5.85), Inches(2.5),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "GIAO THỨC HUẤN LUYỆN BÀI GỐC",
         left=Inches(0.88), top=Inches(1.52), width=Inches(5.4), height=Inches(0.26),
         size=Pt(10), bold=True, color=C_TEAL, tracking=70)
add_rich_bullets(sl, [
    ("Dữ liệu học:", "ProGAN (nhóm car, cat, chair, horse); nhãn phát hiện là Real/Fake."),
    ("Tiền xử lý:", "Resize 256×256 → crop 224×224; không tăng cường suy biến mạng xã hội."),
    ("Đánh giá:", "8 tập GAN + 10 cấu hình Diffusion; 25 epoch Adam."),
], left=Inches(0.88), top=Inches(1.86), width=Inches(5.4), height=Inches(1.9), size=Pt(13.5), space_after=Pt(6))

add_styled_table(sl, [
    ["Nhóm tập (số công bố gốc)", "ACC TB (%)", "AP TB (%)"],
    ["8 tập GAN (ảnh sạch)", "98,4%", "99,7%"],
    ["10 cấu hình Diffusion (sạch)", "95,0%", "98,8%"],
], left=Inches(0.67), top=Inches(4.08), width=Inches(5.85), height=Inches(1.68),
    col_ratios=[1.6, 0.75, 0.75], font_size=Pt(13))

add_image_card(sl, orig_imgs.get(4), left=Inches(6.78), top=Inches(1.38),
               width=Inches(5.89), height=Inches(4.38),
               caption="Hình 7 (trích Hình 2 bài gốc): UniFD (trên) chồng chéo; FatFormer (dưới) tách rõ logits Real/Fake.")

add_callout(sl, [
    ("Phạm vi tham chiếu: ", C_ORANGE),
    ("Số liệu trên chỉ đo trên giao thức ảnh sạch của bài gốc (ProGAN xuất hiện ở cả train và test), không phải kiểm chứng độ bền dưới nén JPEG hay mờ.", C_BODY),
], left=Inches(0.67), top=Inches(5.95), width=Inches(12.0), height=Inches(0.88), variant="amber", size=Pt(13))


# ═══════════════════════════════════════════════════════════════════════════════
# KHỐI 3: CÁC PHẦN GIỮ LẠI TỪ FATFORMER GỐC (Slides 10–11)
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Slide 10: Bảng các phần giữ lại và lý do ────────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "KẾ THỪA TỪ FATFORMER GỐC",
           "Các thành phần được giữ lại và vai trò khi triển khai XLA",
           "Nguồn: Báo cáo tổng thể, B.2 & C.2.1", 10)

add_styled_table(sl, [
    ["Thành phần giữ lại", "Trạng thái trong XLA", "Lý do giữ lại"],
    ["CLIP ViT-L/14 backbone", "Đóng băng hoàn toàn (frozen)", "Bảo toàn biểu diễn thị giác–ngôn ngữ khái quát qua nhiều miền"],
    ["FAA — Nhánh không gian", "Giữ cấu trúc + tinh chỉnh nhẹ (LR 10⁻⁵)", "Duy trì phép chiếu Conv1d trích xuất tương tác kênh token"],
    ["FAA — Nhánh tần số (DWT)", "Giữ DWT/IDWT + trọng số λ làm nền", "Phân tích 4 băng LL/LH/HL/HH để gắn cơ chế gating điều tiết"],
    ["LGA (CLS & Patch Align)", "Giữ nguyên cơ chế căn chỉnh", "Tận dụng không gian tương đồng ảnh–văn bản Real/Fake sẵn có"],
    ["Checkpoint FatFormer gốc", "Điểm khởi tạo & làm Teacher cố định", "Tránh huấn luyện từ đầu; làm neo chống quên tri thức ảnh sạch"],
], left=Inches(0.67), top=Inches(1.38), width=Inches(12.0), height=Inches(4.2),
    col_ratios=[1.15, 1.35, 1.85], font_size=Pt(13.5))

add_callout(sl, [
    ("Nguyên tắc kế thừa (C.2.1): ", C_TEAL),
    ("FatFormer XLA giữ nguyên trục xử lý CLIP → FAA (Block 7, 15, 23) → LGA, chỉ mở khóa cập nhật có chọn lọc các mô-đun thích nghi và bổ sung nhánh mới.", C_DARK),
], left=Inches(0.67), top=Inches(5.82), width=Inches(12.0), height=Inches(0.95), variant="mint", size=Pt(13.5))


# ─── Slide 11: Sơ đồ Kiến trúc XLA — Giữ vs. Thêm ────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "KẾ THỪA VÀ MỞ RỘNG KIẾN TRÚC",
           "So sánh tổng thể FatFormer gốc và FatFormer XLA",
           "Nguồn: Báo cáo tổng thể, C.2 & Hình 3", 11)

add_image_card(sl, orig_imgs.get(7), left=Inches(0.67), top=Inches(1.38),
               width=Inches(5.55), height=Inches(5.38),
               caption="Kiến trúc tổng thể FatFormer XLA (SRM + Gating gắn tại 3 khối FAA)")

add_styled_table(sl, [
    ["Thành phần hệ thống", "FatFormer gốc", "FatFormer XLA"],
    ["CLIP ViT-L/14", "Đóng băng", "Đóng băng (Giữ)"],
    ["FAA — Không gian", "Conv1d + ReLU", "Giữ + tinh chỉnh nhẹ"],
    ["FAA — Tần số DWT", "Hệ số tĩnh λ", "λ · g(X) (Thêm gating)"],
    ["LGA (Real / Fake)", "2 luồng CLS + Patch", "Giữ nguyên cơ chế"],
    ["Vết dư không gian SRM", "Không có", "Thêm mới (nhân 0,1)"],
    ["Khởi tạo Zero-Init", "Không có", "Thêm mới (dung sai 10⁻⁵)"],
    ["Dữ liệu & Cặp ảnh", "ProGAN ảnh sạch", "Data v2 + cặp sạch/suy biến"],
    ["Hàm mất mát huấn luyện", "Cross-Entropy", "6 hạng tử có neo Teacher"],
    ["Hiệu chuẩn suy luận", "Ngưỡng mặc định", "T = 2,7832 · t = 0,79185"],
], left=Inches(6.48), top=Inches(1.38), width=Inches(6.19), height=Inches(5.38),
    col_ratios=[1.15, 0.9, 1.2], font_size=Pt(12))


# ═══════════════════════════════════════════════════════════════════════════════
# KHỐI 4: CÁC PHẦN THÊM MỚI & LUỒNG SUY LUẬN (Slides 12–20)
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Slide 12: Phần thêm 1 — SRM (PDF Page 6 exact layout!) ────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN THÊM MỚI 01 · MỤC 2.2 — TRÍCH XUẤT VẾT DƯ KHÔNG GIAN",
           "Khối SpatialResidualBlock và mạng chiếu P",
           "Nguồn: Báo cáo tổng thể, C.2.2 & Bảng 13", 12)

kernels = [
    ("KERNEL 01 · SAI PHÂN NGANG", "Biến thiên điểm ảnh kề", "Đo độ lệch ngang R₁(u,v) = I(u,v) − I(u,v−1) nhạy với biên giả."),
    ("KERNEL 02 · LAPLACIAN 4 HƯỚNG", "Tương phản tâm – lân cận", "So sánh điểm tâm với 4 điểm kề trên, dưới, trái, phải."),
    ("KERNEL 03 · SQUARE 5×5 (÷12)", "Vết dư vùng rộng", "Nắm bắt nhiễu cục bộ và vết xử lý trên vùng lân cận 5×5 điểm ảnh."),
]
for i, (eyeb, ttl, desc) in enumerate(kernels):
    cx = Inches(0.67 + i * 4.08)
    add_rounded_box(sl, cx, Inches(1.45), Inches(3.84), Inches(2.2),
                    fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
    add_multi_para(sl, [
        (eyeb, Pt(10), True, C_TEAL, Pt(6), PP_ALIGN.LEFT, 70),
        (ttl, Pt(16), True, C_DARK, Pt(8), PP_ALIGN.LEFT, None),
        (desc, Pt(13.5), False, C_BODY, Pt(0), PP_ALIGN.LEFT, None),
    ], left=cx + Inches(0.22), top=Inches(1.65), width=Inches(3.4), height=Inches(1.85), anchor=MSO_ANCHOR.TOP)

# Hộp Mint rộng bên dưới giống PDF trang 6
add_rounded_box(sl, Inches(0.67), Inches(3.98), Inches(12.0), Inches(2.5),
                fill_color=C_MINT_BG, border_color=C_MINT_BORDER, border_pt=1.25, corner_radius_in=0.12)
add_text(sl, "Luồng biến đổi sang không gian Token (257 × 1.024):",
         left=Inches(0.95), top=Inches(4.22), width=Inches(7.3), height=Inches(0.38),
         size=Pt(15.5), bold=True, color=C_DARK)
add_rich_paragraph(sl, [
    ("Tích chập theo kênh (3 kernel × 3 kênh RGB = 9 bản đồ cố định) → ", False, C_BODY),
    ("Mạng chiếu học được P", True, C_DARK),
    (" (Conv 3×3 lên 64 kênh, BatchNorm, ReLU, gộp về lưới 16×16, Conv 1×1 lên 1.024 kênh) → Đệm token CLS bằng 0 ở đầu, nhân hệ số cố định ", False, C_BODY),
    ("0,1", True, C_TEAL),
    (". Đầu vào I là tensor ảnh đã chuẩn hóa.", False, C_BODY),
], left=Inches(0.95), top=Inches(4.65), width=Inches(7.35), height=Inches(1.55),
    size=Pt(13.5), anchor=MSO_ANCHOR.TOP)

add_rounded_box(sl, Inches(8.55), Inches(4.55), Inches(3.85), Inches(1.15),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.08)
add_text(sl, "S(I) = P(Concat(K₁*I, K₂*I, K₃*I))",
         left=Inches(8.62), top=Inches(4.55), width=Inches(3.7), height=Inches(1.15),
         size=Pt(14.5), bold=True, italic=True, color=C_DARK, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))


# ─── Slide 13: Phần thêm 2 — Gating động & Tích hợp FAA (PDF Page 8 + 7 left) ─
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN THÊM MỚI 02 · MỤC 2.3 & 2.5 — CỔNG TẦN SỐ ĐỘNG & HỢP NHẤT FAA",
           "Điều tiết nhánh tần số theo từng ảnh và tích hợp 3 nhánh",
           "Nguồn: Báo cáo tổng thể, C.2.3 & C.2.5", 13)

add_formula_pill(sl, "A(X, I)  =  A_không gian(X)  +  0,1 · S(I)  +  λ · g(X) · F_DWT(X)",
                 left=Inches(0.67), top=Inches(1.32), width=Inches(12.0), height=Inches(0.75),
                 variant="slate", size=Pt(18), color=C_DARK)

# Left: Card Gating
add_rounded_box(sl, Inches(0.67), Inches(2.28), Inches(5.75), Inches(4.45),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("MỤC 2.3 · DYNAMIC FREQUENCY GATING", Pt(10), True, C_TEAL, Pt(5), PP_ALIGN.LEFT, 70),
    ("Điều chỉnh nhánh DWT theo từng ảnh", Pt(16), True, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(0.92), top=Inches(2.46), width=Inches(5.2), height=Inches(0.72), anchor=MSO_ANCHOR.TOP)
add_formula_pill(sl, "g(X) = 2σ(W₂ GELU(W₁ h + b₁) + b₂)  ∈ [0, 2]",
                 left=Inches(0.92), top=Inches(3.28), width=Inches(5.25), height=Inches(0.62),
                 variant="slate", size=Pt(14), color=C_DARK)
add_rich_bullets(sl, [
    ("Vector đại diện h:", "Trung bình 257 token đầu vào (1.024 chiều)."),
    ("Mạng MLP:", "Nén 1.024 → 64 chiều (GELU) → 1 giá trị vô hướng."),
    ("Hệ số hiệu dụng:", "λ_eff(X) = λ · g(X) ∈ [0; 2λ], mỗi ảnh có g riêng ở mỗi khối."),
], left=Inches(0.92), top=Inches(4.12), width=Inches(5.25), height=Inches(2.4), size=Pt(13.5))

# Right: Vector Diagram card giống PDF trang 8
add_rounded_box(sl, Inches(6.68), Inches(2.28), Inches(5.99), Inches(4.45),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "MỤC 2.5 · HỢP NHẤT TẠI BLOCK 7, 15, 23",
         left=Inches(6.92), top=Inches(2.48), width=Inches(5.5), height=Inches(0.28),
         size=Pt(10), bold=True, color=C_TEAL, tracking=70)

branches = [
    ("Nhánh không gian\nA_sp(X)", C_SLATE, C_BORDER, C_DARK),
    ("Vết dư SRM\n0,1 · S(I)", C_MINT_BG, C_MINT_BORDER, C_TEAL),
    ("Nhánh DWT động\nλ · g(X) · F_DWT(X)", C_AMBER_BG, C_AMBER_BORDER, C_ORANGE),
]
for i, (txt, bg_c, bd_c, tc) in enumerate(branches):
    bx = Inches(6.92 + i * 1.88)
    add_rounded_box(sl, bx, Inches(2.94), Inches(1.76), Inches(1.00),
                    fill_color=bg_c, border_color=bd_c, corner_radius_in=0.08)
    add_text(sl, txt, left=bx + Inches(0.05), top=Inches(2.94), width=Inches(1.66), height=Inches(1.00),
             size=Pt(11.5), bold=True, color=tc, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))
    add_text(sl, "↓", left=bx + Inches(0.68), top=Inches(3.98), width=Inches(0.4), height=Inches(0.36),
             size=Pt(15), bold=True, color=C_MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_rounded_box(sl, Inches(6.92), Inches(4.38), Inches(5.51), Inches(0.74),
                fill_color=C_NAVY, border_color=C_NAVY, corner_radius_in=0.08)
add_text(sl, "Cộng vào đường Residual:  X_attn + MLP(LN₂) + FAA(X_attn, I)",
         left=Inches(6.98), top=Inches(4.38), width=Inches(5.39), height=Inches(0.74),
         size=Pt(12), bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_text(sl, "↓", left=Inches(9.45), top=Inches(5.16), width=Inches(0.45), height=Inches(0.36),
         size=Pt(16), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_rounded_box(sl, Inches(6.92), Inches(5.56), Inches(5.51), Inches(0.84),
                fill_color=C_MINT_BG, border_color=C_MINT_BORDER, corner_radius_in=0.08)
add_text(sl, "LGA: Tổng hợp Logits CLS + Logits Patch → Điểm Real / Fake",
         left=Inches(7.0), top=Inches(5.56), width=Inches(5.35), height=Inches(0.84),
         size=Pt(12.5), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))


# ─── Slide 14: Phần thêm 3 — Zero-Init (PDF Page 7 right card) ────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN THÊM MỚI 03 · MỤC 2.4 — KHỞI TẠO BẢO TOÀN HÀNH VI",
           "Cơ chế Zero-Init: Khớp đầu ra FatFormer gốc tại bước 0",
           "Nguồn: Báo cáo tổng thể, C.2.4", 14)

add_formula_pill(sl, "S_init(I)  =  0        |        g_init(X)  =  2σ(0)  =  1        |        λ giữ từ checkpoint gốc",
                 left=Inches(0.67), top=Inches(1.36), width=Inches(12.0), height=Inches(0.75),
                 variant="amber", size=Pt(16.5), color=C_DARK)

add_styled_table(sl, [
    ["Thành phần", "Cách khởi tạo (C.2.4)", "Trạng thái tại thời điểm ban đầu"],
    ["Lớp chiếu cuối SRM (Conv 1×1)", "Trọng số = 0 (không bias)", "0,1 · S(I) = 0 → chưa làm thay đổi token ViT"],
    ["Lớp Linear cuối của Gating", "W₂ = 0 và b₂ = 0 (lớp đầu thường)", "g(X) = 2σ(0) = 1 → giữ nguyên tỉ lệ λ ban đầu"],
    ["Hệ số λ nhánh tần số", "Nạp nguyên từ checkpoint gốc", "Nhánh DWT giữ đúng đóng góp của FatFormer gốc"],
], left=Inches(0.67), top=Inches(2.35), width=Inches(12.0), height=Inches(2.55),
    col_ratios=[1.15, 1.15, 1.55], font_size=Pt(13.5))

add_callout(sl, [
    ("Kiểm chứng số học (C.2.4): ", C_TEAL),
    ("Khi mới gắn SRM và Gating chưa cập nhật trọng số, logits của FatFormer XLA khớp hoàn toàn logits mô hình gốc trên các mẫu thử với dung sai 10⁻⁵. Sau 5 epoch huấn luyện, các nhánh mới học cách thích nghi với suy biến.", C_DARK),
], left=Inches(0.67), top=Inches(5.25), width=Inches(12.0), height=Inches(1.25), variant="mint", size=Pt(14))


# ─── Slide 15: Phần thêm 4 — Data v2 & Danh mục 8 kho (PDF Page 4 style!) ─────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN THÊM MỚI 04 · MỤC C.1 & C.3 — ĐẶC TẢ DỮ LIỆU TINH CHỈNH",
           "Data v2 (14.400 ảnh) và phân hoạch 8 kho dữ liệu thực nghiệm",
           "Nguồn: Báo cáo tổng thể, C.1, C.3 & Bảng 3–6", 15)

add_styled_table(sl, [
    ["Kho dữ liệu", "Quy mô (Real / Fake)", "Phân hoạch & Vai trò trong giao thức"],
    ["Data v2 (Tinh chỉnh mới)", "14.400 (7.863 / 6.537)", "12.240 Train · 1.080 Chọn mô hình · 1.080 Hiệu chuẩn v2 (5 nguồn Real, 17 bộ sinh Fake)"],
    ["CommunityForensics (CFE)", "2.000 (1.000 / 1.000)", "400 Calibration · 1.600 Evaluation hậu kiểm ngoài miền (5 nhóm nguồn sinh)"],
    ["Nhóm 18 tập chuẩn", "82.003 lượt / điều kiện", "8 tập GAN chính (62.003) + 10 cấu hình Diffusion (20.000) trên 7 điều kiện"],
    ["Kho suy biến lưu sẵn & Lịch sử", "661.974 + 183.950", "6 biến thể lưu sẵn (110.329 ảnh gốc) + ProGAN train/val & 5 tập GAN bổ sung (chẩn đoán)"],
], left=Inches(0.67), top=Inches(1.4), width=Inches(12.0), height=Inches(3.6),
    col_ratios=[1.15, 0.9, 2.15], font_size=Pt(13))

add_callout(sl, [
    ("Kiểm tra cách ly & Lưu ý tiền xử lý (C.1): ", C_DARK),
    ("Master audit xác nhận không trùng hash giữa Data v2, CFE và các tập test (tuy nhiên cả 17 bộ sinh ở val v2 đều có mặt trong train v2). Đợt học dùng resize vuông 224 + chuẩn hóa ImageNet; luồng triển khai dùng bicubic cạnh ngắn 224 + chuẩn hóa CLIP.", C_BODY),
], left=Inches(0.67), top=Inches(5.3), width=Inches(12.0), height=Inches(1.35), variant="slate", size=Pt(13))


# ─── Slide 16: Phần thêm 5 — Cặp ảnh sạch–suy biến (PDF Page 9 exact layout!) ─
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN THÊM MỚI 05 · MỤC C.3 — TẠO CẶP ẢNH ĐỒNG NHẤT VÙNG",
           "Ghép cặp ảnh sạch – suy biến khi tinh chỉnh trên 12.240 ảnh",
           "Nguồn: Báo cáo tổng thể, C.3 & Bảng 9", 16)

stats_16 = [
    ("60%", "Giữ bản sạch", "Xác suất nhánh suy biến giữ nguyên ảnh gốc", C_TEAL),
    ("40%", "Chịu biến dạng", "Áp dụng đơn lẻ hoặc tổ hợp phép suy biến", C_ORANGE),
    ("25%", "Tổ hợp tuần tự", "Ghép 2 phép biến đổi trong nhóm suy biến", C_DARK),
    ("2.991", "Mẫu Replay", "1.792 ImageNet Real + 1.199 SD 1.5 Fake", C_TEAL),
]
for i, (num, ttl, sub, nc) in enumerate(stats_16):
    sx = Inches(0.67 + i * 3.05)
    add_multi_para(sl, [
        (num, Pt(34), True, nc, Pt(4), PP_ALIGN.CENTER, None),
        (ttl, Pt(14.5), True, C_DARK, Pt(3), PP_ALIGN.CENTER, None),
        (sub, Pt(11.5), False, C_MUTED, Pt(0), PP_ALIGN.CENTER, None),
    ], left=sx, top=Inches(1.36), width=Inches(2.85), height=Inches(1.55), anchor=MSO_ANCHOR.TOP)
    if i < 3:
        add_divider(sl, sx + Inches(2.94), Inches(1.45), Inches(1.3), vertical=True, color=C_BORDER, pt=1.0)

add_styled_table(sl, [
    ["Phép xử lý (Bảng 9)", "Tham số chi tiết", "Vai trò trong nhánh suy biến"],
    ["JPEG đơn", "Q ∈ [30; 85] (35% lượt ở dải [30; 45])", "Trọng số chọn đơn 0,55 — nén mạng xã hội phổ biến"],
    ["WebP / JPEG 2 lần", "WebP Q[30;70]; JPEG Q1[70;90] → Q2[30;50]", "Mỗi loại trọng số chọn đơn 0,15"],
    ["Gaussian blur / Down-up", "σ ∈ [0,5; 2,0] / Tỷ lệ [0,50; 0,75]", "Mỗi loại trọng số chọn đơn 0,20"],
    ["Tổ hợp 2 phép", "JPEG/down-up, JPEG/blur, WebP/down-up, JPEG2/blur", "25% trong nhóm suy biến; chọn cặp rồi áp tuần tự"],
], left=Inches(0.67), top=Inches(3.06), width=Inches(12.0), height=Inches(2.68),
    col_ratios=[1.05, 1.65, 1.65], font_size=Pt(12))

add_callout(sl, [
    ("Đồng nhất vùng nội dung: ", C_DARK),
    ("Trên 12.240 ảnh học, mỗi mini-batch ghép cặp (x_clean, x_degraded) từ cùng một vùng crop 224×224 (không random crop/lật riêng) để các loss nhất quán so sánh chính xác.", C_BODY),
], left=Inches(0.67), top=Inches(6.02), width=Inches(12.0), height=Inches(0.84), variant="white", size=Pt(13))


# ─── Slide 17: Phần thêm 6 — Huấn luyện có neo (PDF Page 10 exact layout!) ────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN THÊM MỚI 06 · MỤC C.4 — HUẤN LUYỆN MÔ HÌNH CÓ NEO",
           "Ý tưởng neo Teacher cố định và tổ hợp 6 hạng tử mất mát",
           "Nguồn: Báo cáo tổng thể, C.4 & Bảng 10", 17)

add_formula_pill(sl, "L  =  0,3 L_CE-clean  +  0,3 L_CE-deg  +  0,7 L_KD  +  0,2 L_Cons  +  0,3 L_Feature  +  0,5 L_Guard",
                 left=Inches(0.67), top=Inches(1.32), width=Inches(12.0), height=Inches(0.72),
                 variant="slate", size=Pt(16), color=C_DARK)

# Left: Sơ đồ Teacher-Student giống PDF trang 10
add_rounded_box(sl, Inches(0.67), Inches(2.26), Inches(6.0), Inches(4.5),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)

add_rounded_box(sl, Inches(0.92), Inches(2.48), Inches(2.55), Inches(0.85),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.08)
add_text(sl, "Nhánh ảnh sạch\nx_clean (cùng nhãn)", left=Inches(0.95), top=Inches(2.48), width=Inches(2.49), height=Inches(0.85),
         size=Pt(12.5), bold=True, color=C_DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_rounded_box(sl, Inches(3.85), Inches(2.48), Inches(2.55), Inches(0.85),
                fill_color=C_AMBER_BG, border_color=C_AMBER_BORDER, corner_radius_in=0.08)
add_text(sl, "Nhánh suy biến\nx_degraded (40% biến đổi)", left=Inches(3.88), top=Inches(2.48), width=Inches(2.49), height=Inches(0.85),
         size=Pt(12.5), bold=True, color=C_ORANGE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_text(sl, "↓", left=Inches(1.97), top=Inches(3.38), width=Inches(0.45), height=Inches(0.36),
         size=Pt(16), bold=True, color=C_DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))
add_text(sl, "↙   ↓", left=Inches(4.35), top=Inches(3.38), width=Inches(1.15), height=Inches(0.36),
         size=Pt(15), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_rounded_box(sl, Inches(0.92), Inches(3.80), Inches(2.55), Inches(0.95),
                fill_color=C_NAVY, border_color=C_NAVY, corner_radius_in=0.08)
add_text(sl, "Teacher đóng băng\neval · no_grad (τ = 2)", left=Inches(0.95), top=Inches(3.80), width=Inches(2.49), height=Inches(0.95),
         size=Pt(12.5), bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_rounded_box(sl, Inches(3.85), Inches(3.80), Inches(2.55), Inches(0.95),
                fill_color=C_MINT_BG, border_color=C_MINT_BORDER, corner_radius_in=0.08)
add_text(sl, "Student XLA (2 lượt gọi)\nDùng chung trọng số", left=Inches(3.88), top=Inches(3.80), width=Inches(2.49), height=Inches(0.95),
         size=Pt(12.5), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_text(sl, "↓", left=Inches(1.97), top=Inches(4.82), width=Inches(0.45), height=Inches(0.36),
         size=Pt(16), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))
add_text(sl, "↓", left=Inches(4.90), top=Inches(4.82), width=Inches(0.45), height=Inches(0.36),
         size=Pt(16), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_rounded_box(sl, Inches(0.92), Inches(5.26), Inches(5.48), Inches(0.96),
                fill_color=C_SLATE, border_color=C_BORDER, corner_radius_in=0.08)
add_text(sl, "Cập nhật chọn lọc: LR 10⁻⁴ (mô-đun mới) · LR 10⁻⁵ (adapter cũ)\nLabel smoothing 0,05 · Chặn đích SG(·) ở Cons / Feature / Guard",
         left=Inches(1.0), top=Inches(5.26), width=Inches(5.32), height=Inches(0.96),
         size=Pt(12), bold=True, color=C_DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

# Right: Giải thích gọn
add_rich_bullets(sl, [
    ("Ý tưởng neo tri thức (KD):", "So student sạch với teacher sạch ở τ=2 (chỉ mẫu teacher đoán đúng)."),
    ("Học cặp nhất quán:", "Consistency kéo logits; Feature kéo cosine + KL đặc trưng suy biến về sạch (chặn grad SG)."),
    ("Bảo vệ ảnh thật (Guard):", "Trên mẫu Real, phạt mềm nếu logit Fake của student suy biến vượt teacher sạch."),
    ("Cấu hình đợt chính (Bảng 10):", "5 epoch, seed 42, batch 16×2 (hiệu dụng 32), AdamW (min lr 10⁻⁶), AMP, clip 1,0."),
], left=Inches(6.95), top=Inches(2.35), width=Inches(5.7), height=Inches(4.35), size=Pt(14), space_after=Pt(10))


# ─── Slide 18: Phần thêm 7 — Chọn Checkpoint & Hiệu chuẩn (PDF Page 13 style!) ─
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN THÊM MỚI 07 · MỤC C.5 — CHỐT HỢP ĐỒNG SUY LUẬN",
           "Chọn Checkpoint Epoch 4 và hiệu chuẩn Temperature Scaling",
           "Nguồn: Báo cáo tổng thể, C.5, D.4 & Bảng 11–12", 18)

cal_cards = [
    ("CHỌN EPOCH 4 (WORST = 46,67%)", "Ưu tiên nhóm yếu nhất",
     "Đạt đỉnh nhóm yếu nhất trong 4 nhóm Validation (Sạch/Q30 × Real/Fake) và thỏa Clean Real ≥ 90%.",
     C_TEAL, C_WHITE, C_BORDER),
    ("T = 2,7832  ·  t = 0,79185", "Hiệu chuẩn 400 ảnh CFE",
     "Fit NLL hạ ECE trên tập fit từ 14,38% → 5,39%; ngưỡng chọn theo 200 Real sao cho FPR fit ≤ 5%.",
     C_ORANGE, C_AMBER_BG, C_AMBER_BORDER),
    ("CHỐT ĐÓNG GÓI (PACKAGE)", "Ràng buộc SHA-256 cố định",
     "Bộ định tuyến tắt; trọng số, tiền xử lý, T và t giữ cố định cho toàn bộ evaluation, audit và demo.",
     C_TEAL, C_WHITE, C_BORDER),
]
for i, (eyeb, ttl, desc, ac_c, bg_c, bd_c) in enumerate(cal_cards):
    cx = Inches(0.67 + i * 4.08)
    add_rounded_box(sl, cx, Inches(1.42), Inches(3.84), Inches(2.35),
                    fill_color=bg_c, border_color=bd_c, corner_radius_in=0.10)
    add_multi_para(sl, [
        (eyeb, Pt(10), True, ac_c, Pt(6), PP_ALIGN.LEFT, 60),
        (ttl, Pt(16.5), True, C_DARK, Pt(8), PP_ALIGN.LEFT, None),
        (desc, Pt(13), False, C_BODY, Pt(0), PP_ALIGN.LEFT, None),
    ], left=cx + Inches(0.22), top=Inches(1.62), width=Inches(3.4), height=Inches(2.0), anchor=MSO_ANCHOR.TOP)

add_styled_table(sl, [
    ["Giai đoạn (Bảng 12)", "Tham số cố định", "Dữ liệu & Mục đích sử dụng"],
    ["KD khi huấn luyện", "τ = 2", "Làm mềm phân bố teacher/student trong hàm mất mát KD"],
    ["Chọn checkpoint (val_select)", "T = 1,6402 ; t = 0,9127", "Điểm vận hành cố định chọn Epoch 4 (1.080 sạch + 300 Q30)"],
    ["Triển khai sau hiệu chuẩn", "T = 2,7832491398 ; t = 0,7918508649", "Fit trên 400 ảnh CFE; dùng thống nhất cho evaluation, audit & demo"],
], left=Inches(0.67), top=Inches(4.02), width=Inches(12.0), height=Inches(2.35),
    col_ratios=[1.2, 1.35, 2.0], font_size=Pt(13))

add_text(sl, "Nhiệt độ dương T > 0 bảo toàn thứ tự xếp hạng hai lớp, nên không quy mức tăng ROC-AUC cho bước hiệu chuẩn nhiệt độ.",
         left=Inches(0.67), top=Inches(6.52), width=Inches(12.0), height=Inches(0.35),
         size=Pt(12.5), color=C_MUTED)


# ─── Slide 19: Luồng suy luận C.7 — Tổng quan 6 bước ─────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN MỚI C.7 · LUỒNG SUY LUẬN TỪ ẢNH ĐẾN NHÃN",
           "Tổng quan 6 bước xử lý một ảnh khi chạy thực tế",
           "Nguồn: Báo cáo tổng thể, C.7", 19)

add_callout(sl, [
    ("Chế độ đánh giá (Eval): ", C_ORANGE),
    ("Lúc suy luận, Teacher, các hàm loss và bộ định tuyến chọn nhánh đều không tham gia — mô hình chỉ chạy forward qua một checkpoint duy nhất.", C_DARK),
], left=Inches(0.67), top=Inches(1.32), width=Inches(12.0), height=Inches(0.75), variant="amber", size=Pt(13.5))

steps6 = [
    ("01", "Tiền xử lý", "Resize cạnh ngắn 224 (bicubic), center crop 224×224, chuẩn hóa CLIP.", C_WHITE, C_BORDER, C_TEAL),
    ("02", "Token hóa", "Chia 256 patch 14×14 + 1 token CLS → 257 token × 1.024 chiều.", C_WHITE, C_BORDER, C_TEAL),
    ("03", "24 Khối + 3 FAA", "Tại khối 7, 15, 23 cộng Không gian + 0,1·SRM(I) + λ·g·F_DWT.", C_MINT_BG, C_MINT_BORDER, C_TEAL),
    ("04", "Căn chỉnh LGA", "Chiếu 768; CLS & patch so với text Real/Fake → logits z_R, z_F.", C_WHITE, C_BORDER, C_TEAL),
    ("05", "Softmax T", "Chia T = 2,7832 rồi softmax → xác suất p_Fake ∈ [0, 1].", C_WHITE, C_BORDER, C_TEAL),
    ("06", "So ngưỡng t", "p_Fake ≥ 0,7919 → FAKE; ngược lại → REAL.", C_NAVY, C_NAVY, C_TEAL_LIGHT),
]
for i, (num, ttl, desc, bg_c, bd_c, nc) in enumerate(steps6):
    sx = Inches(0.55 + i * 2.08)
    is_dark = (bg_c == C_NAVY)
    add_rounded_box(sl, sx, Inches(2.35), Inches(1.82), Inches(3.25),
                    fill_color=bg_c, border_color=bd_c, corner_radius_in=0.10)
    add_multi_para(sl, [
        (num, Pt(24), True, nc, Pt(8), PP_ALIGN.CENTER, None),
        (ttl, Pt(14), True, C_WHITE if is_dark else C_DARK, Pt(10), PP_ALIGN.CENTER, None),
        (desc, Pt(12), False, RGBColor(0xCB, 0xD5, 0xE1) if is_dark else C_BODY, Pt(0), PP_ALIGN.CENTER, None),
    ], left=sx + Inches(0.11), top=Inches(2.55), width=Inches(1.60), height=Inches(2.90), anchor=MSO_ANCHOR.TOP)
    if i < 5:
        add_text(sl, "→", left=sx + Inches(1.83), top=Inches(3.75), width=Inches(0.24), height=Inches(0.45),
                 size=Pt(16), bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=Pt(0))

add_callout(sl, [
    ("Số lượt forward trong Demo: ", C_DARK),
    ("Phân loại 1 ảnh cần 1 lượt · So sánh Sạch với JPEG Q30 cần 2 lượt · Bật bản đồ giải thích che 16 ô chạy thêm 16 lượt (tổng 17 hoặc 18 lượt).", C_BODY),
], left=Inches(0.67), top=Inches(5.85), width=Inches(12.0), height=Inches(0.9), variant="slate", size=Pt(13))


# ─── Slide 20: Luồng suy luận C.7 — Chi tiết Tensor & Ví dụ (Bảng 14–15) ─────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN MỚI C.7 · CHI TIẾT KỸ THUẬT TỪNG CHẶNG",
           "Biến đổi kích thước tensor và ví dụ minh họa hiệu chuẩn",
           "Nguồn: Báo cáo tổng thể, C.7.1–7.6 & Bảng 14–15", 20)

add_styled_table(sl, [
    ["Chặng xử lý (Bảng 15)", "Kích thước Tensor", "Thành phần chính & Chi tiết"],
    ["1. Tiền xử lý ảnh", "[1, 3, 224, 224]", "Resize cạnh ngắn 224 (bicubic), center crop 224×224, chuẩn hóa CLIP"],
    ["2. Bên trong ViT", "[257, 1, 1024]", "256 patch token + 1 token CLS đi qua 24 khối Transformer đóng băng"],
    ["3. Vết dư SRM + Gating", "[1, 9, 224, 224] → [256, 1, 1024]", "3 kernel cố định + mạng P (CLS=0, ×0,1); cổng g(X) nhân nhánh DWT tại khối 7,15,23"],
    ["4. Đầu vào & Logits LGA", "[1, 257, 768] → [1, 2]", "LayerNorm + chiếu 1024→768; tổng điểm CLS và patch × exp(logit_scale)"],
    ["5–6. Hiệu chuẩn & Ngưỡng", "p_Fake ∈ [0, 1] → Nhãn", "p_Fake = softmax([z_R, z_F]/T)_Fake; p_Fake ≥ 0,7919 → FAKE"],
], left=Inches(0.67), top=Inches(1.36), width=Inches(12.0), height=Inches(3.35),
    col_ratios=[1.15, 1.05, 2.3], font_size=Pt(12.5))

# 2 cards ở dưới: Ví dụ giả định Bảng 14 vs Lưu ý kỹ thuật
add_rounded_box(sl, Inches(0.67), Inches(4.92), Inches(6.0), Inches(1.85),
                fill_color=C_MINT_BG, border_color=C_MINT_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("VÍ DỤ MINH HỌA (BẢNG 14 — SỐ GIẢ ĐỊNH)", Pt(10), True, C_TEAL, Pt(8), PP_ALIGN.LEFT, 70),
    ("z_Real = 1,42 ; z_Fake = 4,86  →  chia T = 2,7832  →  p_Fake ≈ 77,49%\nVì 77,49% < 79,19% (ngưỡng t), mô hình vẫn trả REAL dù > 50%.",
     Pt(13), False, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(0.88), top=Inches(5.06), width=Inches(5.6), height=Inches(1.55), anchor=MSO_ANCHOR.TOP)

add_rounded_box(sl, Inches(6.92), Inches(4.92), Inches(5.75), Inches(1.85),
                fill_color=C_AMBER_BG, border_color=C_AMBER_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("LƯU Ý QUAN TRỌNG KHI TRIỂN KHAI (C.7.1 & D.7)", Pt(10), True, C_ORANGE, Pt(8), PP_ALIGN.LEFT, 70),
    ("SRM nhận tensor I đã chuẩn hóa CLIP (khác ImageNet lúc train).\nBáo cáo chưa đo tác động của lệch chuẩn hóa này lên AUC hay logits.",
     Pt(13), False, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(7.13), top=Inches(5.06), width=Inches(5.35), height=Inches(1.55), anchor=MSO_ANCHOR.TOP)


# ═══════════════════════════════════════════════════════════════════════════════
# KHỐI 5: KẾT QUẢ & ĐÁNH GIÁ CHI TIẾT (Slides 21–27)
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Slide 21: Giao thức & Cách đọc chỉ số ───────────────────────────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D · GIAO THỨC ĐÁNH GIÁ",
           "Cách đọc bộ chỉ số đánh giá và tách bạch vai trò dữ liệu",
           "Nguồn: Báo cáo tổng thể, B.4 & D.1–D.4", 21)

metrics = [
    ("CHỈ SỐ XẾP HẠNG", "ROC-AUC & AP",
     "Đo khả năng tách Real/Fake qua mọi ngưỡng. Nhiệt độ T > 0 bảo toàn thứ tự xếp hạng nên không đổi AUC.", C_WHITE, C_BORDER, C_TEAL),
    ("TẠI NGƯỠNG TRIỂN KHAI", "ACC, Real & Fake Recall",
     "Đo tại ngưỡng cố định t = 0,7918508649. Tách riêng Real/Fake recall để tránh ACC che khuất độ lệch hai lớp.", C_MINT_BG, C_MINT_BORDER, C_TEAL),
    ("ĐIỂM VẬN HÀNH QUY ƯỚC", "Fake@Real90",
     "Recall Fake tại ngưỡng riêng của tập đánh giá ứng với mức giữ đúng 90% ảnh Real (cho phép 10% báo nhầm).", C_WHITE, C_BORDER, C_TEAL),
    ("BÁO NHẦM & HIỆU CHUẨN", "FPR & ECE (10 bin)",
     "FPR = 100% − Real recall (mục tiêu ≤ 5%). ECE đo độ tin cậy xác suất (tính trên argmax 0,5, khác FPR ngưỡng t).", C_AMBER_BG, C_AMBER_BORDER, C_ORANGE),
]
for i, (eyeb, ttl, desc, bg_c, bd_c, ac_c) in enumerate(metrics):
    row, col = divmod(i, 2)
    cx = Inches(0.67 + col * 6.15)
    cy = Inches(1.42 + row * 2.55)
    add_rounded_box(sl, cx, cy, Inches(5.85), Inches(2.25),
                    fill_color=bg_c, border_color=bd_c, corner_radius_in=0.10)
    add_multi_para(sl, [
        (eyeb, Pt(10), True, ac_c, Pt(6), PP_ALIGN.LEFT, 70),
        (ttl, Pt(17.5), True, C_DARK, Pt(8), PP_ALIGN.LEFT, None),
        (desc, Pt(13.5), False, C_BODY, Pt(0), PP_ALIGN.LEFT, None),
    ], left=cx + Inches(0.25), top=cy + Inches(0.22), width=Inches(5.35), height=Inches(1.85), anchor=MSO_ANCHOR.TOP)


# ─── Slide 22: Kết quả trên CFE Evaluation (PDF Page 14 bars + Bảng 16–17) ────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D.1 · KẾT QUẢ HẬU KIỂM TRÊN CFE EVALUATION (N = 1.600)",
           "Khả năng xếp hạng và quyết định cố định trên 7 điều kiện CFE",
           "Nguồn: Báo cáo tổng thể, D.1 & Bảng 16–18", 22)

# Top 2 bar cards giống PDF trang 14
add_rounded_box(sl, Inches(0.67), Inches(1.32), Inches(5.85), Inches(1.62),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "ROC-AUC (CI95 Sạch: [87,11; 90,16] · Q30: [77,65; 82,07])",
         left=Inches(0.88), top=Inches(1.42), width=Inches(5.45), height=Inches(0.28),
         size=Pt(11), bold=True, color=C_DARK)
add_progress_row(sl, "Ảnh sạch", 88.66, "88,66%", Inches(0.88), Inches(1.78), Inches(5.45), C_TEAL)
add_progress_row(sl, "JPEG Q30", 79.88, "79,88%", Inches(0.88), Inches(2.22), Inches(5.45), C_ORANGE)

add_rounded_box(sl, Inches(6.82), Inches(1.32), Inches(5.85), Inches(1.62),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "Fake@Real90 (CI95 Sạch: [59,25; 69,77] · Q30: [37,87; 47,91])",
         left=Inches(7.03), top=Inches(1.42), width=Inches(5.45), height=Inches(0.28),
         size=Pt(11), bold=True, color=C_DARK)
add_progress_row(sl, "Ảnh sạch", 64.125, "64,125%", Inches(7.03), Inches(1.78), Inches(5.45), C_TEAL)
add_progress_row(sl, "JPEG Q30", 42.625, "42,625%", Inches(7.03), Inches(2.22), Inches(5.45), C_ORANGE)

# Bảng đầy đủ 7 điều kiện (Bảng 16 + 17)
add_styled_table(sl, [
    ["Điều kiện CFE (N=1.600)", "ROC-AUC %", "AP %", "Fake@Real90 %", "ACC %", "Real / Fake Recall %", "ECE %"],
    ["Ảnh sạch", "88,66", "89,08", "64,125", "74,38", "95,62 / 53,12", "4,39"],
    ["JPEG Q30", "79,88", "78,47", "42,625", "65,81", "91,38 / 40,25", "5,08"],
    ["JPEG Q50", "81,56", "80,63", "47,500", "66,50", "92,88 / 40,12", "5,45"],
    ["JPEG Q75", "83,32", "82,85", "48,625", "66,44", "94,00 / 38,88", "5,46"],
    ["WebP40", "79,01", "77,24", "41,750", "66,31", "89,00 / 43,62", "7,40"],
    ["Mờ σ=1,5", "84,21", "83,24", "50,750", "71,06", "88,12 / 54,00", "1,96"],
    ["Down-up 0,5", "86,99", "86,88", "64,875", "77,56", "87,88 / 67,25", "4,08"],
], left=Inches(0.67), top=Inches(3.12), width=Inches(12.0), height=Inches(3.1),
    col_ratios=[1.25, 0.85, 0.75, 1.0, 0.75, 1.35, 0.7], font_size=Pt(12))

add_callout(sl, [
    ("Tại ngưỡng package t = 0,79185: ", C_TEAL),
    ("Real recall giữ ở mức cao (87,88%–95,62%) nhưng Fake recall suy giảm rõ khi nén mạnh (53,12% sạch → 40,25% Q30).", C_DARK),
], left=Inches(0.67), top=Inches(6.36), width=Inches(12.0), height=Inches(0.58), variant="mint", size=Pt(12.5))


# ─── Slide 23: Kết quả 18 tập & Độ bền (PDF Page 15 style + Bảng 20!) ────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D.2 · ĐỘ BỀN TRÊN NHÓM 18 TẬP CHUẨN (82.003 LƯỢT / ĐIỀU KIỆN)",
           "Độ bền trên 18 tập chuẩn và sự khác biệt theo nguồn sinh",
           "Nguồn: Báo cáo tổng thể, D.2 & Bảng 19–20", 23)

# Card KPI lớn bên trái giống PDF trang 15
add_rounded_box(sl, Inches(0.67), Inches(1.4), Inches(4.4), Inches(4.25),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.12)
add_multi_para(sl, [
    ("18 TẬP ẢNH SẠCH · MACRO BA", Pt(10.5), True, C_TEAL, Pt(6), PP_ALIGN.CENTER, 70),
    ("90,10%", Pt(44), True, C_DARK, Pt(8), PP_ALIGN.CENTER, None),
    ("ACC gộp 93,46% · Real 90,41% / Fake 96,52%", Pt(12.5), False, C_MUTED, Pt(0), PP_ALIGN.CENTER, None),
], left=Inches(0.85), top=Inches(1.65), width=Inches(4.04), height=Inches(1.95), anchor=MSO_ANCHOR.TOP)
add_divider(sl, Inches(0.95), Inches(3.82), Inches(3.84), vertical=False, color=C_BORDER, pt=1.0)
add_multi_para(sl, [
    ("Khi nén JPEG Q30: Macro BA 71,42%", Pt(14.5), True, C_ORANGE, Pt(6), PP_ALIGN.CENTER, None),
    ("Real recall 85,45% · Fake recall giảm còn 56,37%\nROC-AUC giảm từ 98,41% → 79,67%", Pt(12.5), False, C_BODY, Pt(0), PP_ALIGN.CENTER, None),
], left=Inches(0.85), top=Inches(4.02), width=Inches(4.04), height=Inches(1.45), anchor=MSO_ANCHOR.TOP)

# Bảng 20 bên phải
add_styled_table(sl, [
    ["Điều kiện (82.003 lượt)", "Macro BA", "ACC gộp", "Real / Fake Recall", "ROC-AUC"],
    ["Ảnh sạch", "90,10%", "93,46%", "90,41 / 96,52%", "98,41%"],
    ["JPEG Q30", "71,42%", "70,91%", "85,45 / 56,37%", "79,67%"],
    ["JPEG Q50", "74,29%", "74,15%", "87,67 / 60,63%", "82,97%"],
    ["JPEG Q75", "78,37%", "78,88%", "89,15 / 68,60%", "87,38%"],
    ["WebP 40", "71,52%", "71,18%", "82,49 / 59,86%", "80,18%"],
    ["Mờ σ=1,5", "78,12%", "80,61%", "81,69 / 79,52%", "89,43%"],
    ["Thu nhỏ 0,5", "81,85%", "83,85%", "77,50 / 90,21%", "92,94%"],
], left=Inches(5.32), top=Inches(1.4), width=Inches(7.35), height=Inches(4.25),
    col_ratios=[1.38, 0.78, 0.72, 1.25, 0.77], font_size=Pt(12))

add_callout(sl, [
    ("Khác biệt theo nguồn sinh (D.2): ", C_ORANGE),
    ("Trên 18 tập sạch, Guided Diffusion chỉ đạt 50,80% Fake recall (DALL-E/GLIDE/LDM Real recall 75,80%); trên CFE sạch, nhóm Tự hồi quy chỉ đúng 25/81 Fake (30,86%).", C_DARK),
], left=Inches(0.67), top=Inches(5.88), width=Inches(12.0), height=Inches(0.95), variant="amber", size=Pt(13))


# ─── Slide 24: Đánh giá ngưỡng & FPR mục tiêu vs. thực đo (Bảng 22) ──────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D.4 · ĐÁNH GIÁ NGƯỠNG VÀ ĐỘ HIỆU CHUẨN",
           "Mục tiêu FPR ≤ 5% trên tập fit vs. số đo thực tế ngoài phân phối",
           "Nguồn: Báo cáo tổng thể, D.4 & Bảng 22", 24)

add_styled_table(sl, [
    ["Dữ liệu và điều kiện (t = 0,79185)", "N Real", "FPR đo được", "Fake recall", "Mục tiêu FPR ≤ 5%"],
    ["CFE calibration sạch (tập fit)", "200", "5,00% (10/200)", "58,50%", "Đạt trên tập fit"],
    ["CFE evaluation sạch", "800", "4,375%", "53,125%", "Đạt theo điểm đo"],
    ["CFE evaluation JPEG Q30", "800", "8,625%", "40,250%", "Không đạt"],
    ["Nhóm 18 tập — ảnh sạch", "41.006", "9,59%", "96,52%", "Không đạt"],
    ["Nhóm 18 tập — JPEG Q30", "41.006", "14,55%", "56,37%", "Không đạt"],
], left=Inches(0.67), top=Inches(1.4), width=Inches(12.0), height=Inches(3.25),
    col_ratios=[1.65, 0.7, 0.9, 0.85, 1.15], font_size=Pt(13))

add_rounded_box(sl, Inches(0.67), Inches(4.9), Inches(5.85), Inches(1.85),
                fill_color=C_MINT_BG, border_color=C_MINT_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("HIỆU QUẢ HIỆU CHUẨN NHIỆT ĐỘ", Pt(10), True, C_TEAL, Pt(8), PP_ALIGN.LEFT, 70),
    ("Trên 400 ảnh CFE calibration, fit T = 2,7832 giảm NLL từ 0,6444 → 0,4227 và giảm ECE từ 14,38% → 5,39% (trên CFE eval: 4,39% sạch; 5,08% Q30).",
     Pt(13), False, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(0.88), top=Inches(5.05), width=Inches(5.4), height=Inches(1.55), anchor=MSO_ANCHOR.TOP)

add_rounded_box(sl, Inches(6.82), Inches(4.9), Inches(5.85), Inches(1.85),
                fill_color=C_AMBER_BG, border_color=C_AMBER_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("GIỚI HẠN CHUYỂN MIỀN NGƯỠNG (D.4)", Pt(10), True, C_ORANGE, Pt(8), PP_ALIGN.LEFT, 70),
    ("Ngưỡng chọn từ 200 ảnh Real của CFE chưa bảo đảm giữ FPR ≤ 5% khi ảnh bị nén Q30 hoặc chuyển sang 18 tập; chưa có kiểm tra chéo ngưỡng.",
     Pt(13), False, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(7.03), top=Inches(5.05), width=Inches(5.4), height=Inches(1.55), anchor=MSO_ANCHOR.TOP)


# ─── Slide 25: Ablation Feature & Guard (PDF Page 12 exact layout!) ──────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D.3 · ĐÁNH GIÁ HUẤN LUYỆN & ĐỐI CHỨNG ABLATION",
           "Diễn biến Validation và đánh đổi giữa Feature loss & Guard loss",
           "Nguồn: Báo cáo tổng thể, C.5 (Bảng 11) & D.3 (Bảng 21)", 25)

add_callout(sl, [
    ("Diễn biến nhóm yếu nhất (Validation, Bảng 11):   ", C_DARK),
    ("Ep0: 0,00%   →   Ep2: 10,00%   →   ", C_TEAL),
    ("Ep4: 46,67% (Đỉnh được chọn)", C_ORANGE),
    ("   →   Ep5: 38,00%", C_TEAL),
], left=Inches(0.67), top=Inches(1.34), width=Inches(12.0), height=Inches(0.68), variant="white", size=Pt(14))

add_styled_table(sl, [
    ["Cấu hình (w_Feature ; w_Guard)", "Val Worst %", "CFE Q30 AUC %", "CFE Q30 Fake@Real90 %", "CFE Q30 ECE %"],
    ["Không Feature / Guard (0 ; 0)", "34,67%", "79,14%", "41,88%", "14,05%"],
    ["Chỉ Guard (0 ; 0,5)", "26,00% (−8,67)", "79,01%", "42,50%", "10,79% (−3,26)"],
    ["Chỉ Feature (0,3 ; 0)", "38,00% (+3,33)", "78,83%", "42,12%", "12,87%"],
    ["Cả hai (0,3 ; 0,5 — lượt chạy riêng)", "27,33%", "79,14%", "42,00%", "11,82%"],
], left=Inches(0.67), top=Inches(2.22), width=Inches(12.0), height=Inches(2.85),
    col_ratios=[1.80, 0.88, 0.88, 1.12, 0.85], font_size=Pt(13))

add_callout(sl, [
    ("Đánh đổi & Giới hạn bằng chứng (D.3): ", C_ORANGE),
    ("Feature tăng Val worst (+3,33 đpt) nhưng giảm nhẹ AUC Q30 (−0,31 đpt); Guard hạ ECE Q30 (−3,26 đpt) nhưng giảm Val worst. CI95 chênh lệch AUC Q30 chứa 0 ([−1,70; +1,00] và [−1,18; +0,90]); chưa tách riêng SRM, Gating, KD trên đa seed.", C_DARK),
], left=Inches(0.67), top=Inches(5.32), width=Inches(12.0), height=Inches(1.45), variant="amber", size=Pt(13))


# ─── Slide 26: Master Audit & Demo (Kết hợp số liệu + Hình Demo gốc) ────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D.5 & C.6 · ĐỘ PHỦ MASTER AUDIT VÀ THÀNH PHẨM DEMO",
           "Kiểm chuẩn toàn diện 37 tác vụ và sản phẩm Demo CPU / GPU",
           "Nguồn: Báo cáo tổng thể, C.6, D.5 & hồ sơ kiểm chứng demo", 26)

# 4 KPI nhỏ gọn trên đầu
kpis_26 = [
    ("37 / 37", "Tác vụ trên 8 kho dữ liệu", C_TEAL),
    ("944.327", "Bản ghi (815.689 hash độc lập)", C_DARK),
    ("1.618.061", "Lượt dự đoán đã lưu", C_TEAL),
    ("46,15 ms", "Mỗi ảnh trên GPU L4 (103,94 ảnh/s)", C_ORANGE),
]
for i, (val, lbl, vc) in enumerate(kpis_26):
    kx = Inches(0.67 + i * 3.05)
    add_rounded_box(sl, kx, Inches(1.34), Inches(2.85), Inches(1.20),
                    fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
    add_multi_para(sl, [
        (val, Pt(23), True, vc, Pt(4), PP_ALIGN.CENTER, None),
        (lbl, Pt(11.5), False, C_MUTED, Pt(0), PP_ALIGN.CENTER, None),
    ], left=kx + Inches(0.1), top=Inches(1.44), width=Inches(2.65), height=Inches(1.00), anchor=MSO_ANCHOR.MIDDLE)

add_image_card(sl, orig_imgs.get(19), left=Inches(0.67), top=Inches(2.75),
               width=Inches(4.05), height=Inches(4.05),
               caption="Minh họa che ô (p_Fake 0,9265 > 0,7919 → FAKE)")

add_rounded_box(sl, Inches(4.95), Inches(2.75), Inches(7.72), Inches(1.92),
                fill_color=C_MINT_BG, border_color=C_MINT_BORDER, corner_radius_in=0.10)
add_text(sl, "DEMO WINDOWS CPU · ĐÃ KIỂM CHỨNG",
         left=Inches(5.18), top=Inches(2.92), width=Inches(7.25), height=Inches(0.26),
         size=Pt(10), bold=True, color=C_TEAL, tracking=70)
add_rich_bullets(sl, [
    ("Kiểm thử tự động & API:", "14/14 unit test PASSED (tests/test_demo.py), kiểm chứng HTTP API và đối chiếu 40 lượt Sạch/Q30 trên 20 ảnh."),
    ("Chức năng chính:", "Phân loại 1 ảnh, so sánh ảnh sạch vs. JPEG Q30, bản đồ che 16 ô."),
], left=Inches(5.18), top=Inches(3.26), width=Inches(7.25), height=Inches(1.3), size=Pt(13), space_after=Pt(5))

add_rounded_box(sl, Inches(4.95), Inches(4.86), Inches(7.72), Inches(1.94),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_text(sl, "COLAB GPU & GIẢI NGHĨA BẢN ĐỒ CHE Ô",
         left=Inches(5.18), top=Inches(5.03), width=Inches(7.25), height=Inches(0.26),
         size=Pt(10), bold=True, color=C_ORANGE, tracking=70)
add_rich_bullets(sl, [
    ("Colab GPU:", "Dùng chung trọng số, tiền xử lý và hiệu chuẩn (notebook mới cần chạy GPU thực tế để nghiệm thu riêng)."),
    ("Lưu ý che ô:", "Bản đồ 16 ô đo mức ảnh hưởng lên điểm Fake; chưa xác nhận như bài toán phân đoạn vị trí giả mạo."),
], left=Inches(5.18), top=Inches(5.37), width=Inches(7.25), height=Inches(1.3), size=Pt(13), space_after=Pt(5))


# ─── Slide 27: Đối chiếu FatFormer gốc & Baseline nội bộ (D.6) ──────────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D.6 · ĐỐI CHIẾU VỚI FATFORMER GỐC VÀ BASELINE NỘI BỘ",
           "So sánh mô tả giữa các giao thức — Tách bạch mốc nội bộ và bài gốc",
           "Nguồn: Báo cáo tổng thể, D.1, D.6 & Bảng 24–26", 27)

add_styled_table(sl, [
    ["Phép đối chiếu & Nhóm dữ liệu", "Mốc tham chiếu", "FatFormer XLA", "Chênh lệch & Phạm vi đọc số liệu"],
    ["Baseline nội bộ — CFE ảnh sạch (AUC)", "76,20% (nội bộ)", "88,66%", "+12,46 đpt (đối chiếu lịch sử toàn hệ thống)"],
    ["Baseline nội bộ — CFE JPEG Q30 (AUC)", "42,33% (nội bộ)", "79,88%", "+37,55 đpt (nội bộ ≠ checkpoint bài gốc)"],
    ["Bài báo gốc — 8 tập GAN sạch (ACC / AP)", "98,4% / 99,7%", "94,81% / 99,14%", "−3,59 / −0,56 đpt (khác giao thức, không khớp ảnh)"],
    ["Bài báo gốc — 10 Diffusion sạch (ACC / AP)", "95,0% / 98,8%", "86,34% / 96,19%", "−8,66 / −2,61 đpt (khác giao thức, không khớp ảnh)"],
], left=Inches(0.67), top=Inches(1.38), width=Inches(12.0), height=Inches(3.0),
    col_ratios=[1.55, 0.95, 0.95, 1.55], font_size=Pt(12.5))

add_rounded_box(sl, Inches(0.67), Inches(4.62), Inches(5.85), Inches(2.15),
                fill_color=C_WHITE, border_color=C_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("KHÁC BIỆT GIAO THỨC (BẢNG 26)", Pt(10), True, C_TEAL, Pt(8), PP_ALIGN.LEFT, 70),
    ("Bài gốc: train ProGAN, resize 256 → crop 224.\nFatFormer XLA: tinh chỉnh Data v2, triển khai bicubic 224 → center crop 224, chuẩn hóa CLIP và ngưỡng t = 0,79185.",
     Pt(13), False, C_BODY, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(0.88), top=Inches(4.78), width=Inches(5.4), height=Inches(1.80), anchor=MSO_ANCHOR.TOP)

add_rounded_box(sl, Inches(6.82), Inches(4.62), Inches(5.85), Inches(2.15),
                fill_color=C_AMBER_BG, border_color=C_AMBER_BORDER, corner_radius_in=0.10)
add_multi_para(sl, [
    ("KẾT LUẬN ĐỐI CHIẾU CÔNG TÂM", Pt(10), True, C_ORANGE, Pt(8), PP_ALIGN.LEFT, 70),
    ("Baseline nội bộ ở Q30 đạt 42,33% (<50%) chưa rõ nguyên nhân nên không thay cho tái lập công bằng FatFormer gốc. Số liệu hiện tại chưa khẳng định XLA vượt FatFormer gốc.",
     Pt(13), False, C_DARK, Pt(0), PP_ALIGN.LEFT, None),
], left=Inches(7.03), top=Inches(4.78), width=Inches(5.4), height=Inches(1.80), anchor=MSO_ANCHOR.TOP)


# ═══════════════════════════════════════════════════════════════════════════════
# KHỐI 6: KẾT LUẬN (Slides 28–29)
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Slide 28: Đạt 6/8 tiêu chí chất lượng (PDF Page 16 exact layout!) ────────
sl = prs.slides.add_slide(layout)
add_header(sl, "PHẦN D.7 · ĐỐI CHIẾU TIÊU CHÍ NGHIỆM THU & GIỚI HẠN BẰNG CHỨNG",
           "Đạt 6/8 tiêu chí chất lượng — Hai tiêu chí ngưỡng Fake chưa đạt",
           "Nguồn: Báo cáo tổng thể, D.7 & Bảng 27", 28)

add_styled_table(sl, [
    ["Tiêu chí đánh giá (Bảng 27)", "Mục tiêu", "Số đo thực tế", "Kết luận"],
    ["CFE sạch ROC-AUC", "≥ 78%", "88,66%", "Đạt"],
    ["CFE JPEG Q30 ROC-AUC", "≥ 60%", "79,88%", "Đạt"],
    ["CFE Q30 Fake@Real90", "≥ 40%", "42,625%", "Đạt"],
    ["18 tập ảnh sạch — Macro BA", "≥ 90%", "90,10%", "Đạt"],
    ["18 tập ảnh sạch — Real recall gộp", "≥ 90%", "90,41%", "Đạt"],
    ["CFE Q30 ECE sau hiệu chuẩn", "≤ 8%", "5,08%", "Đạt"],
    ["CFE sạch Fake@Real90", "≥ 65%", "64,125% (thiếu 0,875 đpt)", "Chưa đạt"],
    ["CFE sạch Worst-subset Fake recall (Tự hồi quy)", "≥ 45%", "30,86% (thiếu 14,14 đpt)", "Chưa đạt"],
], left=Inches(0.67), top=Inches(1.34), width=Inches(12.0), height=Inches(4.35),
    col_ratios=[1.85, 0.75, 1.15, 0.7], font_size=Pt(12.5))

add_callout(sl, [
    ("Giới hạn chính (D.7): ", C_ORANGE),
    ("CFE là tập hậu kiểm; tồn tại khác biệt chuẩn hóa ImageNet (train) vs. CLIP (demo); xuất hiện gradient norm NaN ở Epoch 1 & 4 trong log train chính; FPR trên 18 tập vượt 5%; chưa tách ablation riêng SRM/Gating.", C_DARK),
], left=Inches(0.67), top=Inches(5.86), width=Inches(12.0), height=Inches(0.98), variant="amber", size=Pt(12.5))


# ─── Slide 29: Kết luận & Hướng phát triển (PDF Page 17 exact dark navy!) ─────
sl = prs.slides.add_slide(layout)
set_slide_bg(sl, C_NAVY)

add_multi_para(sl, [
    ("PHẦN D.8 · KẾT LUẬN & HƯỚNG PHÁT TRIỂN TIẾP THEO", Pt(11.5), True, C_TEAL_LIGHT, Pt(10), PP_ALIGN.CENTER, 100, Pt(0), 1.20),
    ("Tổng kết mô hình FatFormer XLA", Pt(36), True, C_WHITE, Pt(12), PP_ALIGN.CENTER, None, Pt(12), 1.15),
    ("Hoàn thiện pipeline kết hợp SRM, cổng tần số động và huấn luyện có neo với hồ sơ kiểm chuẩn\ntruy xuất đầy đủ (AUC CFE 88,66% sạch / 79,88% Q30 · Macro BA 18 tập 90,10% · Đạt 6/8 tiêu chí Bảng 27).",
     Pt(15.5), False, RGBColor(0xCB, 0xD5, 0xE1), Pt(0), PP_ALIGN.CENTER, None, Pt(0), 1.20),
], left=Inches(1.0), top=Inches(0.95), width=Inches(11.33), height=Inches(2.50), anchor=MSO_ANCHOR.TOP, name="closing-hero")

priorities = [
    ("ƯU TIÊN 01", "Tái lập đối chứng khớp\ngiao thức bài gốc trên cùng ảnh"),
    ("ƯU TIÊN 02", "Ablation độc lập SRM,\nGating, KD trên nhiều seed"),
    ("ƯU TIÊN 03", "Đồng bộ chuẩn hóa & cải thiện\nnhóm Tự hồi quy / FPR ngoài tập"),
]
for i, (eyeb, body) in enumerate(priorities):
    px = Inches(1.15 + i * 3.78)
    add_rounded_box(sl, px, Inches(3.65), Inches(3.48), Inches(1.68),
                    fill_color=C_NAVY_CARD, border_color=C_NAVY_BORDER, corner_radius_in=0.12)
    add_multi_para(sl, [
        (eyeb, Pt(10.5), True, C_TEAL_LIGHT, Pt(8), PP_ALIGN.CENTER, 80),
        (body, Pt(14.5), True, C_WHITE, Pt(0), PP_ALIGN.CENTER, None),
    ], left=px + Inches(0.2), top=Inches(3.85), width=Inches(3.08), height=Inches(1.30), anchor=MSO_ANCHOR.MIDDLE)

add_text(sl, "CẢM ƠN HỘI ĐỒNG VÀ CÁC BẠN ĐÃ LẮNG NGHE  ·  THẢO LUẬN & HỎI ĐÁP (Q&A)",
         left=Inches(0.75), top=Inches(5.85), width=Inches(11.83), height=Inches(0.4),
         size=Pt(12), bold=True, color=C_ORANGE_BAR, align=PP_ALIGN.CENTER, tracking=90)
add_text(sl, "LeeVHoangtk3/fatformer-xla   ·   Slide 29 / 29",
         left=Inches(0.75), top=Inches(6.75), width=Inches(11.83), height=Inches(0.32),
         size=Pt(11), color=C_MUTED, align=PP_ALIGN.CENTER)


# ─── Lưu file ─────────────────────────────────────────────────────────────────
prs.save(OUT_PATH)
print("DONE: Saved to", OUT_PATH)
print("Total slides:", len(prs.slides))
