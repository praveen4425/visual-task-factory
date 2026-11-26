"""
Form rendering engine using Pillow, FreeType, and HarfBuzz.
Renders 3 distinct bilingual (Hindi + English) form layouts and records exact bounding boxes.
"""

import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple
import unicodedata
import freetype
import numpy as np
from PIL import Image, ImageDraw
import uharfbuzz as hb


def _get_char_script(char: str) -> str:
    cp = ord(char)
    if 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:
        return "Deva"
    elif "LATIN" in unicodedata.name(char, "") or char.isascii():
        return "Latn"
    return "Common"


def _split_into_script_runs(text: str) -> List[Tuple[str, str]]:
    """Split text into continuous runs of specific scripts (Devanagari vs Latin)."""
    runs = []
    curr_script = None
    curr_chars: List[str] = []

    for c in text:
        s = _get_char_script(c)
        if s == "Common":
            curr_chars.append(c)
        else:
            if curr_script is None:
                curr_script = s
                curr_chars.append(c)
            elif curr_script == s:
                curr_chars.append(c)
            else:
                # Script changed
                runs.append(("".join(curr_chars), curr_script))
                curr_script = s
                curr_chars = [c]

    if curr_chars:
        runs.append(("".join(curr_chars), curr_script or "Latn"))
    return runs


class TextRenderer:
    """Renders complex Devanagari and Latin script text with accurate script-aware HarfBuzz shaping."""

    def __init__(self, font_path: str):
        self.font_path = font_path
        with open(font_path, "rb") as f:
            self.font_data = f.read()

        self.hb_face = hb.Face(self.font_data)
        self.hb_font = hb.Font(self.hb_face)
        self.ft_face = freetype.Face(font_path)

    def render(
        self,
        text: str,
        size: int = 18,
        bold: bool = False,
        color: Tuple[int, int, int] = (20, 20, 20),
    ) -> Image.Image:
        """Render shaped bilingual text to a transparent RGBA image."""
        self.ft_face.set_char_size(size * 64, 0, 96, 96)
        scale = (size * 96 / 72) / self.hb_face.upem

        runs = _split_into_script_runs(text)
        all_glyphs = []
        total_w = 0.0

        for run_text, script in runs:
            buf = hb.Buffer()
            buf.add_str(run_text)
            buf.script = script
            buf.direction = "ltr"
            buf.language = "hi" if script == "Deva" else "en"
            hb.shape(self.hb_font, buf)

            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                all_glyphs.append((info, pos, scale))
                total_w += pos.x_advance * scale

        total_width = int(total_w + 30)
        total_height = int(size * 2.3)
        img = Image.new("RGBA", (max(total_width, 1), max(total_height, 1)), (255, 255, 255, 0))

        pen_x = 0
        pen_y = int(size * 1.4)

        for info, pos, scale in all_glyphs:
            self.ft_face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
            bitmap = self.ft_face.glyph.bitmap
            x = int(pen_x + pos.x_offset * scale + self.ft_face.glyph.bitmap_left)
            y = int(pen_y - pos.y_offset * scale - self.ft_face.glyph.bitmap_top)

            if bitmap.width > 0 and bitmap.rows > 0:
                glyph_arr = np.array(bitmap.buffer, dtype=np.uint8).reshape(
                    (bitmap.rows, bitmap.width)
                )
                glyph_img = Image.fromarray(glyph_arr, mode="L")
                colored = Image.new("RGBA", (bitmap.width, bitmap.rows), color + (255,))
                colored.putalpha(glyph_img)
                img.paste(colored, (x, y), colored)
                if bold:
                    img.paste(colored, (x + 1, y), colored)

            pen_x += pos.x_advance * scale

        bbox = img.getbbox()
        if bbox:
            return img.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
        return img


def _draw_signature(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], seed_val: int):
    """Draw a realistic synthetic cursive signature scribble inside the signature box."""
    import random

    rng = random.Random(seed_val)
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * 0.10)
    pad_y = int((y2 - y1) * 0.18)

    start_x = x1 + pad_x
    end_x = x2 - pad_x
    mid_y = (y1 + y2) // 2

    points: List[Tuple[int, int]] = []
    curr_x = float(start_x)
    curr_y = float(mid_y + rng.randint(-4, 4))
    points.append((int(curr_x), int(curr_y)))

    num_strokes = rng.randint(8, 12)
    step_x = (end_x - start_x) / num_strokes

    for i in range(num_strokes):
        curr_x += step_x * rng.uniform(0.7, 1.3)
        if i % 3 == 0:
            dy = rng.uniform(-16, -7)
        elif i % 3 == 1:
            dy = rng.uniform(6, 14)
        else:
            dy = rng.uniform(-5, 5)

        curr_y = mid_y + dy
        curr_y = max(y1 + pad_y, min(y2 - pad_y, curr_y))
        points.append((int(curr_x), int(curr_y)))

    flourish_start_x = start_x + rng.randint(0, 15)
    flourish_end_x = min(end_x + 10, x2 - 8)
    flourish_y = min(y2 - 10, mid_y + 16)
    flourish_points = [
        (flourish_start_x, flourish_y - 2),
        (int((flourish_start_x + flourish_end_x) / 2), flourish_y + 4),
        (flourish_end_x, flourish_y - 1),
    ]

    ink_color = rng.choice([(18, 32, 85), (12, 18, 65), (28, 28, 35)])
    draw.line(points, fill=ink_color, width=2, joint="curve")
    draw.line(flourish_points, fill=ink_color, width=2, joint="curve")


def _draw_checkbox(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    size: int = 18,
    ticked: bool = False
) -> Tuple[int, int, int, int]:
    """Draw a single checkbox box and checkmark if ticked."""
    box = (x, y, x + size, y + size)
    draw.rectangle(box, outline=(50, 50, 50), width=2, fill=(255, 255, 255))
    if ticked:
        p1 = (x + 3, y + int(size * 0.55))
        p2 = (x + int(size * 0.42), y + size - 3)
        p3 = (x + size - 2, y + 3)
        draw.line([p1, p2, p3], fill=(15, 75, 160), width=2, joint="curve")
    return box


CHECKBOX_BILINGUAL = {
    "Bonafide Student Certificate": "Bonafide Student Certificate / अध्ययन प्रमाण पत्र",
    "Income Affidavit Enclosed": "Income Affidavit Enclosed / आय घोषणा पत्र",
    "Previous Year Marksheet": "Previous Year Marksheet / पूर्व वर्ष की अंकतालिका",
    "Hostel Residence Proof": "Hostel Residence Proof / छात्रावास निवास प्रमाण",
}


def _get_shuffled_fields(seed: int) -> List[str]:
    """Deterministically shuffle the 6 main field keys using the sample seed."""
    keys = [
        "father_name",
        "category",
        "date_of_application",
        "annual_income",
        "bank_name",
        "account_holder_name",
    ]
    rng = random.Random(seed)
    rng.shuffle(keys)
    return keys


def _get_field_render_info(key: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Helper returning labels and formatting for any of the 6 main fields."""
    if key == "father_name":
        return {
            "key": "father_name",
            "label_grid": "Father's Name / पिता का नाम:",
            "label_table": "Father's Name / पिता का नाम",
            "label_card": "Father's Name / पिता का नाम:",
            "val_str": str(data["father_name"]),
            "bold": False,
            "color": (10, 10, 10),
            "table_color": (15, 23, 42),
            "card_color": (17, 24, 39),
        }
    elif key == "category":
        return {
            "key": "category",
            "label_grid": "Category / श्रेणी:",
            "label_table": "Category / श्रेणी",
            "label_card": "Category / श्रेणी:",
            "val_str": str(data["category"]),
            "bold": True,
            "color": (180, 20, 20),
            "table_color": (15, 23, 42),
            "card_color": (185, 28, 28),
        }
    elif key == "date_of_application":
        return {
            "key": "date_of_application",
            "label_grid": "Application Date / आवेदन तिथि:",
            "label_table": "Date of Application / आवेदन तिथि",
            "label_card": "Date of Application / आवेदन तिथि:",
            "val_str": str(data["date_of_application"]),
            "bold": False,
            "color": (10, 10, 10),
            "table_color": (15, 23, 42),
            "card_color": (17, 24, 39),
        }
    elif key == "annual_income":
        return {
            "key": "annual_income",
            "label_grid": "Annual Income / वार्षिक आय:",
            "label_table": "Annual Income / वार्षिक आय",
            "label_card": "Annual Income / वार्षिक आय:",
            "val_str": str(data["annual_income"]),
            "bold": True,
            "color": (10, 80, 20),
            "table_color": (15, 23, 42),
            "card_color": (4, 120, 87),
        }
    elif key == "bank_name":
        return {
            "key": "bank_name",
            "label_grid": "Bank Name / बैंक का नाम:",
            "label_table": "Designated Bank / बैंक का नाम",
            "label_card": "Designated Bank / अधिकृत बैंक:",
            "val_str": str(data["bank_name"]),
            "bold": False,
            "color": (10, 10, 10),
            "table_color": (15, 23, 42),
            "card_color": (17, 24, 39),
        }
    elif key == "account_holder_name":
        return {
            "key": "account_holder_name",
            "label_grid": "Account Holder / खाता धारक का नाम:",
            "label_table": "Account Holder Name / खाता धारक का नाम",
            "label_card": "Account Holder / खाता धारक:",
            "val_str": str(data["account_holder_name"]),
            "bold": False,
            "color": (10, 10, 10),
            "table_color": (15, 23, 42),
            "card_color": (17, 24, 39),
        }
    raise ValueError(f"Unknown field key: {key}")


def _render_layout_1(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    renderer: TextRenderer,
    data: Dict[str, Any],
    seed: int = 1000,
) -> Dict[str, Any]:
    """Layout 1: Classic Boxed Grid Form."""
    w, h = canvas.size
    bboxes: Dict[str, Any] = {}

    draw.rectangle([(25, 25), (w - 25, h - 25)], outline=(40, 40, 40), width=2)
    draw.rectangle([(30, 30), (w - 30, h - 30)], outline=(120, 120, 120), width=1)

    draw.rectangle([(45, 45), (w - 45, 140)], fill=(248, 250, 252), outline=(60, 60, 60), width=2)
    t1 = renderer.render("PRAGATI SCHOLARSHIP FOUNDATION / प्रगति छात्रवृत्ति न्यास", size=22, bold=True, color=(10, 40, 90))
    canvas.paste(t1, ((w - t1.width) // 2, 55), t1)

    t2 = renderer.render("MERIT ASSISTANCE APPLICATION / मेधा सहायता आवेदन प्रपत्र", size=17, bold=True, color=(40, 40, 40))
    canvas.paste(t2, ((w - t2.width) // 2, 90), t2)

    t3 = renderer.render("Application Year: 2026-27 | Non-Government Fictional Aid Scheme", size=13, color=(100, 100, 100))
    canvas.paste(t3, ((w - t3.width) // 2, 118), t3)

    sec1_y = 160
    draw.rectangle([(45, sec1_y), (w - 45, sec1_y + 30)], fill=(235, 240, 248), outline=(60, 60, 60), width=1)
    s1_title = renderer.render("1. Applicant & General Particulars / आवेदक एवं सामान्य विवरण", size=15, bold=True, color=(15, 35, 75))
    canvas.paste(s1_title, (55, sec1_y + 5), s1_title)

    grid1_top = sec1_y + 35
    grid1_height = 200
    draw.rectangle([(45, grid1_top), (w - 45, grid1_top + grid1_height)], outline=(100, 100, 100), width=1)

    val_x = 410

    # Shuffled field keys for layout slots
    shuffled_keys = _get_shuffled_fields(seed)

    # Row 1: Applicant Name (Always top of column)
    r1_y = grid1_top + 14
    lbl1 = renderer.render("Applicant Name / आवेदक का नाम:", size=15, bold=True)
    canvas.paste(lbl1, (60, r1_y), lbl1)
    val1 = renderer.render(data["applicant_name"], size=16, bold=False, color=(10, 10, 10))
    canvas.paste(val1, (val_x, r1_y), val1)
    bboxes["applicant_name"] = [val_x, r1_y, val_x + val1.width, r1_y + val1.height]

    # Grid 1 Rows 2, 3, 4: Shuffled keys 0, 1, 2
    grid1_ys = [grid1_top + 62, grid1_top + 110, grid1_top + 158]
    for k, row_y in zip(shuffled_keys[:3], grid1_ys):
        info = _get_field_render_info(k, data)
        lbl = renderer.render(info["label_grid"], size=15, bold=True)
        canvas.paste(lbl, (60, row_y), lbl)
        val = renderer.render(info["val_str"], size=16, bold=info["bold"], color=info["color"])
        canvas.paste(val, (val_x, row_y), val)
        bboxes[k] = [val_x, row_y, val_x + val.width, row_y + val.height]

    # Section 2: Financial & Additional Particulars
    sec2_y = grid1_top + grid1_height + 25
    draw.rectangle([(45, sec2_y), (w - 45, sec2_y + 30)], fill=(235, 240, 248), outline=(60, 60, 60), width=1)
    s2_title = renderer.render("2. Additional Particulars / अतिरिक्त विवरण", size=15, bold=True, color=(15, 35, 75))
    canvas.paste(s2_title, (55, sec2_y + 5), s2_title)

    grid2_top = sec2_y + 35
    grid2_height = 150
    draw.rectangle([(45, grid2_top), (w - 45, grid2_top + grid2_height)], outline=(100, 100, 100), width=1)

    val2_x = 410

    # Grid 2 Rows 1, 2, 3: Shuffled keys 3, 4, 5
    grid2_ys = [grid2_top + 14, grid2_top + 60, grid2_top + 106]
    for k, row_y in zip(shuffled_keys[3:], grid2_ys):
        info = _get_field_render_info(k, data)
        lbl = renderer.render(info["label_grid"], size=15, bold=True)
        canvas.paste(lbl, (60, row_y), lbl)
        val = renderer.render(info["val_str"], size=16, bold=info["bold"], color=info["color"])
        canvas.paste(val, (val2_x, row_y), val)
        bboxes[k] = [val2_x, row_y, val2_x + val.width, row_y + val.height]

    # Section 3: Checkboxes (2x2 Grid)
    sec3_y = grid2_top + grid2_height + 25
    draw.rectangle([(45, sec3_y), (w - 45, sec3_y + 30)], fill=(235, 240, 248), outline=(60, 60, 60), width=1)
    s3_title = renderer.render("3. Enclosed Documents Checklist / संलग्न दस्तावेज जांच सूची", size=15, bold=True, color=(15, 35, 75))
    canvas.paste(s3_title, (55, sec3_y + 5), s3_title)

    cb_dict: Dict[str, Any] = {}
    items = list(data["checkboxes"].items())
    cb_positions = [
        (65, sec3_y + 45),
        (510, sec3_y + 45),
        (65, sec3_y + 85),
        (510, sec3_y + 85),
    ]

    for (name, ticked), (cx, cy) in zip(items, cb_positions):
        c_box = _draw_checkbox(draw, cx, cy, size=18, ticked=ticked)
        bilingual_label = CHECKBOX_BILINGUAL.get(name, name)
        c_lbl = renderer.render(bilingual_label, size=13, color=(30, 30, 30))
        canvas.paste(c_lbl, (cx + 26, cy - 2), c_lbl)
        cb_dict[name] = {
            "box": list(c_box),
            "ticked": ticked,
            "label_box": [cx + 26, cy - 2, cx + 26 + c_lbl.width, cy - 2 + c_lbl.height],
        }

    bboxes["checkboxes"] = cb_dict

    # Section 4: Signature Area
    sig_area_y = sec3_y + 135
    draw.line([(45, sig_area_y), (w - 45, sig_area_y)], fill=(180, 180, 180), width=1)

    dec_txt = renderer.render("Declaration: I hereby declare that all synthetic information provided is true and accurate.", size=12, color=(90, 90, 90))
    canvas.paste(dec_txt, (50, sig_area_y + 10), dec_txt)

    sig_w, sig_h = 240, 75
    sig_x1 = w - 80 - sig_w
    sig_y1 = sig_area_y + 35
    sig_x2 = sig_x1 + sig_w
    sig_y2 = sig_y1 + sig_h
    sig_box = (sig_x1, sig_y1, sig_x2, sig_y2)

    draw.rectangle(sig_box, outline=(60, 60, 60), width=2, fill=(255, 255, 255))
    sig_lbl = renderer.render("Applicant Signature / आवेदक के हस्ताक्षर", size=13, color=(80, 80, 80))
    canvas.paste(sig_lbl, (sig_x1 + (sig_w - sig_lbl.width) // 2, sig_y2 + 6), sig_lbl)

    bboxes["signature_box"] = [sig_x1, sig_y1, sig_x2, sig_y2]
    bboxes["signature_present"] = data["signature_present"]

    if data["signature_present"]:
        _draw_signature(draw, sig_box, seed_val=hash(data["applicant_name"]) & 0x7FFFFFFF)

    return bboxes


def _render_layout_2(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    renderer: TextRenderer,
    data: Dict[str, Any],
    seed: int = 1000,
) -> Dict[str, Any]:
    """Layout 2: Tabular Ledger Form."""
    w, h = canvas.size
    bboxes: Dict[str, Any] = {}

    # Header full width banner
    draw.rectangle([(0, 0), (w, 130)], fill=(30, 41, 59))
    t1 = renderer.render("PRAGATI MERIT AID PROGRAM / प्रगति मेधा सहायता कार्यक्रम", size=22, bold=True, color=(255, 255, 255))
    canvas.paste(t1, ((w - t1.width) // 2, 30), t1)

    t2 = renderer.render("OFFICIAL BENEFIT RECORD / अधिकृत हितलाभ अभिलेख - FORM B-2026", size=16, color=(203, 213, 225))
    canvas.paste(t2, ((w - t2.width) // 2, 75), t2)

    start_y = 155
    table_left = 50
    table_right = w - 50
    col_split = 430

    shuffled_keys = _get_shuffled_fields(seed)

    # Table 1: Personal Particulars (4 rows)
    draw.rectangle([(table_left, start_y), (table_right, start_y + 32)], fill=(241, 245, 249), outline=(51, 65, 85), width=1)
    sec_lbl1 = renderer.render("PART I: APPLICANT IDENTIFICATION / भाग 1: आवेदक पहचान", size=15, bold=True, color=(15, 23, 42))
    canvas.paste(sec_lbl1, (table_left + 15, start_y + 6), sec_lbl1)

    curr_y = start_y + 32
    row_height = 46

    # Row 1: Applicant Name
    draw.rectangle([(table_left, curr_y), (table_right, curr_y + row_height)], outline=(148, 163, 184), width=1)
    draw.line([(col_split, curr_y), (col_split, curr_y + row_height)], fill=(148, 163, 184), width=1)
    lbl_img = renderer.render("Applicant Name / आवेदक का नाम", size=14, bold=True, color=(51, 65, 85))
    canvas.paste(lbl_img, (table_left + 15, curr_y + 11), lbl_img)
    val_img = renderer.render(data["applicant_name"], size=15, bold=False, color=(15, 23, 42))
    vx, vy = col_split + 20, curr_y + 11
    canvas.paste(val_img, (vx, vy), val_img)
    bboxes["applicant_name"] = [vx, vy, vx + val_img.width, vy + val_img.height]
    curr_y += row_height

    # Rows 2..4: Shuffled keys 0, 1, 2
    for k in shuffled_keys[:3]:
        info = _get_field_render_info(k, data)
        draw.rectangle([(table_left, curr_y), (table_right, curr_y + row_height)], outline=(148, 163, 184), width=1)
        draw.line([(col_split, curr_y), (col_split, curr_y + row_height)], fill=(148, 163, 184), width=1)
        lbl_img = renderer.render(info["label_table"], size=14, bold=True, color=(51, 65, 85))
        canvas.paste(lbl_img, (table_left + 15, curr_y + 11), lbl_img)
        val_img = renderer.render(info["val_str"], size=15, bold=info["bold"], color=info["table_color"])
        vx, vy = col_split + 20, curr_y + 11
        canvas.paste(val_img, (vx, vy), val_img)
        bboxes[k] = [vx, vy, vx + val_img.width, vy + val_img.height]
        curr_y += row_height

    # Table 2: Financial & Additional Details (3 rows)
    curr_y += 25
    draw.rectangle([(table_left, curr_y), (table_right, curr_y + 32)], fill=(241, 245, 249), outline=(51, 65, 85), width=1)
    sec_lbl2 = renderer.render("PART II: BANKING & ADDITIONAL DETAILS / भाग 2: बैंक एवं विवरण", size=15, bold=True, color=(15, 23, 42))
    canvas.paste(sec_lbl2, (table_left + 15, curr_y + 6), sec_lbl2)

    curr_y += 32
    for k in shuffled_keys[3:]:
        info = _get_field_render_info(k, data)
        draw.rectangle([(table_left, curr_y), (table_right, curr_y + row_height)], outline=(148, 163, 184), width=1)
        draw.line([(col_split, curr_y), (col_split, curr_y + row_height)], fill=(148, 163, 184), width=1)
        lbl_img = renderer.render(info["label_table"], size=14, bold=True, color=(51, 65, 85))
        canvas.paste(lbl_img, (table_left + 15, curr_y + 11), lbl_img)
        val_img = renderer.render(info["val_str"], size=15, bold=info["bold"], color=info["table_color"])
        vx, vy = col_split + 20, curr_y + 11
        canvas.paste(val_img, (vx, vy), val_img)
        bboxes[k] = [vx, vy, vx + val_img.width, vy + val_img.height]
        curr_y += row_height

    # Checkboxes: Vertical Checklist
    curr_y += 25
    draw.rectangle([(table_left, curr_y), (table_right, curr_y + 32)], fill=(241, 245, 249), outline=(51, 65, 85), width=1)
    sec_lbl3 = renderer.render("PART III: ENCLOSED DOCUMENTS STATUS / भाग 3: संलग्न दस्तावेज स्थिति", size=15, bold=True, color=(15, 23, 42))
    canvas.paste(sec_lbl3, (table_left + 15, curr_y + 6), sec_lbl3)

    curr_y += 32
    cb_dict: Dict[str, Any] = {}
    items = list(data["checkboxes"].items())

    for idx, (name, ticked) in enumerate(items):
        draw.rectangle([(table_left, curr_y), (table_right, curr_y + 40)], outline=(203, 213, 225), width=1)
        c_box = _draw_checkbox(draw, table_left + 25, curr_y + 10, size=20, ticked=ticked)

        bilingual_label = CHECKBOX_BILINGUAL.get(name, name)
        status_text = "Verified / संलग्न" if ticked else "Not Attached / संलग्न नहीं"
        lbl_img = renderer.render(f"{idx+1}. {bilingual_label}", size=14, color=(30, 41, 59))
        canvas.paste(lbl_img, (table_left + 65, curr_y + 9), lbl_img)

        stat_img = renderer.render(f"[{status_text}]", size=13, color=(16, 185, 129) if ticked else (156, 163, 175))
        canvas.paste(stat_img, (table_right - stat_img.width - 25, curr_y + 10), stat_img)

        cb_dict[name] = {
            "box": list(c_box),
            "ticked": ticked,
            "label_box": [table_left + 65, curr_y + 9, table_left + 65 + lbl_img.width, curr_y + 9 + lbl_img.height],
        }
        curr_y += 40

    bboxes["checkboxes"] = cb_dict

    # Signature Area: Bottom Center
    curr_y += 35
    sig_w, sig_h = 260, 80
    sig_x1 = (w - sig_w) // 2
    sig_y1 = curr_y
    sig_x2 = sig_x1 + sig_w
    sig_y2 = sig_y1 + sig_h
    sig_box = (sig_x1, sig_y1, sig_x2, sig_y2)

    draw.rectangle(sig_box, outline=(15, 23, 42), width=2, fill=(255, 255, 255))
    sig_caption = renderer.render("APPLICANT SIGNATURE / आवेदक हस्ताक्षर", size=13, bold=True, color=(71, 85, 105))
    canvas.paste(sig_caption, ((w - sig_caption.width) // 2, sig_y2 + 8), sig_caption)

    bboxes["signature_box"] = [sig_x1, sig_y1, sig_x2, sig_y2]
    bboxes["signature_present"] = data["signature_present"]

    if data["signature_present"]:
        _draw_signature(draw, sig_box, seed_val=hash(data["applicant_name"] + "2") & 0x7FFFFFFF)

    return bboxes


def _render_layout_3(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    renderer: TextRenderer,
    data: Dict[str, Any],
    seed: int = 1000,
) -> Dict[str, Any]:
    """Layout 3: Modern Card-Based Two-Column Form."""
    w, h = canvas.size
    bboxes: Dict[str, Any] = {}

    # Header Card
    draw.rectangle([(40, 35), (w - 40, 145)], fill=(255, 255, 255), outline=(200, 200, 200), width=2)
    t1 = renderer.render("PRAGATI HIGHER EDUCATION AID / प्रगति उच्च शिक्षा सहायता", size=18, bold=True, color=(17, 24, 39))
    canvas.paste(t1, (55, 48), t1)

    t2 = renderer.render("STUDENT ENROLLMENT FORM / छात्र नामांकन प्रपत्र", size=15, color=(75, 85, 99))
    canvas.paste(t2, (55, 85), t2)

    draw.rectangle([(w - 280, 50), (w - 60, 130)], fill=(249, 250, 251), outline=(209, 213, 219), width=1)
    ref_title = renderer.render("Form Ref / प्रपत्र संख्या:", size=13, color=(107, 114, 128))
    canvas.paste(ref_title, (w - 265, 60), ref_title)
    ref_val = renderer.render(f"PGF-2026-{(hash(data['applicant_name']) % 90000) + 10000}", size=14, bold=True, color=(17, 24, 39))
    canvas.paste(ref_val, (w - 265, 85), ref_val)

    card_y = 165
    card_h = 320
    card_w = (w - 100) // 2
    left_x = 40
    right_x = left_x + card_w + 20

    shuffled_keys = _get_shuffled_fields(seed)

    # Left Card: Personal Profile (Applicant Name + Shuffled keys 0, 1, 2)
    draw.rectangle([(left_x, card_y), (left_x + card_w, card_y + card_h)], fill=(250, 250, 250), outline=(209, 213, 219), width=1)
    draw.rectangle([(left_x, card_y), (left_x + card_w, card_y + 36)], fill=(229, 231, 235), outline=(209, 213, 219), width=1)
    c1_title = renderer.render("Personal Profile / व्यक्तिगत विवरण", size=15, bold=True, color=(31, 41, 55))
    canvas.paste(c1_title, (left_x + 15, card_y + 8), c1_title)

    # Row 1: Applicant Name
    f1_y = card_y + 50
    lbl1 = renderer.render("Applicant Name / आवेदक का नाम:", size=13, color=(75, 85, 99))
    canvas.paste(lbl1, (left_x + 15, f1_y), lbl1)
    val1 = renderer.render(data["applicant_name"], size=15, bold=True, color=(17, 24, 39))
    v1_x, v1_y = left_x + 15, f1_y + 22
    canvas.paste(val1, (v1_x, v1_y), val1)
    bboxes["applicant_name"] = [v1_x, v1_y, v1_x + val1.width, v1_y + val1.height]

    # Rows 2, 3, 4: Shuffled keys 0, 1, 2
    left_ys = [f1_y + 65, f1_y + 130, f1_y + 195]
    for k, fy in zip(shuffled_keys[:3], left_ys):
        info = _get_field_render_info(k, data)
        lbl = renderer.render(info["label_card"], size=13, color=(75, 85, 99))
        canvas.paste(lbl, (left_x + 15, fy), lbl)
        val = renderer.render(info["val_str"], size=15, bold=info["bold"], color=info["card_color"])
        vx, vy = left_x + 15, fy + 22
        canvas.paste(val, (vx, vy), val)
        bboxes[k] = [vx, vy, vx + val.width, vy + val.height]

    # Right Card: Finance & Details (Shuffled keys 3, 4, 5)
    draw.rectangle([(right_x, card_y), (right_x + card_w, card_y + card_h)], fill=(250, 250, 250), outline=(209, 213, 219), width=1)
    draw.rectangle([(right_x, card_y), (right_x + card_w, card_y + 36)], fill=(229, 231, 235), outline=(209, 213, 219), width=1)
    c2_title = renderer.render("Finance & Bank / वित्त एवं बैंक", size=15, bold=True, color=(31, 41, 55))
    canvas.paste(c2_title, (right_x + 15, card_y + 8), c2_title)

    right_ys = [card_y + 50, card_y + 120, card_y + 190]
    for k, rfy in zip(shuffled_keys[3:], right_ys):
        info = _get_field_render_info(k, data)
        lbl = renderer.render(info["label_card"], size=13, color=(75, 85, 99))
        canvas.paste(lbl, (right_x + 15, rfy), lbl)
        val = renderer.render(info["val_str"], size=15, bold=info["bold"], color=info["card_color"])
        vx, vy = right_x + 15, rfy + 22
        canvas.paste(val, (vx, vy), val)
        bboxes[k] = [vx, vy, vx + val.width, vy + val.height]

    # Bottom Full Width Card: Signature (left) & Checklist (right)
    bottom_y = card_y + card_h + 25
    bottom_h = 240
    draw.rectangle([(40, bottom_y), (w - 40, bottom_y + bottom_h)], fill=(255, 255, 255), outline=(209, 213, 219), width=1)
    draw.rectangle([(40, bottom_y), (w - 40, bottom_y + 34)], fill=(243, 244, 246), outline=(209, 213, 219), width=1)
    c3_title = renderer.render("Applicant Endorsement & Document Checklist / आवेदक पृष्ठांकन एवं दस्तावेज चेकलिस्ट", size=15, bold=True, color=(31, 41, 55))
    canvas.paste(c3_title, (55, bottom_y + 8), c3_title)

    # Signature box on left half (bottom-left)
    sig_w, sig_h = 240, 85
    sig_x1 = 70
    sig_y1 = bottom_y + 80
    sig_x2 = sig_x1 + sig_w
    sig_y2 = sig_y1 + sig_h
    sig_box = (sig_x1, sig_y1, sig_x2, sig_y2)

    draw.rectangle(sig_box, outline=(75, 85, 99), width=1, fill=(255, 255, 255))
    sig_lbl = renderer.render("Applicant Signature / आवेदक के हस्ताक्षर", size=13, bold=True, color=(107, 114, 128))
    canvas.paste(sig_lbl, (sig_x1 + (sig_w - sig_lbl.width) // 2, sig_y1 - 24), sig_lbl)

    bboxes["signature_box"] = [sig_x1, sig_y1, sig_x2, sig_y2]
    bboxes["signature_present"] = data["signature_present"]

    if data["signature_present"]:
        _draw_signature(draw, sig_box, seed_val=hash(data["applicant_name"] + "3") & 0x7FFFFFFF)

    # Divider line
    draw.line([(w // 2 - 20, bottom_y + 45), (w // 2 - 20, bottom_y + bottom_h - 15)], fill=(229, 231, 235), width=1)

    # Checkboxes on right half
    cb_dict: Dict[str, Any] = {}
    items = list(data["checkboxes"].items())
    cb_y = bottom_y + 50
    start_cb_x = w // 2 + 10
    for name, ticked in items:
        c_box = _draw_checkbox(draw, start_cb_x, cb_y + 2, size=18, ticked=ticked)
        bilingual_label = CHECKBOX_BILINGUAL.get(name, name)
        c_lbl = renderer.render(bilingual_label, size=12, color=(31, 41, 55))
        canvas.paste(c_lbl, (start_cb_x + 26, cb_y), c_lbl)
        cb_dict[name] = {
            "box": list(c_box),
            "ticked": ticked,
            "label_box": [start_cb_x + 26, cb_y, start_cb_x + 26 + c_lbl.width, cb_y + c_lbl.height],
        }
        cb_y += 38

    bboxes["checkboxes"] = cb_dict

    return bboxes


_RENDERER = None


def get_renderer() -> TextRenderer:
    global _RENDERER
    if _RENDERER is None:
        font_path = Path("D:/visual-task-factory/assets/fonts/NotoSansDevanagari-VF.ttf")
        if not font_path.exists():
            font_path = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "NotoSansDevanagari-VF.ttf"
        _RENDERER = TextRenderer(str(font_path))
    return _RENDERER


def render_form(
    data: Dict[str, Any],
    layout_id: int,
    out_path: str,
    seed: Optional[int] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Renders a synthetic bilingual benefit form using Pillow.
    - layout_id: 1, 2, or 3
    - out_path: output path for the rendered image (.png)
    - seed: sample seed for deterministic field shuffling
    Saves the image to out_path and bounding boxes to out_path.json.
    Returns (image, bboxes).
    """
    renderer = get_renderer()

    if seed is None:
        seed = data.get("seed")
    if seed is None:
        seed = hash(data.get("applicant_name", "seed")) & 0x7FFFFFFF

    canvas = Image.new("RGB", (1000, 1400), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    if layout_id == 1:
        bboxes = _render_layout_1(canvas, draw, renderer, data, seed=seed)
    elif layout_id == 2:
        bboxes = _render_layout_2(canvas, draw, renderer, data, seed=seed)
    elif layout_id == 3:
        bboxes = _render_layout_3(canvas, draw, renderer, data, seed=seed)
    else:
        raise ValueError(f"Unknown layout_id {layout_id}. Supported layouts: 1, 2, 3.")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)

    bbox_path = out_p.with_suffix(".json")
    with open(bbox_path, "w", encoding="utf-8") as f:
        json.dump(bboxes, f, indent=2, ensure_ascii=False)

    return canvas, bboxes
