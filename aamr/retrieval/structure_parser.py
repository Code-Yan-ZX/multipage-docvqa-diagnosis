import re
from dataclasses import dataclass

import fitz


@dataclass
class ParsedBlock:
    page_id: int
    block_id: str
    bbox: list[float]
    text: str
    block_type: str
    font_size: float


def _classify_block(text: str, y0: float, page_height: float, font_size: float) -> str:
    t = (text or "").strip()
    t_lower = t.lower()
    words = t_lower.split()
    num_tokens = len(words)

    table_like = bool(re.search(r"\btable\b|\btotal\b|\bmean\b|\bmedian\b|\b%\b", t_lower))
    has_many_numbers = len(re.findall(r"\d", t_lower)) >= max(4, num_tokens // 3)
    figure_like = bool(re.search(r"\bfigure\b|\bfig\.\b|\bchart\b|\bgraph\b|\bcaption\b", t_lower))

    if figure_like:
        return "figure_caption"
    if table_like or has_many_numbers:
        return "table"

    # Heuristic title detection: top area + larger font + short line.
    if y0 < page_height * 0.22 and num_tokens <= 20 and (font_size >= 11.5 or t.isupper()):
        return "title"

    return "body"


def parse_pdf_blocks(pdf_path: str) -> dict[int, list[ParsedBlock]]:
    doc = fitz.open(pdf_path)
    out = {}

    for page_idx in range(doc.page_count):
        page = doc.load_page(page_idx)
        pdict = page.get_text("dict")
        page_height = float(page.rect.height)
        page_blocks = []
        block_seq = 0

        for b in pdict.get("blocks", []):
            btype = b.get("type", 0)
            if btype != 0:
                continue
            lines = b.get("lines", [])
            spans_text = []
            font_sizes = []
            for line in lines:
                for span in line.get("spans", []):
                    txt = span.get("text", "")
                    if txt:
                        spans_text.append(txt)
                    fs = span.get("size")
                    if isinstance(fs, (int, float)):
                        font_sizes.append(float(fs))

            text = " ".join(spans_text).strip()
            if not text:
                continue

            x0, y0, x1, y1 = [float(v) for v in b.get("bbox", [0, 0, 0, 0])]
            mean_font = sum(font_sizes) / len(font_sizes) if font_sizes else 10.0
            block_type = _classify_block(text, y0, page_height, mean_font)
            block_seq += 1
            page_blocks.append(
                ParsedBlock(
                    page_id=page_idx + 1,
                    block_id=f"b{page_idx + 1}_{block_seq}",
                    bbox=[x0, y0, x1, y1],
                    text=text,
                    block_type=block_type,
                    font_size=mean_font,
                )
            )

        out[page_idx + 1] = page_blocks

    doc.close()
    return out
