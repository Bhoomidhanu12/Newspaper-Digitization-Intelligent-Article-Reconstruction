"""Score the OCR and the article grouping against the text stored inside a digital PDF.

    python -m evaluation.evaluate paper.pdf results/ --config evaluation/free_press_2026_12_24.json

OCR: each text block of 100 or more characters is compared with the PDF characters inside the same box.
     Spaces are ignored, and quote and dash styles are treated as equal.
Grouping: a digital PDF stores the text of one story in sequence, starting at its reporter line. A story is
     correct when all of its text blocks are in one article and no other story shares that article.
"""
import argparse
import ctypes
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import pypdfium2.raw as raw
from rapidfuzz.distance import Levenshtein

from pipeline.grouping import group_articles, load_blocks


def read_chars(page, dpi):
    """Every character of a PDF page with its centre in image pixels and its font."""
    tp, height, k = page.get_textpage(), page.get_size()[1], dpi / 72
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    buf, flags, rows = ctypes.create_string_buffer(200), ctypes.c_int(), []
    for i in range(tp.count_chars()):
        raw.FPDFText_GetCharBox(tp, i, left, right, bottom, top)
        found = raw.FPDFText_GetFontInfo(tp, i, buf, 200, flags)
        rows.append((chr(raw.FPDFText_GetUnicode(tp, i)), (left.value + right.value) / 2 * k,
                     (height - (bottom.value + top.value) / 2) * k,
                     (buf.value.decode("latin1") if found else "") + str(round(raw.FPDFText_GetFontSize(tp, i), 1))))
    return pd.DataFrame(rows, columns=["char", "x", "y", "font"])


def normalise(text):
    text = unicodedata.normalize("NFKC", re.sub("[\ufffe\u00ad\x02]", "", text))
    for a, b in {"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "`": "₹", "●": "", "■": "", "•": ""}.items():
        text = text.replace(a, b)
    return re.sub(r"\s+", "", re.sub(r"-\s*\n\s*", "", re.sub(r"<[^>]+>", "", text)))


def score_ocr(chars, blocks):
    rows, xs, ys = [], chars.x.to_numpy().copy(), chars.y.to_numpy().copy()
    for i, c in enumerate(chars.char):            # spaces and line ends sit with the character before them
        if i and c in "\r\n ":
            xs[i], ys[i] = xs[i - 1], ys[i - 1]
    for b in blocks[blocks.label == "text"].itertuples():
        inside = (xs >= b.x1) & (xs <= b.x2) & (ys >= b.y1) & (ys <= b.y2)
        truth = normalise("".join(chars.char[inside]))
        if len(truth) >= 100:
            rows.append((len(truth), Levenshtein.distance(truth, normalise("" if pd.isna(b.text) else b.text))))
    return rows


def story_key(chars, blocks):
    """Map each text block to a story number, using the order of the text inside the PDF."""
    space = chars.char.str.isspace()
    font = chars.font.where(~space)
    body = font.value_counts().index[0]
    font = font.ffill().bfill()
    runs = [(a.font_.iloc[0] == body, a.index[0], a.index[-1] + 1, "".join(a.char))
            for _, a in chars.assign(font_=font).groupby((font != font.shift()).cumsum())]
    stories, current = [], None
    for i, (is_body, start, end, text) in enumerate(runs):
        if not is_body:
            continue
        before = "".join(r[3] for r in runs[max(0, i - 3):i] if not r[0])
        lines = [x.strip() for x in before.split("\n") if x.strip()]
        place = re.split(r"[|/]", lines[-1])[-1].strip() if lines else ""
        credit = len(lines) > 1 or bool(lines and re.search(r"[|/]", lines[-1]))
        subhead = len(lines) > 1 and lines[-2].isupper() and len(lines[-2]) > 4
        if place.isupper() and 3 < len(place) < 28 and credit and not subhead and not runs[i - 1][0] and len(text) > 60:
            current = [(start, end)]
            stories.append(current)
        elif current and i and not runs[i - 1][0] and len(runs[i - 1][3]) < 90 and runs[i - 1][1] == current[-1][1]:
            current.append((start, end))          # the same story continues after a short subheading
        else:
            current = None
    label = np.full(len(chars), -1)
    for n, parts in enumerate(stories):
        for start, end in parts:
            label[start:end] = n
    key = {}
    for b in blocks[blocks.label == "text"].itertuples():
        inside = (~space & chars.x.between(b.x1, b.x2) & chars.y.between(b.y1, b.y2)).to_numpy()
        if inside.sum() >= 25:
            story, count = Counter(label[inside]).most_common(1)[0]
            if story >= 0 and count / inside.sum() > 0.7:
                key[b.id] = int(story)
    return key


def score_grouping(key, table):
    article = {i: a for i, a in zip(table.id, table.art) if pd.notna(a)}
    members, sharing = {}, {}
    for block, story in key.items():
        members.setdefault(story, set()).add(article.get(block))
        sharing.setdefault(article.get(block), set()).add(story)
    exact = sum(len(a) == 1 and None not in a and len(sharing[next(iter(a))]) == 1 for a in members.values())
    return exact, len(members)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("results")
    ap.add_argument("--config", help="JSON with pages and stories to leave out")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--save", help="write the scores to this JSON file")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text()) if args.config else {}
    skip_ocr = {p["page"] for p in cfg.get("ocr_excluded", [])}
    skip_group = set(cfg.get("grouping_excluded_pages", []))
    bad = {(s["page"], s["story"]) for s in cfg.get("answer_key_errors", [])}

    pdf, ocr, grouping = pdfium.PdfDocument(args.pdf), [], []
    for file in sorted(Path(args.results).glob("p*/blocks.csv")):
        n = int(file.parent.name[1:])
        if n in skip_ocr and n in skip_group:
            continue
        chars, blocks = read_chars(pdf[n - 1], args.dpi), load_blocks(file)
        if n not in skip_ocr:
            rows = score_ocr(chars, blocks)
            if rows:
                ocr.append({"page": n, "characters": sum(r[0] for r in rows), "errors": sum(r[1] for r in rows),
                            "blocks": len(rows), "perfect_blocks": sum(r[1] == 0 for r in rows)})
        if n not in skip_group:
            key = story_key(chars, blocks)
            if len(set(key.values())) >= 2:
                key = {b: s for b, s in key.items() if (n, s) not in bad}
                _, table = group_articles(blocks, cv2.imread(str(file.parent / "page.png")))
                exact, total = score_grouping(key, table)
                grouping.append({"page": n, "stories": total, "exact": exact})

    chars, errors = sum(p["characters"] for p in ocr), sum(p["errors"] for p in ocr)
    exact, total = sum(p["exact"] for p in grouping), sum(p["stories"] for p in grouping)
    if chars:
        print(f"OCR: {100 * errors / chars:.2f}% character error rate ({errors} errors, {chars:,} characters, {len(ocr)} pages)")
    if total:
        print(f"Grouping: {exact} of {total} stories exact ({100 * exact / total:.1f}%, {len(grouping)} pages)")
    if args.save:
        Path(args.save).write_text(json.dumps({"ocr": ocr, "grouping": grouping}, indent=1))


if __name__ == "__main__":
    main()
