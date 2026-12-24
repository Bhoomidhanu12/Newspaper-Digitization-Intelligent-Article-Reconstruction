"""Group OCR blocks from a newspaper page into articles.

The rules use letter size, reporter lines, printed divider lines and column positions.
No GPU and no model are needed: the input is the OCR result plus the page image.
"""
import json, re
from difflib import SequenceMatcher
import cv2
import numpy as np
import pandas as pd

POINTER = re.compile(r"(?:\b[A-Z]{3,}\s*)?[»》>]+\s*PAGE\s*(\d+)|\W*\d?\s*Continued\s+on\W*P(?:age)?\W*(\d+)", re.I)
PICTURES = {"image", "chart"}
CAPTIONS = {"vision_footnote", "figure_title"}
SKIP = {"header", "header_image", "footer", "footer_image", "number"}


def similar(a, b):
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def letter_size(b):
    """Approximate letter size: square root of box area per character."""
    return ((b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) / max(len(b["text"]), 1)) ** 0.5


def x_overlap(a, b):
    """Shared width, as a part of the narrower box."""
    shared = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    return max(shared, 0) / max(min(a["x2"] - a["x1"], b["x2"] - b["x1"]), 1)


def is_byline(text):
    """True if the text ends with a place in capitals, such as 'Our Staff Reporter / INDORE'."""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if not lines:
        return False
    place = re.split(r"[|/]", lines[-1])[-1].strip()
    named = (len(lines) > 1 and not lines[-2].isupper()) or place != lines[-1]
    credit = re.search(r"\b(Reporter|News Service|Bureau|Agencies|Correspondent|PTI|IANS|ANI)\b", text)
    return bool((named and place.isupper() and 3 < len(place) < 28) or (credit and len(text.split()) <= 8))


NOTICE = re.compile(r"possession notice|e-?auction|sarfaesi|authori[sz]ed officer|demand notice|notice inviting|"
                    r"e-?tender|tender no|(?:regd|registered|corporate|zonal)\W+office|\bCIN\b", re.I)
CONTACT = re.compile(r"www\.|https?:|\.(?:com|in|org)\b|\b\d{5}[ -]?\d{5}\b|toll.?free", re.I)


def is_notice(text):
    """Legal notices use several of these terms. News stories rarely do."""
    return len({m.lower() for m in NOTICE.findall(text)}) >= 2


def split_headlines(b, page, col):
    """Split one block that holds several headlines printed side by side."""
    crop = page[max(b["y1"], 0):b["y2"], max(b["x1"], 0):b["x2"]]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0

    def spans(on, gap):
        """Runs of True values. Runs closer than gap are joined."""
        out = []
        for i in np.flatnonzero(on):
            if out and i - out[-1][1] <= gap:
                out[-1][1] = int(i)
            else:
                out.append([int(i), int(i)])
        return out

    rows = [q for q in spans(ink.sum(1) > 0.012 * ink.shape[1], 1) if q[1] - q[0] > 0.05 * col]
    lines = [x.strip() for x in b["text"].split("\n") if x.strip()]
    if len(rows) != len(lines) or len(rows) < 2:
        return [b]
    cells = [spans(ink[y1:y2 + 1].any(0), 0.1 * col) for y1, y2 in rows]
    if len(cells[-1]) < 2:
        return [b]
    starts = [c[0] for c in cells[-1]]
    parts, wide = {i: [] for i in range(len(starts))}, []
    for (y1, y2), cell, line in zip(rows, cells, lines):
        if len(cell) != len(starts) or any(abs(c[0] - q) > 0.15 * col for c, q in zip(cell, starts)):
            wide.append((y1, y2, cell[0][0], cell[-1][1], line))
            continue
        words, total, i = line.split(), sum(c[1] - c[0] for c in cell), 0
        letters, used, limit = sum(len(w) + 1 for w in words), 0, 0
        for k, c in enumerate(cell):              # share the words by printed width
            limit += letters * (c[1] - c[0]) / total
            take = []
            while i < len(words) and (k == len(cell) - 1 or used + (len(words[i]) + 1) / 2 <= limit):
                take.append(words[i])
                used += len(words[i]) + 1
                i += 1
            parts[k].append((y1, y2, c[0], c[1], " ".join(take)))
    groups = ([wide] if wide else []) + [p for p in parts.values() if p]
    return [{**b, "id": b["id"] + (n + 1) / 100 if n else b["id"], "x1": b["x1"] + min(p[2] for p in g),
             "x2": b["x1"] + max(p[3] for p in g), "y1": b["y1"] + g[0][0], "y2": b["y1"] + g[-1][1],
             "text": "\n".join(p[4] for p in g)} for n, g in enumerate(groups)]


def find_ad_regions(page, col):
    """Large areas that are not printed on plain paper, as (x1, y1, x2, y2)."""
    k = 8
    small = cv2.resize(page, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA).astype(int)
    codes = (small // 8).reshape(-1, 3) @ np.array([1024, 32, 1])
    top = np.bincount(codes).argmax()
    paper = np.median(small.reshape(-1, 3)[codes == top], axis=0)
    colour = (np.abs(small - paper).max(2) > 40).astype(np.uint8)
    size = max(int(0.12 * col / k), 3)
    solid = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((3 * size, 3 * size), np.uint8))
    stats = cv2.connectedComponentsWithStats(solid)[2][1:]
    return [(x * k, y * k, (x + w) * k, (y + h) * k) for x, y, w, h, area in stats
            if area > 0.03 * solid.size and area > 0.7 * w * h
            and colour[y:y + h, x:x + w].mean() > 0.65]   # dense text on paper stays well below this


def find_rules(page, blocks, col):
    """Long thin horizontal lines printed between articles, as (y, x1, x2)."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    for b in blocks:                              # ignore lines inside photos and text
        dark[max(int(b["y1"]) + 3, 0):max(int(b["y2"]) - 3, 0), max(int(b["x1"]), 0):int(b["x2"])] = 0
    lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, max(int(0.7 * col), 3)), np.uint8))
    lines = cv2.dilate(lines, np.ones((3, 9), np.uint8))
    stats = cv2.connectedComponentsWithStats(lines)[2][1:]
    return [(y + h / 2, x, x + w) for x, y, w, h, _ in stats if h < 0.06 * col]


def join_parts(parts):
    """Join column pieces. Repair sentences and words that were cut at a column break."""
    out = ""
    for p in (re.sub(r"\s+", " ", p).strip() for p in parts):
        if not p:
            continue
        if p.startswith("## ") or not out or out.split("\n")[-1].startswith("## "):
            out += ("\n" if out else "") + p
        elif re.search(r"[a-z]-$", out) and p[0].islower():
            out = out[:-1] + p
        elif re.search(r"[.!?:][\"'”’]*$", out):
            out += "\n" + p
        else:
            out += " " + p
    return out


def group_articles(blocks, page=None):
    B = [dict(r) for r in blocks.to_dict("records")]
    for b in B:
        b["text"] = "" if pd.isna(b["text"]) else str(b["text"])
        b["art"], b["role"] = None, None
        if b["label"] in SKIP:
            b["role"] = "page_furniture"

    # 1. Page measurements: column width and body letter size
    body = [b for b in B if b["label"] == "text" and len(b["text"].split()) >= 15]
    assert body, "No body text found on this page."
    col = float(np.median([b["x2"] - b["x1"] for b in body]))
    size = float(np.median([letter_size(b) for b in body]))
    bottom = max(b["y2"] for b in body)
    for b in B:
        if b["role"] is None and (b["y1"] + b["y2"]) / 2 > bottom:
            b["role"] = "page_furniture"          # printer marks below the last story
    live = [b for b in B if b["role"] is None]
    for b in live:                                # reporter lines are sometimes labelled as captions
        if b["label"] in CAPTIONS and len(b["text"].split()) <= 8 and is_byline(b["text"]):
            b["label"] = "text"
    text = [b for b in live if b["label"] not in PICTURES | CAPTIONS]

    if page is not None:
        for b in [b for b in text if "title" in b["label"] and len(b["text"].split()) > 15 and b["x2"] - b["x1"] > 3 * col]:
            new = split_headlines(b, page, col)
            if len(new) > 1:
                for group in (B, live, text):
                    i = next(i for i, q in enumerate(group) if q is b)
                    group[i:i + 1] = new

    # A reporter name and a city are often read as two blocks. Join them.
    def is_place(t):
        return "\n" not in t and t.isupper() and 3 < len(t) < 28 and len(t.split()) <= 3
    for b in text:
        for a in text:
            if (a is not b and is_place(b["text"].strip()) and len(a["text"].split()) <= 8 and not a["text"].isupper()
                    and not a.get("city") and "title" not in a["label"] and a["y2"] - a["y1"] < 0.27 * col and a["x2"] - a["x1"] < 1.1 * col
                    and abs(a["x1"] - b["x1"]) < 0.06 * col and -0.06 * col < b["y1"] - a["y2"] < 0.12 * col
                    or a is not b and is_place(b["text"].strip()) and a["text"].strip() in ("PTI", "IANS", "ANI")
                    and abs(a["x1"] - b["x1"]) < 0.06 * col and -0.06 * col < b["y1"] - a["y2"] < 0.12 * col):
                a["text"], a["city"], a["y2"] = a["text"].strip() + "\n" + b["text"].strip(), b, max(a["y2"], b["y2"])
                b["text"], b["role"] = "", "city"
                break

    # Advertisements: large coloured areas without a reporter line or normal story text
    if page is not None:
        story_like = lambda b: (len(b["text"].split()) >= 25 and b["x2"] - b["x1"] < 1.3 * col
                                and 0.85 * size < letter_size(b) < 1.25 * size)
        for x1, y1, x2, y2 in find_ad_regions(page, col):
            inside = [b for b in live if x1 <= (b["x1"] + b["x2"]) / 2 <= x2 and y1 <= (b["y1"] + b["y2"]) / 2 <= y2]
            words = [b for b in inside if b in text and b["text"]]
            if (len(words) >= 2 and any(letter_size(b) > 1.2 * size for b in words)
                    and not any(story_like(b) or is_byline(b["text"]) or POINTER.search(b["text"]) for b in words)):
                for b in inside:
                    b["role"] = "ad"
        text = [b for b in text if b["role"] != "ad"]
        live = [b for b in live if b["role"] != "ad"]

    # 2. Remove a line that was read twice in two overlapping boxes
    for a in text:
        for b in text:
            lines = b["text"].split("\n")
            if (a is not b and len(lines) > 1 and "\n" not in a["text"] and x_overlap(a, b) > 0.8
                    and a["y1"] <= b["y1"] < a["y2"] and similar(a["text"], lines[0]) > 0.8):
                b["text"], b["y1"] = "\n".join(lines[1:]), a["y2"]

    # 3. Pointers to other pages
    for b in text:
        m = POINTER.search(b["text"])
        b["page_ref"] = int(m[1] or m[2]) if m else None
        b["text"] = POINTER.sub("", b["text"]).strip()
        if m and not b["text"]:
            b["role"] = "pointer"

    # 4. Headlines by letter size, not by label
    heads = []
    for b in text:
        words = b["text"].split()
        if len(words) <= 8 and is_byline(b["text"]) and letter_size(b) < 1.6 * size:
            continue
        if b["role"] or letter_size(b) < 1.2 * size or len(words) > (32 if "title" in b["label"] and b["x2"] - b["x1"] < 4 * col else 25) or sum(c.isalpha() for c in b["text"]) < 3:
            continue
        if len(words) == 1 and b["text"].isupper():
            b["role"] = "section_label"
        else:
            heads.append(b)
    for h in heads:                               # small capitals just above a big headline
        if h["text"].isupper() and any(
                0 <= g["y1"] - h["y2"] < 0.15 * col and x_overlap(h, g) > 0.7
                and letter_size(h) < 0.6 * letter_size(g) for g in heads if g is not h):
            h["role"] = "kicker"
    heads = [h for h in heads if not h["role"]]
    rules = find_rules(page, live, col) if page is not None else []
    middle = lambda b: (b["x1"] + b["x2"]) / 2

    def covers(h, b):
        x1 = min([h["x1"]] + [d["x1"] for d in h.get("decks", [])])
        x2 = max([h["x2"]] + [d["x2"] for d in h.get("decks", [])])
        return h["y1"] < b["y1"] and x1 - 0.1 * col <= middle(b) <= x2 + 0.1 * col

    def divided(h, b):
        """A printed line as wide as headline h lies between h and b. The outline of a box does not count."""
        lines = [q for q in rules if h["y2"] - 5 < q[0] < b["y1"] + 5 and q[1] <= middle(b) <= q[2]
                 and q[2] - q[1] > 0.8 * (h["x2"] - h["x1"])]
        return any(not any(0.15 * col < abs(p[0] - q[0]) < 0.8 * col and abs(p[1] - q[1]) < 0.05 * col
                           and abs(p[2] - q[2]) < 0.05 * col for p in lines) for q in lines)

    def nearest_head(b, options):
        above = [h for h in options if h is not b and covers(h, b)]
        clear = [h for h in above if not divided(h, b)
                 and not any(k["y1"] > h["y1"] and divided(h, k) for k in above)]  # a newer story started in between
        return max(clear or above, key=lambda h: h["y1"], default=None)

    for h in heads:                               # line of any style just above a bigger headline
        if any(g is not h and -0.05 * col <= g["y1"] - h["y2"] < 0.2 * col and x_overlap(h, g) > 0.7
               and letter_size(h) < 0.75 * letter_size(g) and h["x2"] - h["x1"] > 0.5 * (g["x2"] - g["x1"])
               for g in heads) and not is_byline(h["text"]):
            h["role"] = "kicker"
    heads = [h for h in heads if not h["role"]]
    def starts_story(h):
        """A reporter line sits just below this headline."""
        return any(b not in heads and 0 <= b["y1"] - h["y2"] < 0.3 * col and abs(b["x1"] - h["x1"]) < 0.15 * col
                   and len(b["text"].split()) <= 12 and is_byline(b["text"]) for b in text)

    for h in heads:                               # smaller lines just below a big headline
        side = [k for k in heads if abs(k["y1"] - h["y1"]) < 0.3 * col and starts_story(k)]
        for g in heads:
            if (g is not h and not (starts_story(h) and sum(x_overlap(k, g) > 0.7 and k["y1"] > g["y2"] for k in side) > 1) and 0 <= h["y1"] - g["y2"] < 0.27 * col and x_overlap(h, g) > 0.7
                    and letter_size(g) > 1.35 * letter_size(h)):
                h["role"], h["parent"] = "deck", g
    for h in heads:
        if h["role"] == "deck":
            h["parent"].setdefault("decks", []).append(h)
    heads = [h for h in heads if not h["role"]]

    # Reporter lines show which headlines start a real story
    for h in heads:
        h["byline"] = is_byline(h["text"])
    bylines = [b for b in text if not b["role"] and b not in heads and len(b["text"].split()) <= 12 and (is_byline(b["text"])
               or is_place(b["text"].strip()) and any(0 <= b["y1"] - h["y2"] < 0.25 * col and x_overlap(b, h) > 0.7 for h in heads))]
    for b in bylines:
        owner = nearest_head(b, heads)
        if owner:
            owner["byline"] = True
    for b in text:                                # styles such as "IANS / NEW DELHI" or "Bhopal: The ..."
        if len(b["text"].split()) > 12 and re.match(r"(?:PTI|IANS|ANI|Agencies)\s*/\s*[A-Z ]{4}|[A-Z][A-Za-z ]{2,14}: [A-Z]", b["text"]):
            owner = nearest_head(b, heads)
            if owner and 0 <= b["y1"] - owner["y2"] < 0.3 * col:
                owner["byline"] = True
    stories = []
    for h in sorted(heads, key=lambda b: b["y1"]):  # subheadings and side boxes inside a story
        g = nearest_head(h, stories)
        closed = g and any(b.get("page_ref") and covers(g, b) and b["y1"] < h["y1"] for b in text)  # "PAGE 14" ends a story
        if g and not closed and not divided(g, h):
            bigger = g["x2"] - g["x1"] > 1.3 * (h["x2"] - h["x1"]) or letter_size(g) > 1.3 * letter_size(h)
            text_between = any(b not in heads and not b["role"] and g["y2"] <= b["y1"] < h["y1"] and x_overlap(b, h) > 0.5
                               for b in text)
            photo_story = any(b["label"] in PICTURES and 0 <= b["y1"] - h["y2"] < 0.15 * col and x_overlap(b, h) > 0.7
                              and b["x2"] - b["x1"] > 2 * (h["x2"] - h["x1"]) for b in live)
            twins = sum(k["byline"] and abs(k["y1"] - h["y1"]) < 0.3 * col for k in heads)
            near = [b for b in text if b not in heads and not b["role"] and abs(b["x1"] - h["x1"]) < 0.15 * col]
            before = max((b for b in near if g["y2"] <= b["y1"] < h["y1"]), key=lambda b: b["y1"], default=None)
            after = min((b for b in near if b["y1"] > h["y1"]), key=lambda b: b["y1"], default=None)
            cut = (before and after and not h["byline"] and re.match(r"[a-z]", after["text"])
                   and not re.search(r"[.!?:][\"'”’]*$", before["text"]))   # the sentence runs on below this line
            if cut or bigger and not photo_story and ((g["byline"] and not h["byline"]) or (h["byline"] and not text_between and twins < 2)):
                h["role"], h["parent"] = "deck" if not text_between else "subhead", g
                g["byline"] = g["byline"] or h["byline"]
                continue
        stories.append(h)
    heads = stories
    for i, h in enumerate(sorted(heads, key=lambda b: (b["y1"], b["x1"])), 1):
        h["role"], h["art"] = "headline", i
    for b in text:
        if b.get("parent"):
            b["art"] = b["parent"]["art"] or b["parent"].get("parent", {}).get("art")

    # 5. Kickers join the headline just below. Other text joins the nearest headline above.
    for b in text:
        if b["art"] or b["role"] == "section_label":
            continue
        below = [h for h in heads if not any(b["y2"] - 5 < y < h["y1"] + 5 and x1 <= middle(b) <= x2 for y, x1, x2 in rules) and -0.05 * col <= h["y1"] - b["y2"] < 0.15 * col and x_overlap(b, h) > 0.7]
        if below and (len(b["text"].split()) <= 6 or b["role"] == "kicker"):
            b["role"], b["art"] = "kicker", min(below, key=lambda h: h["y1"])["art"]
            continue
        owner = nearest_head(b, heads)
        if owner:
            b["art"] = owner["art"]
        b["role"] = b["role"] or ("body" if b["art"] else "unassigned")

    # A column that starts in the middle of a sentence continues the column to its left
    flow = sorted((b for b in text if b["role"] == "body" and len(b["text"]) > 25), key=lambda b: (b["x1"], b["y1"]))
    for b in flow:
        if not re.match(r"[\"'“‘(]?[a-z]", b["text"]):
            continue
        same_col = lambda p, q: abs(p["x1"] - q["x1"]) < 0.15 * col
        if any(same_col(p, b) and p["art"] == b["art"] and 0 <= b["y1"] - p["y2"] < 0.1 * col for p in flow):
            continue                              # it follows its own paragraph
        left = [p for p in flow if 0.8 * col < b["x1"] - p["x1"] < 1.3 * col and p["y2"] > b["y1"]
                and not re.search(r"[.!?:][\"'”’]*$", p["text"])]
        left = [p for p in left if not any(same_col(p, q) and 0 <= q["y1"] - p["y2"] < 0.1 * col for q in flow)]
        last = min(left, key=lambda p: p["y2"], default=None)
        head = next((h for h in heads if last and h["art"] == last["art"]), None)
        if head and last["art"] != b["art"] and covers(head, b) and not divided(head, b):
            old, y = b["art"], b["y2"]
            b["art"] = last["art"]
            for q in flow:
                if same_col(q, b) and q["art"] == old and 0 <= q["y1"] - y < 0.1 * col:
                    q["art"], y = last["art"], q["y2"]

    # A headline can be narrower than its story. Columns beyond it join the column to their left.
    for b in sorted((b for b in text if b["role"] == "unassigned" and len(b["text"].split()) >= 8), key=lambda b: (b["x1"], b["y1"])):
        beside = [p for p in text if p["role"] == "body" and p["art"] and 0.8 * col < b["x1"] - p["x1"] < 1.3 * col
                  and p["y1"] < b["y2"] and p["y2"] > b["y1"]]
        head = next((h for h in heads if beside and h["art"] == beside[0]["art"]), None)
        if head and not any(head["y2"] - 5 < y < b["y1"] + 5 and x1 <= middle(b) <= x2 for y, x1, x2 in rules):
            b["art"], b["role"] = head["art"], "body"

    # Legal notices printed under a story are not part of the story
    for h in heads:
        mine = sorted((b for b in text if b["art"] == h["art"]), key=lambda b: b["y1"])
        first = next((b for b in mine if b is not h and NOTICE.search(b["text"])), None)
        if first and is_notice(" ".join(b["text"] for b in mine if b["y1"] >= first["y1"] - 5)) and not NOTICE.search(h["text"]) and sum(len(b["text"].split()) for b in mine
                                                          if b["y2"] <= first["y1"] + 5 and b["role"] == "body") >= 20:
            if not h["byline"] or first["x2"] - first["x1"] > 1.3 * col:
                for b in mine:
                    if b["y1"] >= first["y1"] - 5 and x_overlap(b, first) > 0.5:
                        b["art"], b["role"] = None, "ad"

    # 6. A photo and its caption join the closest block above or below
    pics = [b for b in live if b["label"] in PICTURES]
    for c in (b for b in live if b["label"] in CAPTIONS):
        c["role"] = "caption"
        near = [p for p in pics if abs(c["y1"] - p["y2"]) < 0.2 * col and x_overlap(c, p) > 0.7]
        c["pic"] = min(near, key=lambda p: abs(c["y1"] - p["y2"])) if near else None
    for p in pics:
        p["role"] = "photo"
        caps = [c for c in live if c.get("pic") is p]
        end = max([p["y2"]] + [c["y2"] for c in caps])
        best = None
        for t in text:
            if not t["art"] or x_overlap(p, t) < 0.5:
                continue
            inside = t["y1"] >= p["y1"] - 5 and t["y2"] <= p["y2"] + 5
            gap = 0 if inside else (p["y1"] - t["y2"] if t["y2"] <= p["y1"] + 5 else t["y1"] - end)
            if gap >= -5 and (best is None or gap < best[0]):
                best = (gap, t["art"])
        p["art"] = best[1] if best else None
        for c in caps:
            c["art"] = p["art"]

    # 7. Build one record for each article
    articles = []
    for h in sorted(heads, key=lambda b: b["art"]):
        mine = [b for b in B if b["art"] == h["art"]]
        bod = [b for b in mine if b["role"] in ("body", "subhead")]
        edges = [b["x1"] for b in bod if len(b["text"].split()) >= 15 and b["x2"] - b["x1"] < 1.2 * col]
        quotes = [b for b in bod if b["x2"] - b["x1"] > 1.25 * col and len(b["text"].split()) >= 8]
        for b in bod:                             # boxed quote: too wide, or beside one and off the columns
            off = all(abs(b["x1"] - e) > 0.04 * col for e in edges)
            if b in quotes or (off and any(x_overlap(b, q) > 0.7 and
                               min(abs(b["y1"] - q["y2"]), abs(q["y1"] - b["y2"])) < 0.1 * col for q in quotes)):
                b["role"] = "quote"
        left = min((b["x1"] for b in bod), default=0)
        for b in mine:
            b["col"] = round((b["x1"] - left) / (1.08 * col))
        bod = sorted((b for b in bod if b["role"] in ("body", "subhead")), key=lambda b: (b["col"], b["y1"]))

        author = place = None
        if bod:
            lines = bod[0]["text"].split("\n")
            if len(lines[0].split()) <= 3 and lines[0].isupper():
                place, bod[0]["text"] = lines[0], "\n".join(lines[1:])
            elif len(lines) == 2 and is_byline(bod[0]["text"]) and len(bod[0]["text"].split()) <= 8:
                author, place = lines
                bod[0]["text"], bod[0]["role"] = "", "byline"
        get = lambda role: [b["text"] for b in sorted(mine, key=lambda b: (b["y1"] // 20, b["x1"])) if b["role"] == role]
        parts = []
        for b in bod:                             # subheadings get their own line, marked with ##
            first, _, rest = b["text"].partition("\n")
            if b["role"] == "subhead" or b["label"] == "paragraph_title":
                parts.append("## " + b["text"].replace("\n", " "))
            elif rest and len(first.split()) <= 5 and not re.search(r"[.,;:!?-]$", first):
                parts += ["## " + first, rest]
            else:
                parts.append(b["text"])
        story = join_parts(parts)
        ref = next((b["page_ref"] for b in mine if b.get("page_ref")), None)
        blob = " ".join(b["text"] for b in mine)
        kind = "article" if story and not ref else "brief" if story else "teaser" if ref else "photo_story"
        if not h["byline"] and not ref and (is_notice(blob) or CONTACT.search(blob) and len(story.split()) < 150):
            kind = "ad_or_notice"
        articles.append({
            "article_id": h["art"], "type": kind, "kicker": " ".join(get("kicker")) or None,
            "headline": re.sub(r"\s+", " ", h["text"]), "decks": [re.sub(r"\s+", " ", d) for d in get("deck")],
            "author": author, "place": place, "body": story,
            "quote": re.sub(r"\s+", " ", " ".join(get("quote"))) or None, "captions": get("caption"),
            "photos": sum(b["role"] == "photo" and b["x2"] - b["x1"] > 0.5 * col for b in mine), "continues_on_page": ref,
            "bbox": [min(b["x1"] for b in mine), min(b["y1"] for b in mine),
                     max(b["x2"] for b in mine), max(b["y2"] for b in mine)],
            "block_ids": [b["id"] for b in mine]})
    for b in B:                                   # the city line belongs to its reporter line
        if b.get("city"):
            b["city"]["art"] = b["art"]
    table = pd.DataFrame([{k: b.get(k) for k in ("id", "label", "role", "art", "x1", "y1", "x2", "y2")} for b in B])
    return articles, table


def draw_articles(page, table):
    colors = [(200, 80, 0), (0, 0, 210), (0, 140, 0), (190, 0, 190), (0, 110, 240), (150, 120, 0), (90, 40, 140)]
    vis, layer = page.copy(), page.copy()
    done = table.dropna(subset=["art"])
    for b in done.itertuples():
        cv2.rectangle(layer, (b.x1, b.y1), (b.x2, b.y2), colors[int(b.art) % len(colors)], -1)
    vis = cv2.addWeighted(layer, 0.28, vis, 0.72, 0)
    for b in done.itertuples():
        c = colors[int(b.art) % len(colors)]
        cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), c, 3)
        if b.role == "headline":
            cv2.rectangle(vis, (b.x1 - 4, b.y1 - 4), (b.x1 + 62, b.y1 + 40), c, -1)
            cv2.putText(vis, str(int(b.art)), (b.x1 + 4, b.y1 + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    return vis


def load_blocks(source):
    """Read blocks.csv, or the JSON that PaddleOCR-VL saves."""
    source = str(source)
    if source.endswith(".csv"):
        return pd.read_csv(source)
    with open(source, encoding="utf-8") as f:
        data = json.load(f)
    cols = ["id", "order", "label", "x1", "y1", "x2", "y2", "text"]
    return pd.DataFrame([[b["block_id"], b["block_order"], b["block_label"], *(int(v) for v in b["block_bbox"]),
                          (b["block_content"] or "").strip()] for b in data["parsing_res_list"]], columns=cols)
