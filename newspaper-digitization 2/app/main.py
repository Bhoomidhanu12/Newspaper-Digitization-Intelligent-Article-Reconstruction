"""API for the newspaper digitization project.

    uvicorn app.main:app --reload

/            evaluation dashboard
/docs        interactive API page
/api/group   turn OCR blocks into articles
"""
import io
import json
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from pipeline.grouping import group_articles

ROOT = Path(__file__).resolve().parent.parent
METRICS = json.loads((ROOT / "docs" / "metrics.json").read_text(encoding="utf-8"))
COLUMNS = ["id", "order", "label", "x1", "y1", "x2", "y2", "text"]
MAX_BYTES = 30 * 1024 * 1024

# /docs is FastAPI's own API page. The dashboard is served from the repository's docs folder at /.
app = FastAPI(title="Newspaper Digitization API", version="1.0.0",
              description="Groups OCR blocks from a newspaper page into articles, and reports the evaluation results.")


def read_blocks(data: bytes) -> pd.DataFrame:
    try:
        blocks = pd.read_csv(io.BytesIO(data))
    except Exception:
        raise HTTPException(422, "blocks must be a CSV file")
    missing = [c for c in COLUMNS if c not in blocks.columns]
    if missing:
        raise HTTPException(422, f"blocks is missing these columns: {', '.join(missing)}")
    boxes = blocks[["x1", "y1", "x2", "y2"]].apply(pd.to_numeric, errors="coerce")
    if blocks.empty or boxes.isna().any().any():
        raise HTTPException(422, "blocks needs at least one row, and x1, y1, x2, y2 must be numbers")
    blocks[["x1", "y1", "x2", "y2"]] = boxes.round().astype(int)
    return blocks[COLUMNS]


def read_page(data: bytes) -> np.ndarray:
    page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if page is None:
        raise HTTPException(422, "page must be a PNG or JPEG image")
    return page


async def read_limited(file: UploadFile) -> bytes:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 30 MB")
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/metrics")
def metrics():
    """All evaluation results."""
    return METRICS


@app.get("/api/metrics/{part}")
def metrics_part(part: Literal["ocr", "grouping"]):
    """Results for the OCR or for the article grouping."""
    return METRICS[part]


@app.post("/api/group")
async def group(blocks: UploadFile = File(description="CSV with id, order, label, x1, y1, x2, y2, text"),
                page: Optional[UploadFile] = File(None, description="Page image. Recommended: it shows the divider lines and ads")):
    """Group OCR blocks into articles. This step needs no GPU."""
    table = read_blocks(await read_limited(blocks))
    image = read_page(await read_limited(page)) if page else None
    try:
        articles, _ = group_articles(table, image)
    except AssertionError as error:
        raise HTTPException(422, str(error))
    return {"count": len(articles), "articles": json.loads(json.dumps(articles, default=lambda v: v.item()))}


app.mount("/", StaticFiles(directory=ROOT / "docs", html=True), name="dashboard")
