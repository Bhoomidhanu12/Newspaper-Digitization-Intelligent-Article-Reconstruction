from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import METRICS, app
from pipeline.grouping import group_articles, is_byline, join_parts
from sample.make_sample import build

client = TestClient(app)
SAMPLE = Path(__file__).parent.parent / "sample"


def test_sample_page_has_three_articles():
    page, blocks = build()
    articles, _ = group_articles(blocks, page)
    assert sorted(a["headline"] for a in articles) == [
        "Bridge repair ends a month early", "Harbour ferries to start earlier next month", "School garden wins a city prize"]
    lead = next(a for a in articles if a["headline"].startswith("Harbour"))
    assert (lead["author"], lead["place"]) == ("Asha Verne", "PORT ELLIN")
    assert "Officials counted passengers for six weeks" in lead["body"]
    assert lead["body"].index("Two routes") < lead["body"].index("Dock workers") < lead["body"].index("Ticket prices")


def test_words_cut_at_a_column_break_are_joined():
    assert join_parts(["The bodies were hand-", "ed over to families."]) == "The bodies were handed over to families."
    assert join_parts(["It ended.", "A new paragraph."]) == "It ended.\nA new paragraph."


@pytest.mark.parametrize("text, expected", [
    ("Our Staff Reporter\nINDORE", True), ("PTI", True),
    ("RTO ISSUES 889 LEARNER'S\nLICENCES AT COLLEGE CAMPS", False), ("Harbour ferries to start earlier", False)])
def test_reporter_lines(text, expected):
    assert is_byline(text) is expected


def test_dashboard_and_metrics():
    assert "Newspaper digitization" in client.get("/").text
    assert client.get("/api/metrics").json() == METRICS == client.get("/metrics.json").json()
    assert client.get("/api/metrics/ocr").json()["cer"] == 0.22
    assert client.get("/api/metrics/other").status_code == 422
    assert client.get("/health").json() == {"status": "ok"}


def test_metrics_add_up():
    ocr, grouping = METRICS["ocr"], METRICS["grouping"]
    assert sum(p["characters"] for p in ocr["per_page"]) == ocr["characters"]
    assert sum(p["errors"] for p in ocr["per_page"]) == ocr["errors"]
    for v in grouping["versions"]:
        assert sum(p[v["id"]] for p in grouping["per_page"]) == v["exact"]
        assert sum(p["stories"] for p in grouping["per_page"]) == v["stories"]


def test_group_endpoint():
    files = {"blocks": (SAMPLE / "blocks.csv").read_bytes(), "page": (SAMPLE / "page.png").read_bytes()}
    reply = client.post("/api/group", files=files)
    assert reply.status_code == 200 and reply.json()["count"] == 3
    assert client.post("/api/group", files={"blocks": files["blocks"]}).status_code == 200


@pytest.mark.parametrize("files", [
    {"blocks": b"a,b\n1,2"}, {"blocks": b""}, {"blocks": b"id,order,label,x1,y1,x2,y2,text\n1,1,text,a,b,c,d,hi"},
    {"blocks": b"id,order,label,x1,y1,x2,y2,text\n1,1,text,0,0,9,9,hi"},
    {"blocks": (SAMPLE / "blocks.csv").read_bytes(), "page": b"not an image"}])
def test_group_endpoint_rejects_bad_input(files):
    assert client.post("/api/group", files=files).status_code == 422


def test_ocr_script_writes_blocks_for_each_page(tmp_path, monkeypatch):
    """Runs the OCR script with a stand-in model, so no GPU is needed."""
    import json
    import sys
    import types

    import pypdfium2 as pdfium

    from pipeline import run_ocr

    class Result:
        def save_to_json(self, save_path):
            Path(save_path).mkdir(parents=True, exist_ok=True)
            block = {"block_id": 0, "block_order": 1, "block_label": "text", "block_bbox": [1, 2, 3, 4], "block_content": " hi "}
            (Path(save_path) / "page_res.json").write_text(json.dumps({"parsing_res_list": [block]}))

    class Model:
        def __init__(self, **options):
            assert options["merge_layout_blocks"] is False

        def predict(self, path):
            assert Path(path).exists()
            return [Result()]

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=Model))
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 300)
    pdf.new_page(200, 300)
    pdf.save(str(tmp_path / "paper.pdf"))
    monkeypatch.setattr(sys, "argv", ["run_ocr", str(tmp_path / "paper.pdf"), str(tmp_path / "out"), "--pages", "2"])
    run_ocr.main()
    assert (tmp_path / "out/p02/blocks.csv").read_text().splitlines()[1] == "0,1,text,1,2,3,4,hi"
    assert not (tmp_path / "out/p01").exists()
