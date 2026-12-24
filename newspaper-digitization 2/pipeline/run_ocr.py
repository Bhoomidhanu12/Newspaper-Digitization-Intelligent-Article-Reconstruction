"""Turn a newspaper PDF into OCR blocks with PaddleOCR-VL. Needs an NVIDIA GPU (tested on a Kaggle T4).

    python -m pipeline.run_ocr paper.pdf results/ --pages 2 4 7

For each page this writes results/pNN/page.png and results/pNN/blocks.csv.
Pages that already have blocks.csv are skipped, so a stopped run can be continued.
"""
import argparse
from pathlib import Path

import pypdfium2 as pdfium

from pipeline.grouping import load_blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("out")
    ap.add_argument("--pages", type=int, nargs="*", help="page numbers, starting at 1 (default: all)")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    from paddleocr import PaddleOCRVL            # imported late: only this step needs the GPU packages

    pdf, pipeline = pdfium.PdfDocument(args.pdf), None
    for n in args.pages or range(1, len(pdf) + 1):
        folder = Path(args.out) / f"p{n:02d}"
        if (folder / "blocks.csv").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        pdf[n - 1].render(scale=args.dpi / 72).to_pil().convert("RGB").save(folder / "page.png")
        # merge_layout_blocks=False keeps column pieces separate, which the grouping step needs
        pipeline = pipeline or PaddleOCRVL(pipeline_version="v1.8", merge_layout_blocks=False)
        for res in pipeline.predict(str(folder / "page.png")):
            res.save_to_json(save_path=str(folder / "raw"))
        load_blocks(next((folder / "raw").glob("*.json"))).to_csv(folder / "blocks.csv", index=False)
        print("Done:", folder)


if __name__ == "__main__":
    main()
