"""Group every OCR page in a results folder into articles.

    python -m pipeline.run_grouping results/

For each page this writes articles.json and page_articles.jpg next to blocks.csv.
"""
import argparse
import json
from pathlib import Path

import cv2

from pipeline.grouping import draw_articles, group_articles, load_blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    for file in sorted(Path(ap.parse_args().results).glob("*/blocks.csv")):
        page = cv2.imread(str(file.parent / "page.png"))
        articles, table = group_articles(load_blocks(file), page)
        (file.parent / "articles.json").write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
        if page is not None:
            cv2.imwrite(str(file.parent / "page_articles.jpg"), draw_articles(page, table))
        print(f"{file.parent.name}: {len(articles)} articles")


if __name__ == "__main__":
    main()
