# Newspaper Digitization

Turns a newspaper page into separate, clean articles: headline, reporter, place, body text, captions and photos.

**Project showcase:** [`docs/showcase.html`](docs/showcase.html) has the architecture diagram, results, sample output and limits. With GitHub Pages on, it opens at `/showcase.html` on your Pages site.

![Evaluation dashboard](docs/dashboard.png)

## Results

Tested on one 36-page English e-paper (Free Press Journal, Indore, 24 December 2026).

| What | Result |
|---|---|
| OCR character error rate | **0.22%** over 274,113 characters on 28 pages |
| Text blocks with no errors | **83%** (1,017 of 1,228) |
| Stories grouped perfectly, version 3 | **141 of 144 (98%)**, on pages used to tune the rules |
| Stories grouped perfectly, unseen pages | **69 of 78 (88%)** with version 2, up from 61 (78%) with the original rules |

The 98% shows how well the rules fit this newspaper. The 88% is the fairer guide to new pages from the same paper. No other newspaper has been scored yet.

## How it works

1. **Read the page.** [PaddleOCR-VL 1.8](https://github.com/PaddlePaddle/PaddleOCR) finds the headlines, columns and photos, and reads the text.
2. **Find the headlines.** Letter size decides, because the model's own labels miss some headlines.
3. **Find where stories end.** Printed divider lines and reporter lines mark the borders.
4. **Build the articles.** Columns are put in order, and words cut at a column break are joined ("hand-" + "ed over" becomes "handed over").

Steps 2 to 4 are plain rules in [`pipeline/grouping.py`](pipeline/grouping.py). They need no GPU and no training.

## Run it

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
uvicorn app.main:app
```

| Address | What it shows |
|---|---|
| http://127.0.0.1:8000 | Evaluation dashboard |
| http://127.0.0.1:8000/showcase.html | Project showcase |
| http://127.0.0.1:8000/docs | Interactive API page |

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Check that the server is running |
| `GET` | `/api/metrics` | All evaluation results |
| `GET` | `/api/metrics/ocr`, `/api/metrics/grouping` | One part of the results |
| `POST` | `/api/group` | Turn OCR blocks into articles |

Try it with the invented sample page in this repository:

```bash
curl -F blocks=@sample/blocks.csv -F page=@sample/page.png http://127.0.0.1:8000/api/group
```

### Use your own newspaper

The OCR step needs an NVIDIA GPU. A free Kaggle T4 works, at about 3 minutes a page. Follow the install notes in `requirements-ocr.txt`, then:

```bash
python -m pipeline.run_ocr paper.pdf results/ --pages 2 4 7
python -m pipeline.run_grouping results/
```

Check the scores for a digital PDF, which has the real text stored inside it:

```bash
python -m evaluation.evaluate paper.pdf results/
```

## How it was measured

- **Answer key:** the text stored inside the digital PDF, so nothing was typed by hand.
- **OCR:** blocks of 100 or more characters, ignoring spaces and treating quote and dash styles as equal. Eight pages were left out: ads, tables, notices, puzzles, and pages with damaged PDF text.
- **Grouping:** a story counts only if all of its text is in one article and nothing else is mixed in. Only stories with a reporter line were scored.
- **Corrections:** four answer key entries were removed because the PDF text joins separate stories. They are listed in [`evaluation/free_press_2026_12_24.json`](evaluation/free_press_2026_12_24.json).

## Known limits

- Some large picture ads are listed as articles.
- Legal notices, stock tables and puzzles are not handled well.
- Old or scanned newspapers have not been tested.
- English only.

## Project layout

```
app/          FastAPI server
docs/         Dashboard and results (also works with GitHub Pages)
evaluation/   Scoring script and its settings
pipeline/     OCR and article grouping
sample/       An invented newspaper page to try
tests/        Tests, run with: python -m pytest
```

Newspaper pages and their text are copyrighted, so they are not included.
