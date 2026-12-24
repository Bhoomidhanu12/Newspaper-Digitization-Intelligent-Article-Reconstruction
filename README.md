### Newspaper Digitization & Intelligent Article Reconstruction
<img src="docs/dashboard.png" alt="Evaluation dashboard" width="700">

Developed an AI-powered newspaper digitization pipeline using **PaddleOCR-VL 1.8** to extract text and document structure from newspaper PDFs. Implemented newspaper-specific processing for headline detection, column reading-order reconstruction, article boundary identification, and automatic story grouping to transform newspaper pages into clean, individually structured articles.

**Key achievements:**
- Achieved a reported **0.22% Character Error Rate (CER)** on evaluated OCR text.
- Achieved **98% perfect story grouping** (141 of 144 stories) on the evaluated newspaper pages.
- Improved story grouping from **73% to 98%** through iterative refinement of processing rules.
- Achieved **88% story grouping accuracy with Version 2 on 11 unseen pages**.
- Evaluated text extraction quality across 1,228 text blocks, with 83% matching exactly.

**Tech Stack:** Python, PaddleOCR-VL 1.8, PyMuPDF, OCR, Computer Vision, Document Layout Analysis, Text Processing.
