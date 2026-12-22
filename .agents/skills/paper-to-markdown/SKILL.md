---
name: paper-to-markdown
description: >-
  Convert a given PDF file or arXiv URL/ID into a clean English Markdown paper
  with relative image paths, Markdown tables, and LaTeX math, then translate it
  into Chinese and deliver both English and Chinese Markdown files. Use when the
  user provides a PDF or arXiv link/ID and asks to convert, extract, or translate
  a paper into Markdown.
---

# Paper to Bilingual Markdown

Convert a PDF or arXiv paper into structured English Markdown (`paper.en.md`) and
Chinese Markdown (`paper.zh.md`), with extracted figures stored locally and
referenced via relative paths.

## Output Directory & Naming

Unless the user specifies another location, save outputs under:

```text
paper/paper_trans/<paper-slug>/
├── images/
│   ├── fig1.png
│   └── ...
├── paper.en.md
└── paper.zh.md
```

- `<paper-slug>`: Short lowercase hyphenated name + arXiv ID if available (e.g., `ode-policy-2611.01729v1`).
- Follow workspace rules in `AGENTS.md` and `paper/AGENTS.md`: include the `#AI` tag (e.g., in YAML frontmatter `tags: [AI, paper-translation]`) in generated Markdown files.

## Step 1: Acquire & Parse Source

Choose the highest-fidelity source available:

1. **If given an arXiv URL or ID** (e.g., `https://arxiv.org/abs/XXXX.XXXXX` or `XXXX.XXXXX`):
   - First check if arXiv HTML (`https://arxiv.org/html/<id>`) or LaTeX source (`https://arxiv.org/src/<id>`) is available, as they preserve exact LaTeX formulas, tables, and original figure assets.
   - If HTML/source is unavailable or incomplete, download the PDF (`https://arxiv.org/pdf/<id>`) to a temporary scratch path and proceed with PDF extraction.
2. **If given a local PDF file**:
   - Check for installed PDF-to-Markdown tools (`mineru`, `marker_single`, `pymupdf4llm`).
   - If unavailable, use `uvx` / `python3` or system Poppler utilities (`pdftotext`, `pdfimages`, `pdftoppm`) combined with visual inspection of rendered pages for complex equations, multi-column layouts, and tables.

## Step 2: Produce English Markdown (`paper.en.md`)

Ensure strict formatting compliance:

- **Images**: Save all paper figures into `images/` inside the target paper directory and reference them with **relative paths**:
  ```markdown
  ![Figure 1: Description](images/fig1.png)
  ```
- **Tables**: Convert all tables into standard GitHub-Flavored Markdown tables (`| Header | ... |` and `| --- | ... |`). Do not leave tables as raw HTML or images unless unavoidable.
- **Formulas**: Use Markdown-compatible LaTeX syntax:
  - Inline math: `$...$`
  - Display math: `$$...$$` on its own line(s)
- **Structure**: Preserve title, authors, abstract, section hierarchy, figure/table captions, and references cleanly.

## Step 3: Translate to Chinese (`paper.zh.md`)

Translate `paper.en.md` into `paper.zh.md`:

- Keep the exact same section structure, relative image links (`images/...`), and LaTeX formulas (`$...$`, `$$...$$`).
- Translate prose, headings, figure/table captions, and text cells inside Markdown tables into natural, accurate academic Chinese while preserving numerical values, symbols, and citations.
- Retain standard English acronyms on first mention where helpful (e.g., `强化学习（RL）`).
- For long papers, translate section by section without omitting or summarizing content.

## Step 4: Verify & Deliver

1. Verify both `paper.en.md` and `paper.zh.md` exist and all `images/...` links resolve to actual files in `images/`.
2. Spot-check that tables render as valid Markdown tables and LaTeX delimiters (`$...$`, `$$...$$`) are balanced.
3. Provide clickable links to both `paper.en.md` and `paper.zh.md` in the final response.
