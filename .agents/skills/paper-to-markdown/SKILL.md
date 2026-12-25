---
name: paper-to-markdown
description: >-
  Convert a given PDF file or arXiv URL/ID into a clean English Markdown paper
  with relative image paths, Markdown tables, and LaTeX math, then translate it
  into Chinese and deliver both `<ShortName>_en.md` and `<ShortName>_zh.md`
  files named after the paper's short name. Use when the user provides a PDF or
  arXiv link/ID and asks to convert, extract, or translate a paper into
  Markdown.
---

# Paper to Bilingual Markdown

Convert a PDF or arXiv paper into structured English Markdown
(`<ShortName>_en.md`) and Chinese Markdown (`<ShortName>_zh.md`), with extracted
figures stored locally and referenced via relative paths.

## Output Directory & Naming

Unless the user specifies another name or location (the user's explicit choice
always takes precedence), save outputs under:

```text
paper/paper_trans/<ShortName>-<arxivID>/
├── images/
│   ├── <ShortName>_fig_1.png
│   ├── <ShortName>_fig_2a.png
│   └── ...
├── <ShortName>_en.md
└── <ShortName>_zh.md
```

- `<ShortName>`: The paper's short name or acronym in its original casing —
  usually the prefix before the colon in the title (e.g., `OpenRUA`,
  `XR-Harness`). If the title has no acronym, use the system or method name
  (e.g., `uni-robot-agent`), or derive a concise CamelCase/hyphenated name.
- `<arxivID>`: The arXiv identifier (with version if specified, e.g.,
  `2610.02459v1`). Omit `-<arxivID>` when no arXiv ID is available.
- **Markdown files**: `<ShortName>_en.md` and `<ShortName>_zh.md`.
- **Images**: Follow `paper/AGENTS.md`: name extracted figures, tables, or
  algorithms as `<ShortName>_(fig|tab|alg)_<number>[subfig].png` (e.g.,
  `OpenRUA_fig_1.png`, `OpenRUA_fig_2a.png`, `OpenRUA_tab_3.png`,
  `OpenRUA_alg_1.png`).
- **Frontmatter**: Follow workspace rules in `AGENTS.md`, `paper/AGENTS.md`, and
  existing translations under `paper/paper_trans/`. Use Obsidian-compatible YAML
  frontmatter containing `title`, `title_en` (in the Chinese file), `authors`,
  `arxiv` (when available), `version`, `code` / `project` (when provided), and
  `tags` including `AI` (e.g., `tags: [AI, paper-translation, robotics, ...]`).

## Step 1: Acquire & Parse Source

Keep all downloaded archives, extracted LaTeX files, PDFs, and helper scripts in
the conversation scratch directory — never inside the Obsidian vault.

Choose the highest-fidelity source available:

1. **If given an arXiv URL or ID** (e.g., `https://arxiv.org/abs/XXXX.XXXXX` or `XXXX.XXXXX`):
   - Prefer LaTeX source (`https://arxiv.org/src/<id>`) when available, as it preserves exact formulas, tables, algorithms, references, and all original vector/raster figure assets. **arXiv HTML / ar5iv conversions** frequently drop SVG/PDF figures (leaving caption-only figures), emit `Refer to caption` / `见图注` alt text, mangle cross-references (`Figure 2.2`, `Figures 11 and 11`), break bold `**` spans across sentences, collapse algorithms into one line, and pollute references with `External Links:` / `Cited by:` noise. Even when HTML is used as a drafting aid, always cross-check figures, captions, cross-references, bold spans, tables, and references against the LaTeX source.
   - Check the archive format before extracting (it may be a gzip-compressed tar archive, a single gzip `.tex` file, or a PDF).
   - When rendering vector PDF figures (`fig*.pdf`) to PNG (e.g., via PyMuPDF `uvx --with pymupdf python ...` or `pdftoppm`), keep output sizes Obsidian-friendly (cap width around 2200 px for full-width figures and 1500 px for subfigures) so vaults stay lightweight and crisp.
   - When a LaTeX `\includegraphics[viewport=llx lly urx ury,clip]{...}` splits one PDF into subfigures, flip the y-axis from PDF's bottom-left origin to PyMuPDF's top-left origin: `Rect(llx, page_height - ury, urx, page_height - lly)`.
   - If HTML/source is unavailable or incomplete, download the PDF (`https://arxiv.org/pdf/<id>`) to the scratch directory and proceed with PDF extraction.
2. **If given a local PDF file**:
   - Check for installed PDF-to-Markdown tools (`mineru`, `marker_single`, `pymupdf4llm`).
   - If unavailable, use `uvx` / `python3` or system Poppler utilities (`pdftotext`, `pdfimages`, `pdftoppm`) combined with visual inspection of rendered pages for complex equations, multi-column layouts, and tables.

## Step 2: Produce English Markdown (`<ShortName>_en.md`)

Ensure strict formatting compliance:

- **Images**: Save all paper figures into `images/` inside the target paper directory using the `<ShortName>_(fig|tab|alg)_<number>[subfig].png` naming scheme, and reference them with **relative paths**:
  ```markdown
  ![Figure 1: Description](images/OpenRUA_fig_1.png)
  ```
- **Subfigure layout (Typora & Obsidian compatible)**: Preserve side-by-side subfigure arrangements from the source paper.
  - When subfigures appear on the same row in LaTeX (consecutive `subfigure` environments joined by `\hfill`, e.g., widths `0.49\linewidth`, `0.32\linewidth`, `0.24\linewidth`, `0.19\linewidth`, with rows separated by `\\`), render them side by side in a **GFM table** with one column per panel and `:---:` alignment:
    ```markdown
    | ![(a) Overhead camera image.](images/OpenRUA_fig_4a.png) | ![(b) Depth array.](images/OpenRUA_fig_4b.png) |
    | :---: | :---: |
    | *(a) Overhead camera image.* | *(b) Depth array.* |

    **Figure 4.** Overall figure caption...
    ```
    Place the first row of images in the header row, their italic subcaptions in the next row, and any additional panel rows as alternating image/subcaption body rows, followed by the overall caption below the table.
  - Subfigures stacked vertically in the original paper stay stacked vertically in Markdown.
  - **Do NOT use HTML `<img>` tags with relative `src` paths** (Obsidian does not resolve relative paths inside raw HTML `<img>` tags, even though Typora does) and avoid Obsidian-only `![alt|width](...)` syntax (Typora ignores it and `|` breaks table columns). Limit inline HTML inside layout tables to `<br>` when strictly necessary. Strip `|` and `]` from image alt text inside table cells.
- **Tables**: Convert all tables into standard GitHub-Flavored Markdown tables (`| Header | ... |` and `| --- | ... |`). Do not leave tables as raw HTML or images unless unavoidable. For indented/hierarchical sub-rows (e.g., breakdown metrics), use a clean text prefix such as `– ` or `↳ ` rather than `&nbsp;`.
- **Algorithms / Pseudocode**: Never use `&nbsp;` HTML entities for indentation and never collapse multiple lines into a single paragraph.
  - When pseudocode contains LaTeX math, place metadata (`Require`, `Context`, `Ensure`) in a short blockquote above a GFM table (`| # | Procedure | Comment |` with `---:` right-aligned line numbers). Express nesting levels with `$\quad$` / `$\qquad$` instead of HTML spacing entities, and put inline `//` comments in the `Comment` column.
  - When pseudocode has no math symbols, a fenced code block (e.g., ```` ```text ````) with real spaces is preferred.
- **Formulas**: Use Markdown-compatible LaTeX syntax:
  - Inline math: `$...$` (escape literal currency signs as `\$` in prose and tables so math audits stay clean)
  - Display math: `$$...$$` on its own line(s)
- **Citations & Cross-References (arXiv HTML style)**: Render citations as plain author–year text (e.g., `(Fikes & Nilsson, 1971; Li et al., 1994)`) and cross-references as plain text (e.g., `Figure 1`, `Table 5`, `Section 4.3`, `Appendix C.2` / `图 1`, `表 5`, `第 4.3 节`, `附录 C.2`), matching the clean reading experience of `https://arxiv.org/html/<id>`. **Do NOT emit `<a id="..."></a>` HTML anchors or internal `#` links** anywhere in the Markdown output. Decode LaTeX accent escapes when parsing BibTeX (e.g., `\'\i` → `í`, `\~n` → `ñ`).
- **References format**: Use a clean single-line bullet list without HTML anchors, bold author wrappers, or literal BibTeX artifacts:
  ```markdown
  - Niket Agarwal, Arslan Ali, ..., et al. (2026). Cosmos 3: Omnimodal world models for physical ai. *arXiv preprint arXiv:2606.02800*. [https://...](https://...)
  ```
  - Omit the venue segment when empty (never leave `. .`).
  - Replace trailing BibTeX `, others` with `, et al.`.
  - Fix broken LaTeX escapes in titles (e.g., `$\backslash\pi_0$` → `$\pi_0$`).
- **No HTML Spacing Hacks**: Avoid `&nbsp;`, `<a id="..."></a>`, and unnecessary inline HTML tags throughout generated Markdown files.
- **Structure**: Preserve title, authors, abstract, section hierarchy, figure/table captions, algorithms, appendices, and references cleanly.

## Step 3: Translate to Chinese (`<ShortName>_zh.md`)

Translate `<ShortName>_en.md` into `<ShortName>_zh.md`:

- Keep the exact same section structure, relative image links (`images/...`), side-by-side subfigure table layouts, and LaTeX formulas (`$...$`, `$$...$$`).
- Translate prose, headings, figure/table captions, and text cells inside Markdown tables into natural, accurate academic Chinese while preserving numerical values, symbols, and plain-text citations.
- Retain standard English acronyms on first mention where helpful (e.g., `强化学习（RL）`).
- For long papers, translate section by section without omitting or summarizing content. For long appendices containing raw documentation templates or verbatim source code listings, you may copy the fenced code/doc blocks verbatim from `<ShortName>_en.md` and translate the surrounding headings, tables, and prose (noting this in your delivery message). Keep bibliographic entries in the References section in their original English.
- **Safe script slicing**: When copying verbatim blocks (e.g., References or Appendix code) from `<ShortName>_en.md` into `<ShortName>_zh.md`, always slice on unique heading markers (`## References`, `# Appendix`, etc.) — **never** on `---`, which also matches table alignment separators like `---: |`. After assembling `<ShortName>_zh.md`, immediately scan for duplicate headings and leftover English paragraphs.

## Step 4: Verify & Deliver

1. Verify both `<ShortName>_en.md` and `<ShortName>_zh.md` exist and have matching image-link counts, H2/H3 heading counts (outside code fences), and side-by-side subfigure table layouts, and that all `images/...` links resolve to actual files in `images/`.
2. Run a reusable Python audit script stored in the scratch directory checking both files:
   - YAML frontmatter includes `arxiv` (when available) and the `AI` tag.
   - Zero `&nbsp;` HTML entities, zero `<a id="...">` anchors, and zero internal `](#...)` links remain in either file.
   - Zero duplicate H1–H3 headings outside code fences.
   - Zero orphan table separator fragments (e.g., `---:` or `| ---` not directly following a table header row).
   - All GFM tables have consistent column counts across header, separator, and body rows.
   - Display math `$$` blocks are paired and inline `$` delimiters are balanced per line (outside code blocks and escaped `\$`).
   - References contain no `. .`, no literal `, others`, no broken `\backslash`, and no ar5iv noise (`Cited by:`, `External Links:`).
   - No generic alt-text noise (`![Refer to caption]`, `![见图注]`), no unbalanced or mispaired `**` bold spans (including even-count pairs spanning across sentences like `**25.00% ... **21.39%`), and no stray Unicode spacing hacks (`\u2003`, `\u2002`).
   - Zero caption-only figures (every `**Figure N.**` / `**图 N.**` caption has an image link nearby above it), figure numbering runs `1..K` sequentially without gaps or duplicates, and zero bad HTML-derived cross-refs (`Figure 2.2`, `Figures 11 and 11`, `图 2.2`, `图 11 和 11`).
   - Every file in `images/` has a valid image extension (`.png`/`.jpg`/`.jpeg`/`.webp`) and is referenced by the Markdown (no leftover data-URI junk files).
   - For `<ShortName>_zh.md`, flag any prose line (> 80 chars, outside frontmatter, code blocks, display math, References, and verbatim Appendix docs/code) with `< 10%` CJK characters to catch untranslated passages.
3. Compare the overall visual layout (headings, side-by-side subfigures, tables, equations, plain-text citations, references) against `https://arxiv.org/html/<id>` when available.
4. Spot-check rendered figures (especially overview diagrams, viewport-cropped subfigures, and plots) for clarity and zero clipping/missing panels.
5. Provide clickable links to `<ShortName>_en.md`, `<ShortName>_zh.md`, and the `images/` folder in the final response.

## Common Mistakes (Lessons from OpenRUA & uni-robot-agent)

1. **Slicing on `---` duplicated English chapters & broke tables**: Using `rindex('---')` matched a `---:` table separator in Table 5 instead of the horizontal rule before `## References`, pasting an orphan `---: |` fragment plus untranslated English Chapters 5–6 into the Chinese file. Fix: slice on unique heading markers and always audit for duplicate headings, orphan separators, and untranslated zh prose.
2. **HTML anchor clutter**: Emitting `<a id="..."></a>` and `[...](#...)` links polluted prose, subfigure tables, and references compared to arXiv HTML. Fix: use plain-text citations/cross-references and zero `<a id>` anchors.
3. **Regex overlap when unwrapping adjacent links**: Patterns like `([^!])\[...\]\(#...\)(.?)` consume the separator character before an adjacent link (e.g., `；[Li et al., 1994](#...)`). Fix: use lookbehind `(?<!\!)` and lookahead `(?=...)`.
4. **Dirty BibTeX references**: Literal `others`, empty-venue `. .`, bold-wrapped author noise, and `$\backslash\pi_0$` leaked from `.bib` conversion. Fix: normalize to `- Authors (Year). Title. *Venue*. [url](url)` and audit the References section.
5. **HTML/ar5iv conversion artifacts (uni-robot-agent)**: Relying on arXiv HTML left 13 caption-only figures with missing SVG/PDF assets, `Refer to caption` / `见图注` alt text, wrong cross-refs (`Figure 2.2`, `Figures 11 and 11`), mispaired bold spans (`**55.83 to **55.04`), a collapsed single-line algorithm, ar5iv reference noise (`External Links:`, `Cited by:`), a split title / garbled author block, a junk data-URI file in `images/`, and generic `paper.en.md` / `paper.zh.md` names. Fix: always fetch and render all figures from the LaTeX source, use `<ShortName>` naming, rebuild algorithms as GFM tables, and run the full audit above.
