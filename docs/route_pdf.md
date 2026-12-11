# Routing PDFs Between `OarOCR` and `docling.rs`

When ingesting heterogeneous documents into an LLM → ontology → graph DB pipeline, document structure (headings, reading order, tables, and LaTeX equations) directly determines extraction quality.

- **Use `docling.rs`** for non-PDF formats (DOCX, XLSX, PPTX, HTML, etc.) and clean, digitally-born prose/table PDFs where native text extraction is fast and exact on numbers/identifiers.
- **Use `OarOCR`** (`parse_doc` or `indra(..., math = true)`) for scanned PDFs, PDFs with broken font encodings, and scientific/LaTeX PDFs with equations (native PDF text extractors cannot recover LaTeX from raw glyph positions).
- **Avoid DIY `PDFIO.jl` layout reconstruction** (extracting raw text runs + sending embedded `/Image` objects to OCR): embedded images are often tiled strips, logos, or isolated figures, and rebuilding multi-column reading order and tables from PDF operators is brittle.

---

## Preflight Signals (Per Page)

Probe each PDF with `pdftotext` and `pdffonts` (e.g. via `Poppler_jll`) before invoking either engine. Split `pdftotext` output on `'\f'` for per-page text.

| Trigger | Signal | Suggested Threshold |
|---|---|---|
| **Scanned / image-only** | Non-whitespace character count on the page | `< 80` chars (catches blank or header/page-number-only pages) |
| **Garbled `ToUnicode` CMap** | Fraction of `\ufffd`, Private Use Area (`U+E000..U+F8FF`), or non-whitespace control chars | `> 1%` of non-space chars |
| **Math-heavy (text)** | Unicode math/Greek/arrow symbols (`U+0370..03FF`, `U+2190..21FF`, `U+2200..22FF`, `U+2A00..2AFF`, `U+1D400..1D7FF`) or numbered equation lines `(1)`, `(2.3)` | `> 15` symbols/page, `> 2%` of non-space chars, or `>= 2` equation-numbered lines |
| **Math-heavy (fonts)** | Embedded TeX/math fonts reported by `pdffonts` (`CMMI`, `CMSY`, `CMEX`, `MSAM`, `MSBM`, `RSFS`, `LMMath`, `LatinModernMath`, `STIX`, `XITS`, `CambriaMath`, `Asana-Math`, `MTMI`, `MTSY`, `NewTXMI`, `NewPXMI`) | Any match |

---

## Minimal Julia Router

```julia
using OarOCR

const MATH_FONT_RE = r"(CMMI|CMSY|CMEX|MSAM|MSBM|RSFS|LMMath|LatinModernMath|STIX|XITS|CambriaMath|Asana-Math|MTMI|MTSY|NewTXMI|NewPXMI)"i
const EQ_NUM_RE = r"\(\d{1,3}(?:\.\d{1,2})?\)\s*$"m

function is_math_char(c::Char)
    u = codepoint(c)
    return (0x0370 <= u <= 0x03FF) ||     # Greek
           (0x2190 <= u <= 0x21FF) ||     # Arrows
           (0x2200 <= u <= 0x22FF) ||     # Mathematical Operators
           (0x2A00 <= u <= 0x2AFF) ||     # Supplemental Math Operators
           (0x1D400 <= u <= 0x1D7FF)      # Mathematical Alphanumeric Symbols
end

function is_garbled_char(c::Char)
    u = codepoint(c)
    return c == '\ufffd' || (0xE000 <= u <= 0xF8FF) || (iscntrl(c) && !isspace(c))
end

function route_pdf_page(txt::AbstractString; fonts::AbstractString = "")::Symbol
    chars = collect(Iterators.filter(!isspace, txt))
    n = length(chars)

    n < 80 && return :oar                                 # scanned / image-only
    count(is_garbled_char, chars) / n > 0.01 && return :oar # broken ToUnicode CMap

    math_hits = count(is_math_char, chars)
    eq_lines = count(_ -> true, eachmatch(EQ_NUM_RE, txt))
    if math_hits > 15 || (math_hits / n > 0.02) || eq_lines >= 2 || occursin(MATH_FONT_RE, fonts)
        return :oar                                       # math-heavy / LaTeX
    end

    return :docling                                       # clean native prose/tables
end
```

---

## Document-Level vs. Page-Level Routing

1. **Document-level (simplest)**: Run `pdffonts` once and `pdftotext` once on the PDF. If `pdffonts` matches `MATH_FONT_RE`, or any significant share of pages routes to `:oar`, send the whole PDF to `OarOCR` (`parse_doc(pdf)` or `indra(pdf; math = true)`). Otherwise send it to `docling.rs`.
2. **Page-level hybrid**: Score each page individually; pass only the flagged page numbers to `OarOCR` via `pages = "2,5-7"` (e.g. `parse_doc(pdf; pages = "2,5-7")`) and extract the remaining pages with `docling.rs`, merging by page index before feeding the Markdown/JSON to your LLM.

> **Tip for scientific corpora**: If most of your PDFs are scientific papers with equations, defaulting PDFs to `OarOCR` and using `docling.rs` for non-PDFs and clearly non-math PDFs is simpler and yields cleaner LaTeX for ontology extraction.
