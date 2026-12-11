# OarOCR

[![Build Status](https://github.com/bdklahn/OarOCR.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/bdklahn/OarOCR.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

A Julia wrapper for [`oar-ocr-cli`](https://github.com/GreatV/oar-ocr) (`oar`), providing OCR, document layout/structure analysis, and vision-language page parsing for images and PDFs.

On first use, `OarOCR.jl` compiles `oar-ocr-cli` into Julia's `Scratch.jl` space using [`RustToolChain.jl`](https://github.com/AtelierArith/RustToolChain.jl) (no pre-installed Rust required) and caches downloaded model weights in `Scratch.jl` via `OAR_HOME`.

## Quick Start

```julia
using OarOCR

# Optional: compile the `oar` binary ahead of time
prewarm!()

# Vision-language page parsing (defaults to PaddleOCR-VL-1.8; uses Metal on Apple Silicon)
md = parse_doc("document.pdf"; pages = "1-3", format = "markdown")

# Fast ONNX OCR + reading order + inline LaTeX math
md_indra = indra("page.png"; math = true)

# Document structure analysis (PP-StructureV3 + PP-DocLayoutV4 + tables)
json_struct = structure("report.pdf"; pages = "1", format = "json")

# Batch-process a directory of PDFs/images into an output folder (loads weights once)
parse_doc("papers_dir/"; output = "parsed_out/")

# Batch-process multiple files into a Vector{String} (one per input, weights loaded once)
docs = ocr_batch(structure, ["a.pdf", "b.png"]; format = "markdown")

# Supported input extensions (`OarOCR.INPUT_EXTENSIONS`); subprocess failures throw `OarOCRError`
```

## Backends

Backend detection defaults to `"metal"` on Apple Silicon, `"cuda"` on Linux when both `nvcc` and `/dev/nvidia0` are present, and `"cpu"` otherwise. You can persistently override this with `set_backend!`:

```julia
set_backend!("cpu")   # "auto", "metal", "cuda", or "cpu"
```

On Apple Silicon, `parse_doc` automatically selects Metal under `device = "auto"`; for `indra` and `structure`, pass `device = "coreml"` (or `"metal"`) explicitly to use CoreML instead of CPU.
