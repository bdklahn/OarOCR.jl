module OarOCR

using Pidfile: mkpidlock
using Preferences: Preferences, @load_preference, @set_preferences!
using RustToolChain
using Scratch: @get_scratch!

export oar_bin, oar_cmd, prewarm!, set_backend!
export parse_doc, indra, structure
export OarOCRError, ocr_batch
public INPUT_EXTENSIONS

"""
    OarOCRError(message::String, exitcode::Int)

Exception thrown when the `oar` subprocess exits non-zero. `message` holds captured stderr.
"""
struct OarOCRError <: Exception
    message::String
    exitcode::Int
end

Base.showerror(io::IO, err::OarOCRError) =
    err.exitcode == 0 ?
        print(io, "OarOCRError: ", err.message) :
        print(io, "OarOCRError (exit ", err.exitcode, "): ", err.message)

# Run `cmd`, returning stdout; throw `OarOCRError` (with stderr) on non-zero exit or signal.
function _run_capture(cmd::Cmd)::String
    out = IOBuffer()
    err = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
    if !success(proc)
        msg = strip(String(take!(err)))
        if proc.termsignal != 0
            sig = "killed by signal $(proc.termsignal)"
            msg = isempty(msg) ? sig : "$msg ($sig)"
        end
        throw(OarOCRError(msg, proc.exitcode))
    end
    return String(take!(out))
end

const OAR_VERSION = "0.11.2"
const MIN_RUST_VERSION = v"1.95.0"
const COMPILE_BACKENDS = ("metal", "cuda", "cpu")
const VALID_BACKENDS = ("auto", COMPILE_BACKENDS...)
const INPUT_EXTENSIONS = (
    ".pdf", ".png", ".jpg", ".jpeg", ".webp",
    ".bmp", ".tif", ".tiff", ".gif", ".pnm", ".ico",
)

"""
    detect_backend() -> String

Select the accelerator backend (`"metal"`, `"cuda"`, or `"cpu"`).
Respects the `"backend"` preference set via `set_backend!`.
"""
function detect_backend()::String
    pref = @load_preference("backend", "auto")
    pref != "auto" && return pref

    if Sys.isapple() && Sys.ARCH === :aarch64
        return "metal"
    elseif Sys.islinux() && Sys.which("nvcc") !== nothing && ispath("/dev/nvidia0")
        return "cuda"
    end
    return "cpu"
end

"""
    set_backend!(backend::AbstractString)

Persistently override backend detection (`"auto"`, `"metal"`, `"cuda"`, or `"cpu"`).
"""
function set_backend!(backend::AbstractString)
    backend in VALID_BACKENDS || throw(ArgumentError("backend must be one of $(VALID_BACKENDS)"))
    @set_preferences!("backend" => String(backend))
    @info "OarOCR backend preference set to $(backend)."
    return backend
end

function _scratch_key(backend::String)
    return "oar-cli-$(OAR_VERSION)-$(Sys.ARCH)-$(Sys.KERNEL)-$(backend)"
end

"""
    model_cache_dir() -> String

Scratch directory used to cache downloaded model weights (cleaned up by `Pkg.gc()`).
"""
model_cache_dir() = @get_scratch!("oar-models")

function _cmd_with_args(base::Cmd, extra::Vector{String})::Cmd
    return Cmd(Cmd([base.exec; extra]); dir = base.dir, env = base.env)
end

function _parse_cargo_version(ver_str::AbstractString)::Union{Nothing,VersionNumber}
    m = match(r"cargo\s+(\d+\.\d+\.\d+)", ver_str)
    cap = m === nothing ? nothing : m.captures[1]
    return cap === nothing ? nothing : VersionNumber(cap)
end

function _cargo_version(c::Cmd)::Union{Nothing,VersionNumber}
    ver_str = try
        read(_cmd_with_args(c, ["--version"]), String)
    catch
        return nothing
    end
    return _parse_cargo_version(ver_str)
end

function _cargo_cmd()::Cmd
    if Sys.which("cargo") !== nothing
        c = RustToolChain.cargo()
        ver = _cargo_version(c)
        ver !== nothing && ver >= MIN_RUST_VERSION && return c
        @info "System cargo missing or older than $(MIN_RUST_VERSION); using RustToolChain artifact."
    end

    if !isdefined(RustToolChain, :cargo_cmd_from_artifacts)
        error(
            "System cargo is missing or older than $(MIN_RUST_VERSION), and RustToolChain.cargo_cmd_from_artifacts is unavailable. " *
            "Please install or upgrade Rust (>= $(MIN_RUST_VERSION)), e.g. via `rustup update`.",
        )
    end
    c = RustToolChain.cargo_cmd_from_artifacts()
    ver = _cargo_version(c)
    if ver === nothing
        error("Failed to determine RustToolChain artifact cargo version.")
    elseif ver < MIN_RUST_VERSION
        error("RustToolChain artifact cargo ($(ver)) is older than required $(MIN_RUST_VERSION).")
    end
    return c
end

"""
    oar_bin(; backend = detect_backend(), force_rebuild = false) -> String

Return the path to the compiled `oar` binary in Scratch space, compiling it
lazily with `RustToolChain` if missing.
"""
function oar_bin(; backend::AbstractString = detect_backend(), force_rebuild::Bool = false)::String
    b = String(backend)
    b in COMPILE_BACKENDS || throw(ArgumentError("Unsupported backend: $b"))

    root = @get_scratch!(_scratch_key(b))
    exe = joinpath(root, "bin", Sys.iswindows() ? "oar.exe" : "oar")
    (!force_rebuild && isfile(exe)) && return exe

    mkpidlock(joinpath(root, ".build.lock")) do
        (!force_rebuild && isfile(exe)) && return exe

        args = String[
            "install", "oar-ocr-cli",
            "--version", OAR_VERSION,
            "--root", root,
            "--locked",
        ]
        force_rebuild && push!(args, "--force")

        if b == "metal"
            append!(args, ["--features", "metal"])
        elseif b == "cuda"
            append!(args, ["--features", "cuda"])
        end

        @info "Compiling oar-ocr-cli v$(OAR_VERSION) for backend=$(b)..."
        c = _cargo_cmd()
        mktempdir() do tmp_target
            cmd = addenv(_cmd_with_args(c, args), "CARGO_TARGET_DIR" => tmp_target)
            run(cmd)
        end
    end

    isfile(exe) || error("Expected compiled binary at $exe after cargo install.")
    return exe
end

"""
    prewarm!(; backend = detect_backend(), force_rebuild = false) -> String

Trigger compilation ahead of time (useful on HPC login nodes or setup scripts).
"""
prewarm!(; backend::AbstractString = detect_backend(), force_rebuild::Bool = false) =
    oar_bin(; backend, force_rebuild)

"""
    oar_cmd(args; backend = detect_backend()) -> Cmd

Construct a `Cmd` for `oar` with cache directories directed into `Scratch.jl`.
"""
function oar_cmd(args; backend::AbstractString = detect_backend())::Cmd
    exe = oar_bin(; backend)
    cache = model_cache_dir()
    oar_home = get(ENV, "OAR_HOME", "")
    return addenv(`$exe $args`, "OAR_HOME" => isempty(oar_home) ? cache : oar_home)
end

"""
    ocr_batch(fn, paths; format = "markdown", kwargs...) -> Vector{String}

Run one `oar` invocation (`fn` is [`parse_doc`](@ref), [`indra`](@ref) or [`structure`](@ref))
over many `paths`, loading model weights once, and return one Markdown/text string per path.

Inputs are staged under unique numeric names in a temporary directory (so equal file stems in
different directories cannot collide), and `oar`'s output files are mapped back to their inputs:
`<n>.md` for an image, `<n>_p<page>.md` for each PDF page (joined in page order with a blank
line). `format = "json"` is not supported (per-page JSON files cannot be merged); throws
`OarOCRError` if `oar` fails or produces no output for an input.
"""
function ocr_batch(
    fn,
    paths::AbstractVector{<:AbstractString};
    format::AbstractString = "markdown",
    kwargs...,
)::Vector{String}
    format in ("markdown", "text") ||
        throw(ArgumentError("ocr_batch supports format \"markdown\" or \"text\", got $(repr(format))"))
    isempty(paths) && return String[]
    return mktempdir() do tmp
        indir = joinpath(tmp, "in")
        outdir = joinpath(tmp, "out")
        mkpath(indir)
        staged = String[]
        for (i, p) in enumerate(paths)
            isfile(p) || throw(ArgumentError("input file does not exist: $p"))
            dst = joinpath(indir, string(i, lowercase(splitext(p)[2])))
            try
                symlink(abspath(p), dst)
            catch
                cp(p, dst)
            end
            push!(staged, dst)
        end
        fn(staged; format, output = outdir, kwargs...)
        pages = [Pair{Int,String}[] for _ in paths]
        isdir(outdir) || throw(OarOCRError("oar wrote no output directory", 0))
        for f in readdir(outdir)
            m = match(r"^(\d+)(?:_p(\d+))?\.[A-Za-z0-9]+$", f)
            m === nothing && continue
            i = parse(Int, m.captures[1]::SubString{String})
            1 <= i <= length(paths) || continue
            page = m.captures[2] === nothing ? 0 : parse(Int, m.captures[2]::SubString{String})
            push!(pages[i], page => read(joinpath(outdir, f), String))
        end
        return map(enumerate(paths)) do (i, p)
            isempty(pages[i]) && throw(OarOCRError("oar produced no output for $p", 0))
            join((strip(t) for (_, t) in sort!(pages[i]; by = first)), "\n\n")
        end
    end
end

function _push_common!(args::Vector{String}; pages, dpi, format, device, output = nothing)
    pages !== nothing  && append!(args, ["--pages", string(pages)])
    dpi !== nothing    && append!(args, ["--dpi", string(dpi)])
    format !== nothing && append!(args, ["--format", string(format)])
    device !== nothing && append!(args, ["--device", string(device)])
    output !== nothing && append!(args, ["--output", string(output)])
    return args
end

function _is_supported_input(path::AbstractString)::Bool
    return isfile(path) && lowercase(splitext(path)[2]) in INPUT_EXTENSIONS
end

function _collect_inputs(path::AbstractString; recursive::Bool = false)::Vector{String}
    p = String(path)
    isdir(p) || return String[p]

    files = String[]
    if recursive
        for (root, _, filenames) in walkdir(p)
            for name in filenames
                full = joinpath(root, name)
                _is_supported_input(full) && push!(files, full)
            end
        end
    else
        for full in readdir(p; join = true)
            _is_supported_input(full) && push!(files, full)
        end
    end
    sort!(files)
    isempty(files) && throw(ArgumentError("No supported image or PDF files found in directory: $p"))
    return files
end

function _collect_inputs(paths::AbstractVector{<:AbstractString}; recursive::Bool = false)::Vector{String}
    files = String[]
    for p in paths
        append!(files, _collect_inputs(p; recursive))
    end
    isempty(files) && throw(ArgumentError("At least one input file is required."))
    return files
end

const DEFAULT_PARSE_MODEL = "PaddlePaddle/PaddleOCR-VL-1.8"

function _parse_args(
    path::Union{AbstractString,AbstractVector{<:AbstractString}};
    model::Union{Nothing,AbstractString} = DEFAULT_PARSE_MODEL,
    pages::Union{Nothing,AbstractString} = nothing,
    dpi::Int = 144,
    format::AbstractString = "markdown",
    device::AbstractString = "auto",
    source::AbstractString = "huggingface",
    output::Union{Nothing,AbstractString} = nothing,
    recursive::Bool = false,
)::Vector{String}
    args = String["parse", "--source", String(source)]
    model !== nothing && append!(args, ["--model", String(model)])
    _push_common!(args; pages, dpi, format, device, output)
    append!(args, _collect_inputs(path; recursive))
    return args
end

"""
    parse_doc(path; model = "PaddlePaddle/PaddleOCR-VL-1.8", pages = nothing, dpi = 144, format = "markdown",
              device = "auto", source = "huggingface", output = nothing,
              recursive = false, backend = detect_backend()) -> String

Run `oar parse` (vision-language page parsing; defaults to PaddleOCR-VL-1.8)
and return stdout. `path` may be a file, a directory of images/PDFs (pass
`recursive = true` to include subdirectories), or a vector of paths; all inputs
are passed to a single `oar` invocation so model weights load once. When `output`
is set to a directory path, `oar` writes one file per image or PDF page there
instead of printing to stdout. On Apple Silicon with `backend == "metal"`,
`--device auto` automatically selects Metal.
"""
function parse_doc(
    path::Union{AbstractString,AbstractVector{<:AbstractString}};
    model::Union{Nothing,AbstractString} = DEFAULT_PARSE_MODEL,
    pages::Union{Nothing,AbstractString} = nothing,
    dpi::Int = 144,
    format::AbstractString = "markdown",
    device::AbstractString = "auto",
    source::AbstractString = "huggingface",
    output::Union{Nothing,AbstractString} = nothing,
    recursive::Bool = false,
    backend::AbstractString = detect_backend(),
)::String
    args = _parse_args(path; model, pages, dpi, format, device, source, output, recursive)
    return _run_capture(oar_cmd(args; backend))
end

function _indra_args(
    path::Union{AbstractString,AbstractVector{<:AbstractString}};
    pages::Union{Nothing,AbstractString} = nothing,
    dpi::Int = 144,
    format::AbstractString = "markdown",
    math::Bool = true,
    device::AbstractString = "auto",
    workers::Union{Nothing,Int} = nothing,
    output::Union{Nothing,AbstractString} = nothing,
    recursive::Bool = false,
)::Vector{String}
    args = String["indra"]
    math && push!(args, "--math")
    workers !== nothing && append!(args, ["--workers", string(workers)])
    _push_common!(args; pages, dpi, format, device, output)
    append!(args, _collect_inputs(path; recursive))
    return args
end

"""
    indra(path; pages = nothing, dpi = 144, format = "markdown", math = true,
          device = "auto", workers = nothing, output = nothing,
          recursive = false, backend = detect_backend()) -> String

Run `oar indra` (Datalab's fast ONNX OCR + reading order + optional inline LaTeX).
`path` may be a file, a directory of images/PDFs (`recursive = true` for
subdirectories), or a vector of paths. When `output` is set to a directory path,
`oar` writes one file per image or PDF page there instead of printing to stdout.
On Apple Silicon, `device = "auto"` runs on CPU; pass `device = "coreml"` (or
`"metal"`) explicitly to use CoreML.
"""
function indra(
    path::Union{AbstractString,AbstractVector{<:AbstractString}};
    pages::Union{Nothing,AbstractString} = nothing,
    dpi::Int = 144,
    format::AbstractString = "markdown",
    math::Bool = true,
    device::AbstractString = "auto",
    workers::Union{Nothing,Int} = nothing,
    output::Union{Nothing,AbstractString} = nothing,
    recursive::Bool = false,
    backend::AbstractString = detect_backend(),
)::String
    args = _indra_args(path; pages, dpi, format, math, device, workers, output, recursive)
    return _run_capture(oar_cmd(args; backend))
end

function _structure_args(
    path::Union{AbstractString,AbstractVector{<:AbstractString}};
    pages::Union{Nothing,AbstractString} = nothing,
    dpi::Int = 144,
    format::AbstractString = "markdown",
    device::AbstractString = "auto",
    output::Union{Nothing,AbstractString} = nothing,
    recursive::Bool = false,
)::Vector{String}
    args = String["structure"]
    _push_common!(args; pages, dpi, format, device, output)
    append!(args, _collect_inputs(path; recursive))
    return args
end

"""
    structure(path; pages = nothing, dpi = 144, format = "markdown",
              device = "auto", output = nothing, recursive = false,
              backend = detect_backend()) -> String

Run `oar structure` (PP-StructureV3 + PP-DocLayoutV4 + table models).
`path` may be a file, a directory of images/PDFs (`recursive = true` for
subdirectories), or a vector of paths. When `output` is set to a directory path,
`oar` writes one file per image or PDF page there instead of printing to stdout.
On Apple Silicon, `device = "auto"` runs on CPU; pass `device = "coreml"` (or
`"metal"`) explicitly to use CoreML.
"""
function structure(
    path::Union{AbstractString,AbstractVector{<:AbstractString}};
    pages::Union{Nothing,AbstractString} = nothing,
    dpi::Int = 144,
    format::AbstractString = "markdown",
    device::AbstractString = "auto",
    output::Union{Nothing,AbstractString} = nothing,
    recursive::Bool = false,
    backend::AbstractString = detect_backend(),
)::String
    args = _structure_args(path; pages, dpi, format, device, output, recursive)
    return _run_capture(oar_cmd(args; backend))
end

end # module
