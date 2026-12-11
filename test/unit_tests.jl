@testitem "Backend detection and preferences" begin
    using Preferences

    @test OarOCR.VALID_BACKENDS == ("auto", "metal", "cuda", "cpu")
    @test OarOCR.detect_backend() in ("metal", "cuda", "cpu")

    @test_throws ArgumentError set_backend!("invalid")
    @test_throws ArgumentError set_backend!("")

    had_pref = Preferences.has_preference(OarOCR, "backend")
    prev_pref = Preferences.load_preference(OarOCR, "backend", "auto")
    try
        for b in ("cpu", "metal", "cuda")
            @test set_backend!(b) == b
            @test OarOCR.detect_backend() == b
        end
        @test set_backend!("auto") == "auto"
        @test OarOCR.detect_backend() in ("metal", "cuda", "cpu")
    finally
        if had_pref
            Preferences.set_preferences!(OarOCR, "backend" => prev_pref; force = true)
        else
            Preferences.delete_preferences!(OarOCR, "backend"; force = true)
        end
    end
end

@testitem "Scratch keys and model cache dir" begin
    key = OarOCR._scratch_key("cpu")
    @test occursin(OarOCR.OAR_VERSION, key)
    @test occursin("cpu", key)
    @test key != OarOCR._scratch_key("cuda")

    cache = OarOCR.model_cache_dir()
    @test isdir(cache)
end

@testitem "Command construction and environment preservation" begin
    base = Cmd(`echo hello`; dir = tempdir(), env = ["RUSTC" => "/custom/rustc", "FOO" => "bar"])
    extended = OarOCR._cmd_with_args(base, ["--version", "--locked"])
    @test extended.exec == ["echo", "hello", "--version", "--locked"]
    @test extended.dir == base.dir
    @test extended.env == base.env

    args = String["parse"]
    OarOCR._push_common!(args; pages = nothing, dpi = nothing, format = nothing, device = nothing)
    @test args == ["parse"]

    OarOCR._push_common!(args; pages = "1-3,5", dpi = 200, format = "json", device = "cpu", output = "out_dir")
    @test args == ["parse", "--pages", "1-3,5", "--dpi", "200", "--format", "json", "--device", "cpu", "--output", "out_dir"]

    @test_throws ArgumentError oar_bin(; backend = "unsupported_backend")
    @test_throws ArgumentError oar_bin(; backend = SubString("auto", 1, 4))
    @test_throws ArgumentError prewarm!(; backend = "unsupported_backend")

    @test OarOCR._parse_cargo_version("cargo 1.95.0 (abc 2026-01-01)") == v"1.95.0"
    @test OarOCR._parse_cargo_version("cargo 1.100.1") == v"1.100.1"
    @test OarOCR._parse_cargo_version("not cargo") === nothing

    @test isdefined(OarOCR.RustToolChain, :cargo_cmd_from_artifacts)
    @test hasmethod(OarOCR.RustToolChain.cargo_cmd_from_artifacts, Tuple{})
end

@testitem "CLI argument builders" begin
    @test OarOCR._parse_args("doc.pdf") == [
        "parse", "--source", "huggingface",
        "--dpi", "144", "--format", "markdown", "--device", "auto", "doc.pdf",
    ]
    @test OarOCR._parse_args(
        "doc.pdf";
        model = "zai-org/GLM-OCR", pages = "1-2", dpi = 200,
        format = "json", device = "metal", source = "modelscope", output = "parsed",
    ) == [
        "parse", "--source", "modelscope", "--model", "zai-org/GLM-OCR",
        "--pages", "1-2", "--dpi", "200", "--format", "json", "--device", "metal",
        "--output", "parsed", "doc.pdf",
    ]

    @test OarOCR._indra_args("page.png") == [
        "indra", "--math", "--dpi", "144", "--format", "markdown", "--device", "auto", "page.png",
    ]
    @test OarOCR._indra_args("page.png"; math = false, workers = 4, format = "text", device = "cpu", output = "indra_out") == [
        "indra", "--workers", "4", "--dpi", "144", "--format", "text", "--device", "cpu", "--output", "indra_out", "page.png",
    ]

    @test OarOCR._structure_args("scan.pdf"; pages = "3", device = "coreml", output = "struct_out") == [
        "structure", "--pages", "3", "--dpi", "144", "--format", "markdown", "--device", "coreml", "--output", "struct_out", "scan.pdf",
    ]
end

@testitem "Directory and multi-file input collection" begin
    mktempdir() do dir
        a = joinpath(dir, "a.pdf")
        b = joinpath(dir, "b.PNG")
        ignored = joinpath(dir, "notes.txt")
        sub = joinpath(dir, "nested")
        mkdir(sub)
        c = joinpath(sub, "c.jpg")

        for f in (a, b, ignored, c)
            touch(f)
        end

        @test OarOCR._collect_inputs(dir) == [a, b]
        @test OarOCR._collect_inputs(dir; recursive = true) == [a, b, c]
        @test OarOCR._collect_inputs([b, a]) == [b, a]

        args = OarOCR._parse_args(dir; output = "out")
        @test args[end-1:end] == [a, b]
        @test "--output" in args

        empty_dir = joinpath(dir, "empty")
        mkdir(empty_dir)
        @test_throws ArgumentError OarOCR._collect_inputs(empty_dir)
        @test_throws ArgumentError OarOCR._collect_inputs(String[])
    end
end
