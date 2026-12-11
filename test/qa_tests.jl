@testitem "Code quality (Aqua.jl)" begin
    using Aqua
    Aqua.test_all(OarOCR; deps_compat = (check_extras = (; ignore = [:Test]),))
end

@testitem "Code linting (JET.jl)" begin
    using JET
    JET.test_package(OarOCR; target_modules = (OarOCR,))
end
