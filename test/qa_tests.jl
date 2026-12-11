@testitem "Code quality (Aqua.jl)" begin
    using Aqua
    Aqua.test_all(OarOCR)
end

@testitem "Code linting (JET.jl)" begin
    using JET
    JET.test_package(OarOCR; target_modules = (OarOCR,))
end
