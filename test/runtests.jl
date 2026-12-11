using OarOCR
using Test
using Aqua
using JET

@testset "OarOCR.jl" begin
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(OarOCR)
    end
    @testset "Code linting (JET.jl)" begin
        JET.test_package(OarOCR; target_defined_modules = true)
    end
    # Write your tests here.
end
