using Aqua
using ResilienceCore
using Test

@testset "Aqua.jl" begin
    Aqua.test_all(ResilienceCore)
end
