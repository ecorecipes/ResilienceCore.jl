using ResilienceCore
using Test
using LinearAlgebra
using StructuredPopulationCore: StructuredPopulationCore

@testset "ResilienceCore" begin
    include("test_dispatch.jl")
    include("test_consistency.jl")
    include("test_projection.jl")
    include("test_markov_periodic.jl")
    include("test_community.jl")
    include("test_linearise.jl")
    include("test_affine_periodic.jl")
    include("test_signs.jl")
    include("test_audit.jl")
    include("test_naturality.jl")
    include("test_lumping_surrogate.jl")
    include("test_b5_transient_recovery.jl")
    include("test_p1_gaps.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
