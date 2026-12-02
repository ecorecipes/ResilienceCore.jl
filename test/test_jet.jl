using JET
using ResilienceCore
using Test

@testset "JET static analysis" begin
    JET.test_package(ResilienceCore; target_modules = (ResilienceCore,), toplevel_logger = nothing)
end
