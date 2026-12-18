using FastDCTs
using Test
using LinearAlgebra
using AbstractFFTs
using StaticArrays
using FFTW
using ForwardDiff
using JLD2
using Bumper

include("test_utils.jl")

@testset "FastDCTs" begin
    include("test_transforms.jl")
    include("test_orderings.jl")
    include("test_views.jl")
    include("test_alignment.jl")
    include("test_plans.jl")
    include("test_errors.jl")
    include("test_lazy_cache.jl")
    include("test_batches.jl")
end
