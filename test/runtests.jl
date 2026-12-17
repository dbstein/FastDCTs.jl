using FastDCTs
using Test
using LinearAlgebra
using StaticArrays
using FFTW
using ForwardDiff
using JLD2
using Bumper

include("test_utils.jl")

@testset "FastDCTs" begin
    @testset "FFT Chebyshev" begin
        include("test_fft_chebyshev.jl")
    end
    # these have their own @testsets
    include("test_fft_chebyshev_rectangular.jl")
    include("test_orderings.jl")
    include("test_views.jl")
    include("test_alignment.jl")
    include("test_plan_cache.jl")
    include("test_errors.jl")
    include("test_lazy_cache.jl")
end
