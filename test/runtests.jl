using FastDCTs
using Test
using LinearAlgebra
using StaticArrays
using FFTW
using ForwardDiff

include("test_utils.jl")

@testset "FastDCTs" begin
    @testset "FFT Chebyshev" begin
        include("test_fft_chebyshev.jl")
    end
    include("test_fft_chebyshev_rectangular.jl")  # has its own @testset
    include("test_lazy_cache.jl")
end
