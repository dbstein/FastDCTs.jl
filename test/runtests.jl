using FastDCTs
using Test
using LinearAlgebra
using AbstractFFTs
using StaticArrays
using FFTW
using ForwardDiff
using JLD2
using Bumper
using JLArrays
import FFTL

include("test_utils.jl")
include("gpu_batch_tests.jl")

@testset "FastDCTs" begin
    include("test_transforms.jl")
    include("test_orderings.jl")
    include("test_views.jl")
    include("test_alignment.jl")
    include("test_plans.jl")
    include("test_errors.jl")
    include("test_lazy_cache.jl")
    include("test_batches.jl")
    @testset "GPU batches, on JLArrays" begin
        test_gpu_batches(JLArray; thorough = false)
    end
end
