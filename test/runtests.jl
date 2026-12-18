# The CPU tests run by default. The GPU batches on JLArrays (GPU arrays in CPU memory, through
# the same kernels) take about 50 s more, mostly FFTL compiling its kernels, so they run only
# on request: Pkg.test("FastDCTs"; test_args = ["gpu"]). Real GPUs: test/cuda, test/metal.

const TEST_GPU = "gpu" in ARGS

using FastDCTs
using Test
using LinearAlgebra
using AbstractFFTs
using StaticArrays
using FFTW
using ForwardDiff
using JLD2
using Bumper
if TEST_GPU
    using JLArrays
    import FFTL
end

include("test_utils.jl")
TEST_GPU && include("gpu_batch_tests.jl")

@testset "FastDCTs" begin
    include("test_transforms.jl")
    include("test_orderings.jl")
    include("test_views.jl")
    include("test_alignment.jl")
    include("test_plans.jl")
    include("test_errors.jl")
    include("test_lazy_cache.jl")
    include("test_batches.jl")
    if TEST_GPU
        @testset "GPU batches, on JLArrays" begin
            test_gpu_batches(JLArray; floats = (Float64,), thorough = false)
        end
    end
end
