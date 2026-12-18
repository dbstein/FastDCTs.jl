# The CPU tests run by default, in under a minute. Two more sets run on request, and in CI:
#
#     Pkg.test("FastDCTs"; test_args = ["gpu", "aqua"])
#
# "gpu": the GPU batches on JLArrays (GPU arrays in CPU memory, through the same kernels),
# about 45 s, mostly FFTL compiling its kernels. Real GPUs: test/cuda, test/metal.
# "aqua": Aqua.jl's package checks, about 10 s; with "gpu" also of the FFTL extension.

const TEST_GPU = "gpu" in ARGS
const TEST_AQUA = "aqua" in ARGS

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
TEST_AQUA && import Aqua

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
    TEST_AQUA && include("test_aqua.jl")
end
