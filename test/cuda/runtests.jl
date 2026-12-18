# The GPU batch tests on an NVIDIA GPU, thorough: a few minutes, most of it compiling FFTL's
# kernels. From the package's directory:
#     julia --project=test/cuda -e 'using Pkg; Pkg.instantiate()'     # once
#     julia --project=test/cuda test/cuda/runtests.jl
using FastDCTs, Test, LinearAlgebra, StaticArrays, ForwardDiff, JLD2
using CUDA
import FFTL

CUDA.functional() || error("CUDA.jl finds no usable GPU")
include(joinpath(@__DIR__, "..", "test_utils.jl"))
include(joinpath(@__DIR__, "..", "gpu_batch_tests.jl"))

@testset "FastDCTs GPU batches, CUDA ($(CUDA.name(CUDA.device())))" begin
    test_gpu_batches(CuArray)
end
