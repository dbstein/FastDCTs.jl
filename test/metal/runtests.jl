# The GPU batch tests on an Apple GPU, thorough, in Float32 (Metal has no Float64): a few
# minutes, most of it compiling FFTL's kernels. From the package's directory:
#     julia --project=test/metal -e 'using Pkg; Pkg.instantiate()'     # once
#     julia --project=test/metal test/metal/runtests.jl
using FastDCTs, Test, LinearAlgebra, StaticArrays, ForwardDiff, JLD2
using Metal
import FFTL

Metal.functional() || error("Metal.jl finds no usable GPU")
include(joinpath(@__DIR__, "..", "test_utils.jl"))
include(joinpath(@__DIR__, "..", "gpu_batch_tests.jl"))

@testset "FastDCTs GPU batches, Metal" begin
    test_gpu_batches(MtlArray; floats = (Float32,))
end
