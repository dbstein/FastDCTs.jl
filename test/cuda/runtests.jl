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

    # The classes through FFTL run on streams of the plan's own (ext/FastDCTsCUDAExt.jl): after
    # the work queued before the call on the task's stream, and before the work queued after.
    # Enough segments that a class missing either wait would read or show unfinished data.
    @testset "streams, $T" for T in (Float32, Float64)
        V = SVector{3, T}
        s, Lx, Lc = random_segments(repeat([(16, 16), (48, 40), (96, 96), (160, 160), (224, 200)], 4000);
                                    rx = 1, rc = 3)
        X = myrand(V, Lx)
        p = plan_chebyshev_transform(V, s; ntasks = 1)
        q = plan_chebyshev_transform(V, s; backend = CUDABackend())
        @test q.exec.streams isa Base.get_extension(FastDCTs, :FastDCTsCUDAExt).ClassStreams
        @test length(q.exec.fftl) == 4 && q.exec.onepass_tiles > 0
        Cp = mul!(zeros(T, Lc), p, X)
        Xs = CuArray(X)
        for _ in 1:3
            Xd, Cd, Cd2 = CUDA.zeros(V, Lx), CUDA.zeros(T, Lc), CUDA.zeros(T, Lc)
            Xd .= Xs .* one(T)           # queued, unfinished when mul! queues the classes
            mul!(Cd, q, Xd)
            Cd2 .= Cd .* one(T)          # queued on the task's stream after the call
            @test relative_error(Array(Cd2), Cp) < tolerance(T)
        end
        # from another task, on that task's stream
        Cd = fetch(Threads.@spawn (Cd = CUDA.zeros(T, Lc); mul!(Cd, q, Xs); Array(Cd)))
        @test relative_error(Cd, Cp) < tolerance(T)
        # one class and no one-pass kernel: no streams
        s1, _, _ = random_segments(fill((48, 48), 10); rx = 1, rc = 3)
        @test plan_chebyshev_transform(V, s1; backend = CUDABackend()).exec.streams === nothing
    end
end
