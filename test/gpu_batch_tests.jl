# Batches on GPUs (GPUBatchedDCTPlan), for the GPU array type AT: the same results as the CPU's
# batched plans, to rounding, with everything outside the segments left as it was; inverses;
# plans made from arrays and from types; errors; saving. runtests.jl runs these with JLArrays
# (GPU arrays in CPU memory, run through the same kernels) when asked to; test/cuda and
# test/metal with real GPUs. Needs FFTL loaded, and test_utils.jl.
#
# Every size goes through FFTL, which compiles its kernels on first use: about 20 s once, then
# 1–3 s for each new size and shape of its workgroups; with `onepass = true`, sizes N that are
# powers of two go through the one-pass kernel instead (compiled once per value type and kind),
# and the batches are tested both ways. `thorough = false` is one value type on a few shapes,
# all reused (about 50 s on JLArrays, nearly all compiling); the GPU runs are thorough (about 8
# minutes on an RTX A6000).

# The largest difference between the floats of a and b, relative to the largest float of b.
relative_error(a, b) = maximum(abs, flat(a) - flat(b)) / max(1, maximum(abs, flat(b)))
tolerance(::Type{Float64}) = 1e-13
tolerance(::Type{Float32}) = 2e-6

function test_gpu_batches(AT; floats = (Float64, Float32), thorough = true)
    backend = FastDCTs._backend(AT(zeros(Float32, 1)))
    # (N = 1, 2, 5, 7, 33: FFTL's DCTs in several kernels, the others in one; n < N and n = N;
    # 50 segments of N = 32: a class FFTL pads to more segments, and one over several tiles of
    # the one-pass kernel, for every value type. For the one-pass kernel, N = 4, 8, 16, 32, 64,
    # 128: its FFT with one radix-2 stage, one radix-2² pass, both, two passes, both again, three
    # passes; N = 1 and 2 go through FFTL.)
    many = fill((32, 20), 50)
    sizes = thorough ? [(1, 1), (2, 2), (2, 1), (4, 3), (8, 8), (5, 3), (16, 16), (16, 9), (16, 16), (33, 20),
                        (64, 64), (64, 1), (64, 64), (7, 7), (128, 100), many...] :
                       [(1, 1), (5, 3), (16, 16), (16, 9), (16, 16), many...]
    # (lean: the same FFTL shapes as the Chebyshev batches, which FFTL has compiled already)
    square = thorough ? [(N, N) for (N, _) in sizes] : [(1, 1), (5, 5), (16, 16), (16, 16)]

    @testset "$T" for T in floats
        DualT = ForwardDiff.Dual{Nothing, T, 4}
        # (value type, element type of the values' array, of the coefficients' array)
        cases = [(T, T, T),
                 (SVector{3, T}, SVector{3, T}, T),
                 (SVector{3, DualT}, SVector{3, DualT}, SVector{3, DualT}),
                 (Complex{T}, T, Complex{T})]
        if !thorough   # one case, as JellySim stores them: values in SVectors, coefficients in floats
            cases = cases[2:2]
        end
        tol = tolerance(T)

        @testset "Chebyshev, $V, values in $EX, coefficients in $EC, $ordering points, onepass = $onepass" for (V, EX, EC) in cases,
                ordering in (:increasing, :decreasing), onepass in (false, true)
            rx, rc = sizeof(V) ÷ sizeof(EX), sizeof(V) ÷ sizeof(EC)
            s, Lx, Lc = random_segments(sizes; rx, rc)
            X, C = myrand(EX, Lx), myrand(EC, Lc)
            p = plan_chebyshev_transform(V, s; ordering, ntasks = 1)
            q = plan_chebyshev_transform(V, s; ordering, backend, onepass)
            @test q isa FastDCTs.GPUBatchedDCTPlan
            classes = unique(zip(s.N, s.n))
            in_one_pass = count(((N, _),) -> onepass && N >= 4 && ispow2(N), classes)
            @test length(q.exec.fftl) == length(classes) - in_one_pass
            # (the one-pass tiles: at least one per class, more for the 50 segments of N = 32)
            @test q.exec.onepass_tiles > in_one_pass || (in_one_pass == 0 && q.exec.onepass_tiles == 0)
            @test inv(q).onepass == onepass
            @test typeof(inv(q)) === typeof(plan_ichebyshev_transform(V, s; ordering, backend, onepass))
            Cp = mul!(copy(C), p, X)
            Cd = AT(C)
            @test mul!(Cd, q, AT(X)) === Cd
            @test relative_error(Array(Cd), Cp) < tol
            # back: the GPU's coefficients through both inverses
            C = Array(Cd)
            Xp = mul!(copy(X), inv(p), C)
            Xd = AT(X)
            mul!(Xd, inv(q), AT(C))
            @test relative_error(Array(Xd), Xp) < tol
        end

        # A large N (with a small one). With onepass = true: one-pass tiles grown to hold
        # N = 1024 (with N = 8 in the same tiles), and past local memory, FFTL for N = 1024.
        @testset "N = 1024, $V, onepass = $onepass" for V in (thorough ? (SVector{3, T}, SVector{3, DualT}) : ()),
                                                         onepass in (false, true)
            s, Lx, Lc = random_segments([(1024, 700), (8, 5)])
            X, C = myrand(V, Lx), myrand(V, Lc)
            q = plan_chebyshev_transform(V, s; backend, onepass)
            @test length(q.exec.fftl) == (onepass ? (sizeof(V) * 1024 > 32768) : 2)
            Cd = AT(C)
            mul!(Cd, q, AT(X))
            @test relative_error(Array(Cd), mul!(copy(C), plan_chebyshev_transform(V, s; ntasks = 1), X)) < tol
            Xd = AT(X)
            mul!(Xd, inv(q), Cd)
            @test relative_error(Array(Xd), mul!(copy(X), plan_ichebyshev_transform(V, s; ntasks = 1), Array(Cd))) < tol
        end

        @testset "orthonormal DCTs, $V, onepass = $onepass" for (V, EX, EC) in (thorough ? cases : T === first(floats) ? cases[1:1] : []),
                                                                 onepass in (false, true)
            rx, rc = sizeof(V) ÷ sizeof(EX), sizeof(V) ÷ sizeof(EC)
            s, Lx, Lc = random_segments(square; rx, rc)
            X, C = myrand(EX, Lx), myrand(EC, Lc)
            for (plan, A, B) in ((plan_dct2, X, C), (plan_dct3, C, X))
                p = plan(V, s; ntasks = 1)
                q = plan(V, s; backend, onepass)
                @test (q.exec.onepass_tiles > 0) == onepass
                Bd = AT(B)
                mul!(Bd, q, AT(A))
                @test relative_error(Array(Bd), mul!(copy(B), p, A)) < tol
            end
        end
    end

    T = first(floats)
    V = SVector{3, T}
    s, Lx, Lc = random_segments([(16, 12), (5, 5), (16, 12)])    # (shapes compiled above)
    X, C = myrand(V, Lx), myrand(V, Lc)
    Xd, Cd = AT(X), AT(C)
    q = plan_chebyshev_transform(V, s; backend)

    @testset "plans from arrays" begin
        @test typeof(plan_chebyshev_transform(Xd, s)) === typeof(q)
        @test plan_ichebyshev_transform(Cd, s) isa FastDCTs.GPUBatchedDCTPlan
        s2 = Segments([16, 16], [1, 17], [1, 17])
        @test plan_dct2(AT(zeros(V, 32)), s2) isa FastDCTs.GPUBatchedDCTPlan
        @test plan_dct3(AT(zeros(V, 32)), s2) isa FastDCTs.GPUBatchedDCTPlan
        # (CPU arrays still give CPU plans)
        @test plan_chebyshev_transform(X, s) isa FastDCTs.BatchedDCTPlan
        @test (q.segments, q.ordering, q.onepass, q.backend) == (s, :increasing, false, backend)
        @test occursin(r"^batch of 3 Chebyshev transforms .* in 2 sizes, on ", sprint(show, q))
        q1 = plan_chebyshev_transform(Xd, s; onepass = true)
        @test q1.onepass && q1.exec.onepass_tiles > 0 && inv(q1).onepass
        @test occursin(r"in 2 sizes, powers of two in one pass, on ", sprint(show, q1))
        # (onepass applies only on GPUs)
        @test plan_chebyshev_transform(X, s; onepass = true) isa FastDCTs.BatchedDCTPlan
    end

    @testset "empty batch" begin
        e = Segments(Int[], Int[], Int[])
        Y = AT(myrand(V, 4))
        @test mul!(Y, plan_chebyshev_transform(V, e; backend), AT(myrand(V, 4))) === Y
        @test mul!(Y, plan_ichebyshev_transform(V, e; backend), AT(myrand(V, 4))) === Y
    end

    @testset "errors" begin
        # arrays not on the GPU, on another GPU, not contiguous
        @test_throws ArgumentError mul!(C, q, Xd)
        @test_throws ArgumentError mul!(Cd, q, X)
        @test_throws ArgumentError mul!(Cd, q, view(AT(myrand(V, 2Lx)), 1:2:2Lx))
        # (a CPU plan given GPU arrays that aren't in CPU memory)
        if !FastDCTs._in_host_memory(Xd)
            @test_throws ArgumentError mul!(Cd, plan_chebyshev_transform(V, s), Xd)
        end
        # element types, sizes, overlaps, shared memory
        @test_throws ArgumentError mul!(AT(myrand(SVector{3, Float16}, Lc)), q, Xd)
        @test_throws DimensionMismatch mul!(Cd, q, Xd[1:Lx-3])
        @test_throws DimensionMismatch mul!(Cd[1:Lc-3], q, Xd)
        overlapping = Segments([16, 16], [1, 17], [1, 9])
        @test_throws ArgumentError mul!(AT(myrand(V, 24)), plan_chebyshev_transform(V, overlapping; backend),
                                        AT(myrand(V, 32)))
        D = AT(myrand(V, 64))
        two = Segments([16, 16], [1, 17], [1, 17])
        @test_throws ArgumentError mul!(view(D, 25:64), plan_chebyshev_transform(V, two; backend), view(D, 1:32))
        # backends without GPU support
        @test_throws ArgumentError plan_chebyshev_transform(V, s; backend = :not_a_backend)
        cpu = Base.get_extension(FastDCTs, :FastDCTsFFTLExt).KA.CPU()
        @test_throws ArgumentError plan_chebyshev_transform(V, s; backend = cpu)
    end

    @testset "JLD2" begin
        mktempdir() do dir
            file = joinpath(dir, "gpu_plan.jld2")
            q1 = plan_chebyshev_transform(V, s; backend, onepass = true)
            jldsave(file; state = (plan = q, plan1 = q1, step = 3))
            loaded = load(file, "state")
            @test loaded.plan isa FastDCTs.GPUBatchedDCTPlan
            @test typeof(loaded.plan) === typeof(q) && loaded.plan.segments == s
            @test !loaded.plan.onepass && loaded.plan1.onepass
            for (a, b) in ((q, loaded.plan), (q1, loaded.plan1))
                C1, C2 = AT(C), AT(C)
                mul!(C1, a, Xd)
                mul!(C2, b, Xd)
                @test Array(C1) == Array(C2)
            end
        end
    end
    return nothing
end
