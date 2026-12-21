# Making plans: keywords, shared FFTW plans and twiddles, the AbstractFFTs interface, type
# stability and allocations, saving with JLD2, use from many threads.

function test_plans()
    T, N = Float64, 24
    V = SVector{3, T}
    x = myrand(V, N)

    @testset "from an array or a type; keywords" begin
        p = plan_chebyshev_transform(x; n = 20, ordering = :decreasing, flags = FFTW.ESTIMATE, num_threads = 2)
        r = plan_chebyshev_transform(V, N; n = 20, ordering = :decreasing, flags = FFTW.ESTIMATE, num_threads = 2)
        @test typeof(p) === typeof(r)
        @test (p.N, p.n, p.ordering, p.flags, p.num_threads) == (N, 20, :decreasing, FFTW.ESTIMATE, 2)
        @test p.fft === r.fft && p.twiddles === r.twiddles               # shared
        @test p.fft.flags == FFTW.ESTIMATE                                # what FFTW was given
        q = plan_ichebyshev_transform(zeros(V, 20); N, ordering = :decreasing)
        @test (q.N, q.n, q.ordering) == (N, 20, :decreasing)
        d = plan_chebyshev_transform(V, N)
        @test (d.n, d.ordering, d.flags, d.num_threads) == (N, :increasing, FFTW.MEASURE, 1)   # defaults
        @test d.fft !== p.fft                                             # other flags and threads
        @test plan_dct2(x).ordering === :none
    end

    @testset "FFTW plans" begin
        # one real-to-complex FFTW plan for every forward kind, one unnormalized complex-to-real
        # plan for the inverse kinds (no separate scaling pass)
        p = plan_chebyshev_transform(V, N)
        @test plan_dct2(V, N).fft === p.fft
        @test plan_chebyshev_transform(V, N; n = 5, ordering = :decreasing).fft === p.fft
        q = plan_ichebyshev_transform(V, N)
        @test q.fft === plan_dct3(V, N).fft
        @test q.fft isa FFTW.rFFTWPlan{ComplexF64, FFTW.BACKWARD}
        @test p.fft isa FFTW.rFFTWPlan{Float64, FFTW.FORWARD}
    end

    @testset "AbstractFFTs interface" begin
        p = plan_chebyshev_transform(V, N; n = 20)
        @test p isa AbstractFFTs.Plan{Float64}
        @test size(p) == (N,) && AbstractFFTs.output_size(p) == (20,)
        q = inv(p)
        @test size(q) == (20,) && AbstractFFTs.output_size(q) == (N,)
        c = myrand(V, 20)
        y = zeros(V, N)
        @test flat(ldiv!(y, p, c)) == flat(q * c)
        @test typeof(inv(q)) === typeof(p)
        @test sprint(show, p) == "Chebyshev transform, 24 values → 20 coefficients, increasing points, of elements of 3 Float64"
        @test sprint(show, plan_dct3(Float32, 4)) == "orthonormal DCT-III of length 4, of Float32"
    end

    @testset "type-stable; no allocations once made" begin
        @inferred plan_chebyshev_transform(V, N)
        @inferred plan_chebyshev_transform(V, N; n = 20, ordering = :decreasing)
        @inferred plan_ichebyshev_transform(x; N = 30)
        @inferred inv(plan_dct2(V, N))
        plan_chebyshev_transform(DT, 40; n = 30)
        assert_noalloc(() -> plan_chebyshev_transform(DT, 40; n = 30))
        c, f = zeros(DT, 30), myrand(DT, 40)
        assert_noalloc(() -> mul!(c, plan_chebyshev_transform(DT, 40; n = 30), f))     # made and used
    end

    @testset "JLD2" begin
        p = plan_chebyshev_transform(V, N; n = 20, ordering = :decreasing, flags = FFTW.ESTIMATE)
        q = plan_ichebyshev_transform(T, N; num_threads = 2)
        r = plan_dct3(DT, 7)
        holder = (plans = [p], note = "inside a struct")
        f = tempname() * ".jld2"
        jldsave(f; p, q, r, holder)
        p2, q2, r2, holder2 = load(f, "p", "q", "r", "holder")
        rm(f)
        for (a, b) in ((p, p2), (q, q2), (r, r2), (p, holder2.plans[1]))
            @test typeof(a) === typeof(b)
            @test (a.N, a.n, a.ordering, a.flags, a.num_threads) == (b.N, b.n, b.ordering, b.flags, b.num_threads)
            @test a.fft === b.fft && a.twiddles === b.twiddles
        end
    end

    @testset "one plan, many threads" begin
        p = plan_chebyshev_transform(V, 64; n = 48)
        xs = [myrand(V, 64) for _ in 1:256]
        serial = [p * x for x in xs]
        threaded = fetch.([Threads.@spawn(p * x) for x in xs])
        @test all(flat(a) == flat(b) for (a, b) in zip(serial, threaded))
    end
end

@testset "plans" begin
    test_plans()
end
