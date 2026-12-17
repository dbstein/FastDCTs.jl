# The cached getters: every argument that makes plans differ is part of the key (they used
# to ignore flags and num_threads, silently returning a plan made with other settings), and
# a plan saved with JLD2 is loaded back as the same cached plan, settings included.

function test_plan_cache()
    T = Float64
    N = 24
    x = rand(N)

    for (get, kind) in ((getPlannedDCT, :values2modes), (getPlannedIDCT, :modes2values))
        p0 = get(T, T, kind, N)
        @test get(T, T, kind, N) === p0
        @test get(T, T, kind, N; ordering=:increasing) === p0          # the default, spelled out
        p1 = get(T, T, kind, N; flags=FFTW.MEASURE)
        p2 = get(T, T, kind, N; num_threads=2)
        p3 = get(T, T, kind, N; ordering=:decreasing)
        @test p1 !== p0 && p2 !== p0 && p3 !== p0 && p1 !== p2
        @test get(T, T, kind, N; flags=FFTW.MEASURE) === p1
        @test (p0.flags, p0.num_threads, p0.ordering) == (FFTW.ESTIMATE, 1, :increasing)
        @test (p1.flags, p2.num_threads, p3.ordering) == (FFTW.MEASURE, 2, :decreasing)
        fftw_plan = hasproperty(p1.plan, :flags) ? p1.plan : p1.plan.p      # inverse: inside a ScaledPlan
        @test fftw_plan.flags == FFTW.MEASURE                                # what FFTW was given
        @test p1 * x ≈ p0 * x && p2 * x ≈ p0 * x
    end

    for get in (getPlannedRectangularDCT, getPlannedRectangularIDCT)
        r0 = get(T, T, N, 20)
        @test get(T, T, N, 20) === r0
        r1 = get(T, T, N, 20; flags=FFTW.MEASURE)
        r3 = get(T, T, N, 20; ordering=:decreasing)
        @test r1 !== r0 && r3 !== r0
        @test r1.square_plan.flags == FFTW.MEASURE
        @test r3.square_plan.ordering === :decreasing
    end

    # the DCT kinds: no ordering, and :none is the same plan as nothing
    @test getPlannedDCT(T, T, :typeII, N; ordering=:none) === getPlannedDCT(T, T, :typeII, N)
    @test getPlannedDCT(T, T, :typeII, N).ordering === :none

    # JLD2 round trip keeps ordering, flags and num_threads
    f = tempname() * ".jld2"
    p = getPlannedDCT(T, SVector{3, T}, :values2modes, N; ordering=:decreasing, flags=FFTW.MEASURE)
    q = getPlannedIDCT(T, T, :modes2values, N; num_threads=2)
    r = getPlannedRectangularIDCT(T, T, N, 20; ordering=:decreasing)
    jldsave(f; p, q, r)
    p2, q2, r2 = load(f, "p", "q", "r")
    rm(f)
    @test p2 === p && q2 === q && r2 === r
    @test (p2.ordering, p2.flags, q2.num_threads) == (:decreasing, FFTW.MEASURE, 2)
end

@testset "plan cache" begin
    test_plan_cache()
end
