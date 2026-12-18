# Batches: every segment comes out exactly as the single-vector plan gives it, and nothing else
# in the destination changes; arrays whose elements are whole values or parts of one; tasks;
# inverses; errors; saving.

# A random layout of segments with the given (N, n): in random order, with random gaps, in
# arrays whose elements are 1/rx (values) and 1/rc (coefficients) of a value. Returns the
# Segments and the lengths the two arrays need (with a little room at the end).
function random_segments(sizes; rx = 1, rc = 1)
    N, n = first.(sizes), last.(sizes)
    function place(lengths, r)
        starts, position = zeros(Int, length(lengths)), 1
        for f in sortperm(rand(length(lengths)))
            position += rand(0:2)
            starts[f] = position
            position += r * lengths[f]
        end
        return starts, position - 1 + rand(0:2)
    end
    value_starts, Lx = place(N, rx)
    coefficient_starts, Lc = place(n, rc)
    return Segments(N, value_starts, coefficient_starts; n), Lx, Lc
end

# Y after the batch: each segment of X through the single-vector plan single(N, n), the rest of
# Y as it was. Values are of type V; forward plans go from values to coefficients.
function expected_batch(single, forward::Bool, s::Segments, Y, X, ::Type{V}) where V
    E = copy(Y)
    rx, ry = sizeof(V) ÷ sizeof(eltype(X)), sizeof(V) ÷ sizeof(eltype(Y))
    for f in 1:length(s)
        values, coefficients = (s.value_starts[f], s.N[f]), (s.coefficient_starts[f], s.n[f])
        (xs, xl), (ys, yl) = forward ? (values, coefficients) : (coefficients, values)
        x = collect(reinterpret(V, X[xs:xs+rx*xl-1]))
        E[ys:ys+ry*yl-1] = reinterpret(eltype(Y), single(s.N[f], s.n[f]) * x)
    end
    return E
end

function test_batches()
    # (value type, element type of the values' array, of the coefficients' array)
    cases = [(Float64, Float64, Float64),
             (Float32, Float32, Float32),
             (SVector{3, Float64}, SVector{3, Float64}, Float64),
             (SVector{3, Float32}, Float32, SVector{3, Float32}),
             (SVector{3, DT}, SVector{3, DT}, DT),
             (ComplexF64, ComplexF64, Float64)]
    sizes = [(1, 1), (2, 2), (2, 1), (5, 3), (16, 16), (16, 9), (16, 16), (33, 20), (64, 64),
             (64, 1), (64, 64), (7, 7)]

    @testset "Chebyshev, $V, values in $EX, coefficients in $EC, $ordering points" for (V, EX, EC) in cases,
                                                                                         ordering in (:increasing, :decreasing)
        rx, rc = sizeof(V) ÷ sizeof(EX), sizeof(V) ÷ sizeof(EC)
        s, Lx, Lc = random_segments(sizes; rx, rc)
        X, C = myrand(EX, Lx), myrand(EC, Lc)
        p = plan_chebyshev_transform(V, s; ordering, ntasks = 1)
        C1 = copy(C)
        mul!(C1, p, X)
        single = (N, n) -> plan_chebyshev_transform(V, N; n, ordering)
        @test flat(C1) == flat(expected_batch(single, true, s, C, X, V))
        q = inv(p)
        @test typeof(q) === typeof(plan_ichebyshev_transform(V, s; ordering))
        X1 = copy(X)
        mul!(X1, q, C1)
        isingle = (N, n) -> plan_ichebyshev_transform(V, N; n, ordering)
        @test flat(X1) == flat(expected_batch(isingle, false, s, X, C1, V))
        # where every segment keeps all its coefficients, back to the values
        square = findall(s.n .== s.N)
        for f in square
            r = s.value_starts[f]:s.value_starts[f]+rx*s.N[f]-1
            @test flat(X1[r]) ≈ flat(X[r]) rtol = (basefloat(V) === Float32 ? 1e-5 : 1e-12)
        end
        if V === EX                       # the plan made from the array
            @test typeof(plan_chebyshev_transform(X, s; ordering)) === typeof(p)
        end
    end

    @testset "orthonormal DCTs, $V" for V in (Float64, SVector{3, Float32})
        s, Lx, Lc = random_segments([(N, N) for N in (1, 4, 4, 17, 32)])
        X, C = myrand(V, Lx), myrand(V, Lc)
        p = plan_dct2(V, s; ntasks = 1)
        C1 = mul!(copy(C), p, X)
        @test flat(C1) == flat(expected_batch((N, n) -> plan_dct2(V, N), true, s, C, X, V))
        X1 = mul!(copy(X), plan_dct3(C, s), C1)
        @test flat(X1) == flat(expected_batch((N, n) -> plan_dct3(V, N), false, s, X, C1, V))
        @test typeof(inv(p)) === typeof(plan_dct3(V, s))
    end

    @testset "tasks" begin
        V = SVector{3, Float64}
        s, Lx, Lc = random_segments([(N, N - 5) for N in rand((32, 64, 128), 300)])
        X, C = myrand(V, Lx), myrand(V, Lc)
        p1 = plan_chebyshev_transform(V, s; ntasks = 1)
        p4 = plan_chebyshev_transform(V, s; ntasks = 4)
        @test (p1.tasks, length(p1.pieces)) == (1, 1)
        @test (p4.tasks, length(p4.pieces)) == (4, 16)                 # four pieces a task
        @test reduce(vcat, collect.(p4.pieces)) == 1:300                # every segment once...
        @test sort(p4.order) == 1:300
        @test issorted(s.value_starts[p4.order])                        # ...in the order of the values
        C1, C4 = mul!(copy(C), p1, X), mul!(copy(C), p4, X)
        @test flat(C4) == flat(C1)
        @test flat(C1) == flat(expected_batch((N, n) -> plan_chebyshev_transform(V, N; n), true, s, C, X, V))
        @test flat(mul!(copy(X), inv(p4), C4)) == flat(mul!(copy(X), inv(p1), C1))
        # many calls at once, each with its own tasks
        results = fetch.([Threads.@spawn mul!(copy(C), p4, X) for _ in 1:8])
        @test all(flat(r) == flat(C1) for r in results)
        # a small batch runs in one task, however many are allowed
        small, Lx, Lc = random_segments([(16, 16), (16, 8)])
        @test plan_chebyshev_transform(V, small; ntasks = 8).tasks == 1
        # at most one task per segment
        two, Lx, Lc = random_segments([(4096, 4096), (4096, 4096)])
        p = plan_chebyshev_transform(V, two; ntasks = 8)
        @test (p.tasks, length(p.pieces)) == (2, 2)
    end

    @testset "construction; inputs; no allocations" begin
        s = Segments(16, 1:16:160, 1:10:100; n = 10)           # ranges and integers
        @test length(s) == 10 && s.N == fill(16, 10) && s.n == fill(10, 10)
        @test s.value_starts == collect(1:16:160) && s.coefficient_starts == collect(1:10:100)
        v = [1, 2]
        t = Segments([8, 8], v, [1, 9])
        v[1] = 100
        @test t.value_starts == [1, 2]                         # copied
        @test t == Segments([8, 8], [1, 2], [1, 9]) && hash(t) == hash(Segments([8, 8], [1, 2], [1, 9]))
        @test sprint(show, s) == "Segments(10 segments)"
        # segments may read the same values
        X = myrand(Float64, 8)
        C = mul!(zeros(16), plan_chebyshev_transform(X, Segments(8, [1, 1], [1, 9])), X)
        @test C[1:8] == C[9:16] == plan_chebyshev_transform(X) * X
        # contiguous views
        Xl, Cl = myrand(Float64, 20), zeros(20)
        p = plan_chebyshev_transform(Float64, Segments(8, [1, 9], [1, 9]))
        mul!(view(Cl, 3:18), p, view(Xl, 2:17))
        @test Cl[3:18] == mul!(zeros(16), p, Xl[2:17])
        @test Cl[[1, 2, 19, 20]] == zeros(4)
        # an empty batch
        e = plan_chebyshev_transform(Float64, Segments(Int[], Int[], Int[]))
        @test isempty(e.pieces)
        @test mul!(Cl, e, Xl) === Cl
        # type-stable; mul! allocates nothing with one task
        V = SVector{3, DT}
        s2, Lx, Lc = random_segments([(16, 9), (33, 33), (8, 8)]; rc = 3)
        @inferred plan_chebyshev_transform(V, s2; ordering = :decreasing)
        @inferred inv(plan_dct2(V, Segments([4, 8], [1, 5], [1, 5])))
        p = plan_chebyshev_transform(V, s2; ntasks = 1)
        let X = myrand(V, Lx), C = myrand(DT, Lc), q = inv(p)    # (fresh variables: not boxed)
            assert_noalloc(() -> mul!(C, p, X))
            assert_noalloc(() -> mul!(X, q, C))
        end
        @test sprint(show, p) == "batch of 3 Chebyshev transforms (values → coefficients), increasing points, of elements of 15 Float64, in 3 sizes and 1 task"
        @test sprint(show, plan_dct3(Float32, Segments(4, [1, 5], [1, 5]); ntasks = 2)) ==
              "batch of 2 orthonormal DCT-IIIs, of Float32, in 1 size and 1 task"
    end

    @testset "errors" begin
        @test_throws ArgumentError Segments(8, 1, 1)                          # how many?
        @test_throws DimensionMismatch Segments([8, 8], [1, 9], [1])
        @test_throws DimensionMismatch Segments([8, 8], [1, 9], [1, 9]; n = [8, 8, 8])
        @test_throws ArgumentError Segments([8, 0], [1, 9], [1, 9])
        @test_throws ArgumentError Segments([8, 8], [1, 9], [1, 9]; n = [8, 9])
        @test_throws ArgumentError Segments([8, 8], [1, 9], [1, 9]; n = [0, 8])
        @test_throws ArgumentError Segments([8, 8], [0, 9], [1, 9])
        @test_throws ArgumentError Segments([8, 8], [1, 9], [1, -2])
        @test_throws InexactError Segments([8.5, 8], [1, 9], [1, 9])
        s = Segments([8, 8], [1, 9], [1, 9])
        @test_throws ArgumentError plan_dct2(Float64, Segments([8], [1], [1]; n = [4]))
        @test_throws ArgumentError plan_chebyshev_transform(Float64, s; ntasks = 0)
        @test_throws ArgumentError plan_chebyshev_transform(Float16, s)
        @test_throws ArgumentError plan_chebyshev_transform(Float64, s; ordering = :sideways)
        @test_throws MethodError plan_dct2(Float64, s; ordering = :increasing)
        V = SVector{3, Float64}
        p = plan_chebyshev_transform(V, s)
        X, C = myrand(V, 16), zeros(V, 16)
        @test_throws ArgumentError mul!(C, p, SVector{3, Float32}.(X))           # float type
        @test_throws ArgumentError mul!(zeros(SVector{2, Float64}, 24), p, X)    # 2 doesn't divide 3
        @test_throws ArgumentError mul!(C, p, view([X; X], 1:2:32))              # not contiguous
        @test_throws ArgumentError mul!(C, p, view(reverse(X), 16:-1:1))
        @test_throws ArgumentError mul!(X, p, X)                                 # shared memory
        @test_throws ArgumentError mul!(view(X, 2:16), p, view(X, 1:16))
        both = [X; zeros(V, 16)]                                                 # disjoint views: fine
        @test flat(mul!(view(both, 17:32), p, view(both, 1:16))) == flat(mul!(zeros(V, 16), p, X))
        @test_throws DimensionMismatch mul!(C, p, X[1:15])                       # source too short
        @test_throws DimensionMismatch mul!(C[1:15], p, X)                       # destination too short
        # in a vector of floats, a value takes 3 elements: these starts make the segments overlap
        @test_throws ArgumentError mul!(zeros(48), p, X)
        flat_p = plan_chebyshev_transform(V, Segments([8, 8], [1, 9], [1, 25]))
        @test_throws DimensionMismatch mul!(zeros(47), flat_p, X)
        @test mul!(zeros(48), flat_p, X) == reinterpret(Float64, mul!(zeros(V, 16), p, X))
        overlapping = plan_chebyshev_transform(V, Segments([8, 8], [1, 9], [1, 5]))
        @test_throws ArgumentError mul!(zeros(V, 16), overlapping, X)
        mul!(X, inv(overlapping), C)                                             # its inverse writes the values: fine
    end

    @testset "JLD2" begin
        V = SVector{3, DT}
        s, Lx, Lc = random_segments([(16, 9), (33, 33), (8, 8)])
        p = plan_chebyshev_transform(V, s; ordering = :decreasing, ntasks = 3)
        q = plan_dct3(Float32, Segments([4, 8], [1, 5], [1, 5]))
        mktempdir() do dir
            path = joinpath(dir, "plans.jld2")
            jldsave(path; state = (; p, q, label = "fibers"))
            state = load(path, "state")
            @test typeof(state.p) === typeof(p) && typeof(state.q) === typeof(q)
            @test state.p.segments == s
            @test (state.p.ordering, state.p.flags, state.p.ntasks) == (:decreasing, p.flags, 3)
            X = myrand(V, Lx)
            @test flat(mul!(zeros(V, Lc), state.p, X)) == flat(mul!(zeros(V, Lc), p, X))
            @test state.label == "fibers"
        end
    end
end

@testset "batches" begin
    test_batches()
end
