# Both node orderings, and chebyshev_points.

function test_orderings()
    @testset "chebyshev_points" begin
        for N in (1, 2, 3, 8, 11, 64), ordering in (:increasing, :decreasing)
            x = chebyshev_points(N; ordering)
            # within an ulp of the correctly rounded points (the plain cos formula of
            # reference_points is off by up to a couple of ulps)
            x_big = Float64.(reference_points(N, BigFloat; ordering))
            @test maximum(abs, x - x_big) <= eps()
            @test x == -reverse(x)                                    # exactly antisymmetric
            @test ordering === :increasing ? issorted(x) : issorted(x; rev = true)
            @test chebyshev_points(Float32, N; ordering) isa Vector{Float32}
        end
        @test chebyshev_points(5)[3] === 0.0                          # exact middle point
        @test chebyshev_points(4) == chebyshev_points(Float64, 4; ordering = :increasing)
        @test chebyshev_points(4; ordering = :decreasing) == reverse(chebyshev_points(4))
    end

    @testset "the orderings are reversals of each other" begin
        for N in (7, 8), n in (N, 5)
            f, c = rand(N), rand(n)
            inc = plan_chebyshev_transform(Float64, N; n)
            dec = plan_chebyshev_transform(Float64, N; n, ordering = :decreasing)
            @test dec * f ≈ inc * reverse(f)
            @test plan_ichebyshev_transform(c; N, ordering = :decreasing) * c ≈
                  reverse(plan_ichebyshev_transform(c; N) * c)
            @test (inc.ordering, dec.ordering, inv(dec).ordering) == (:increasing, :decreasing, :decreasing)
        end
    end

    @testset "points and transforms agree" begin
        # T₃ sampled at the points of either ordering has coefficients e₄
        for N in (6, 9), ordering in (:increasing, :decreasing)
            x = chebyshev_points(N; ordering)
            c = plan_chebyshev_transform(x; ordering) * (4 .* x .^ 3 .- 3 .* x)
            @test c ≈ [0, 0, 0, 1, zeros(N - 4)...] atol = 1e-14
        end
        x = chebyshev_points(Float32, 10; ordering = :decreasing)
        c = plan_chebyshev_transform(x; ordering = :decreasing) * (2 .* x .^ 2 .- 1)
        @test c ≈ Float32[0, 0, 1, 0, 0, 0, 0, 0, 0, 0] atol = 1f-6
    end
end

@testset "node orderings" begin
    test_orderings()
end
