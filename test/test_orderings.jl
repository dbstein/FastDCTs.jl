# Both node orderings of the Chebyshev transforms, and chebyshev_points.

function test_orderings()
    DT = ForwardDiff.Dual{Nothing, Float64, 2}

    @testset "chebyshev_points" begin
        for N in (1, 2, 3, 8, 11, 64), ordering in (:increasing, :decreasing)
            x = chebyshev_points(N; ordering)
            # within an ulp of the correctly rounded points (the plain cos formula of
            # ChebyshevTPoints is off by up to a couple of ulps)
            x_big = Float64.(big.(ChebyshevTPoints(N, BigFloat; ordering)))
            @test maximum(abs, x - x_big) <= eps()
            @test x == -reverse(x)                                    # exactly antisymmetric
            @test ordering === :increasing ? issorted(x) : issorted(x; rev=true)
            @test chebyshev_points(N, Float32; ordering) isa Vector{Float32}
        end
        @test chebyshev_points(5)[3] === 0.0                          # exact middle node
        @test chebyshev_points(4) == chebyshev_points(4; ordering=:increasing)
        @test chebyshev_points(4; ordering=:decreasing) == reverse(chebyshev_points(4))
    end

    @testset "square transforms" begin
        for N in (1, 2, 3, 4, 11, 16), ET in (Float64, SVector{3, Float64}, DT), ordering in (:increasing, :decreasing)
            V  = ChebyshevVandermondeMatrix(N; ordering)
            f  = myrand(ET, N)
            v2m = getPlannedDCT(Float64, ET, :values2modes, N; ordering)
            m2v = getPlannedIDCT(Float64, ET, :modes2values, N; ordering)
            @test flat(v2m * f) ≈ flat(inv(V) * f)
            @test flat(m2v * f) ≈ flat(V * f)
            @test flat(m2v * (v2m * f)) ≈ flat(f)
        end
        # the two orderings are reversals of each other
        for N in (7, 8)
            f = rand(N)
            inc = getPlannedDCT(Float64, Float64, :values2modes, N)
            dec = getPlannedDCT(Float64, Float64, :values2modes, N; ordering=:decreasing)
            @test dec * f ≈ inc * reverse(f)
            c = rand(N)
            @test getPlannedIDCT(Float64, Float64, :modes2values, N; ordering=:decreasing) * c ≈
                  reverse(getPlannedIDCT(Float64, Float64, :modes2values, N) * c)
        end
    end

    @testset "rectangular transforms" begin
        for (N, n) in ((16, 12), (11, 7), (9, 1)), ET in (Float64, SVector{3, Float64}, DT), ordering in (:increasing, :decreasing)
            V = ChebyshevVandermondeMatrix(N; ordering)
            f = myrand(ET, N)
            y = Vector{ET}(undef, n)
            mul!(y, getPlannedRectangularDCT(Float64, ET, N, n; ordering), f)
            @test flat(y) ≈ flat((inv(V) * f)[1:n])
            c = myrand(ET, n)
            z = Vector{ET}(undef, N)
            mul!(z, getPlannedRectangularIDCT(Float64, ET, N, n; ordering), c)
            @test flat(z) ≈ flat(V[:, 1:n] * c)
        end
    end

    @testset "nodes and transforms agree" begin
        # T_3 sampled at the points of either ordering has coefficients e_4
        for N in (6, 9), ordering in (:increasing, :decreasing)
            x = chebyshev_points(N; ordering)
            c = getPlannedDCT(Float64, Float64, :values2modes, N; ordering) * (4 .* x.^3 .- 3 .* x)
            @test c ≈ [0, 0, 0, 1, zeros(N - 4)...] atol=1e-14
        end
        # Float32
        x = chebyshev_points(10, Float32; ordering=:decreasing)
        c = getPlannedDCT(Float32, Float32, :values2modes, 10; ordering=:decreasing) * (2 .* x.^2 .- 1)
        @test c ≈ Float32[0, 0, 1, 0, 0, 0, 0, 0, 0, 0] atol=1f-6
    end
end

@testset "node orderings" begin
    test_orderings()
end
