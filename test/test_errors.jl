# Invalid arguments throw ArgumentError (when planning, or for elements that don't match the
# plan) or DimensionMismatch (for lengths), with a message that says what is wrong.

function test_errors()
    T = Float64

    # sizes
    @test_throws ArgumentError plan_chebyshev_transform(T, 0)
    @test_throws ArgumentError plan_ichebyshev_transform(T, -3)
    @test_throws ArgumentError plan_dct2(T, 0)
    @test_throws ArgumentError plan_chebyshev_transform(T, 8; n = 0)
    @test_throws ArgumentError plan_chebyshev_transform(T, 8; n = 9)
    @test_throws ArgumentError plan_ichebyshev_transform(zeros(9); N = 8)
    @test_throws ArgumentError plan_chebyshev_transform(T, 8; num_threads = 0)

    # element types
    for V in (Float16, Int, BigFloat, Vector{T}, Tuple{Float64, Float32}, Any)
        @test_throws ArgumentError plan_chebyshev_transform(V, 8)
    end
    @test_throws "not made only of Float32 or Float64" plan_dct3(Int, 8)

    # ordering
    @test_throws ArgumentError plan_chebyshev_transform(T, 8; ordering = :sideways)
    @test_throws ArgumentError plan_ichebyshev_transform(T, 8; ordering = :none)
    @test_throws MethodError plan_dct2(T, 8; ordering = :decreasing)    # the DCTs have no points
    @test_throws ArgumentError chebyshev_points(8; ordering = :sideways)
    @test_throws ArgumentError chebyshev_points(0)

    # lengths at mul!
    p = plan_chebyshev_transform(T, 8)
    @test_throws DimensionMismatch mul!(zeros(8), p, rand(7))
    @test_throws DimensionMismatch mul!(zeros(9), p, rand(8))
    @test_throws "output vector must have length 8, got 9" mul!(zeros(9), p, rand(8))
    r = plan_chebyshev_transform(T, 8; n = 5)
    @test_throws DimensionMismatch mul!(zeros(5), r, rand(7))
    @test_throws DimensionMismatch mul!(zeros(8), r, rand(8))
    ri = plan_ichebyshev_transform(T, 8; n = 5)
    @test_throws DimensionMismatch mul!(zeros(8), ri, rand(8))
    @test_throws DimensionMismatch mul!(zeros(5), ri, rand(5))

    # elements that don't match the plan
    pv = plan_chebyshev_transform(SVector{3, T}, 8)
    @test_throws ArgumentError mul!(zeros(SVector{2, T}, 8), pv, rand(SVector{2, T}, 8))
    @test_throws ArgumentError pv * rand(SVector{3, Float32}, 8)
    @test_throws "made of 3 values of type Float64" mul!(zeros(SVector{3, T}, 8), pv, rand(8))
end

@testset "errors" begin
    test_errors()
end
