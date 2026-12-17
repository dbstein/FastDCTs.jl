# Invalid arguments throw ArgumentError (at construction) or DimensionMismatch (at mul!),
# with a message that says what to do. These used to be @asserts, cryptic MethodErrors
# or FFTW failures, and a forward constructor silently returned an inverse plan.

function test_errors()
    T = Float64

    # forward / inverse kinds go to their own constructor and getter
    @test_throws ArgumentError PlannedDCT(T, T, :typeIII, 8)
    @test_throws ArgumentError PlannedDCT(T, T, :modes2values, 8)
    @test_throws ArgumentError PlannedIDCT(T, T, :typeII, 8)
    @test_throws ArgumentError PlannedIDCT(T, T, :values2modes, 8)
    @test_throws ArgumentError getPlannedDCT(T, T, :typeIII, 8)
    @test_throws ArgumentError getPlannedIDCT(T, T, :values2modes, 8)
    @test_throws "use PlannedIDCT" getPlannedDCT(T, T, :modes2values, 8)
    @test_throws ArgumentError PlannedDCT(T, T, :bogus, 8)
    @test_throws ArgumentError getPlannedIDCT(T, T, :bogus, 8)
    @test PlannedDCT(T, T, :values2modes, 8) isa PlannedDCT
    @test PlannedIDCT(T, T, :modes2values, 8) isa PlannedIDCT

    # sizes
    @test_throws ArgumentError PlannedDCT(T, T, :values2modes, 0)
    @test_throws ArgumentError getPlannedIDCT(T, T, :typeIII, -3)
    @test_throws ArgumentError getPlannedRectangularDCT(T, T, 8, 0)
    @test_throws ArgumentError getPlannedRectangularIDCT(T, T, 8, 9)

    # types
    @test_throws ArgumentError getPlannedDCT(Float16, Float16, :values2modes, 8)
    @test_throws ArgumentError PlannedDCT(T, Float32, :values2modes, 8)        # half a Float64
    @test_throws ArgumentError PlannedDCT(T, Vector{T}, :values2modes, 8)      # not a bits type

    # ordering
    @test_throws ArgumentError getPlannedDCT(T, T, :values2modes, 8; ordering=:sideways)
    @test_throws ArgumentError getPlannedDCT(T, T, :typeII, 8; ordering=:decreasing)
    @test_throws ArgumentError getPlannedIDCT(T, T, :modes2values, 8; ordering=:none)
    @test_throws ArgumentError getPlannedRectangularDCT(T, T, 8, 4; ordering=:sideways)
    @test_throws ArgumentError chebyshev_points(8; ordering=:sideways)
    @test_throws ArgumentError chebyshev_points(0)

    # lengths at mul!
    p = getPlannedDCT(T, T, :values2modes, 8)
    @test_throws DimensionMismatch mul!(zeros(8), p, rand(7))
    @test_throws DimensionMismatch mul!(zeros(9), p, rand(8))
    @test_throws "output vector must have length 8, got 9" mul!(zeros(9), p, rand(8))
    r = getPlannedRectangularDCT(T, T, 8, 5)
    @test_throws DimensionMismatch mul!(zeros(5), r, rand(7))
    @test_throws DimensionMismatch mul!(zeros(8), r, rand(8))
    ri = getPlannedRectangularIDCT(T, T, 8, 5)
    @test_throws DimensionMismatch mul!(zeros(8), ri, rand(8))
    @test_throws DimensionMismatch mul!(zeros(5), ri, rand(5))
    # element type of the wrong width for the plan
    pv = getPlannedDCT(T, SVector{3, T}, :values2modes, 8)
    @test_throws DimensionMismatch mul!(zeros(SVector{2, T}, 8), pv, rand(SVector{2, T}, 8))
end

@testset "errors" begin
    test_errors()
end
