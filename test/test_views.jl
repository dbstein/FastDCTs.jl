# Transforms on inputs and outputs other than contiguous Vectors: strided and reversed
# views, ranges (no pointer). The rectangular transforms used to copy through raw
# pointers, so a strided view gave wrong results and the output was written into the
# parent's skipped elements.

function test_views()
    DT = ForwardDiff.Dual{Nothing, Float64, 2}
    for ET in (Float64, SVector{3, Float64}, DT), (N, n) in ((16, 12), (11, 7), (9, 9))
        V  = ChebyshevVandermondeMatrix(N)
        iV = inv(V)

        # values → modes: strided input, strided output
        x_par = myrand(ET, 2N); x = @view x_par[1:2:end]
        y_par = zeros(ET, 2n);  y = @view y_par[2:2:end]
        mul!(y, getPlannedRectangularDCT(Float64, ET, N, n), x)
        @test flat(y) ≈ flat((iV * collect(x))[1:n])
        @test all(iszero, flat(y_par[1:2:end]))                 # skipped slots untouched

        # modes → values: strided input, strided output
        c_par = myrand(ET, 3n); c = @view c_par[3:3:end]
        z_par = zeros(ET, 2N);  z = @view z_par[1:2:end]
        mul!(z, getPlannedRectangularIDCT(Float64, ET, N, n), c)
        @test flat(z) ≈ flat(V[:, 1:n] * collect(c))
        @test all(iszero, flat(z_par[2:2:end]))

        # reversed views
        xr = @view x_par[end:-2:1]
        yr = zeros(ET, n)
        mul!(yr, getPlannedRectangularDCT(Float64, ET, N, n), xr)
        @test flat(yr) ≈ flat((iV * collect(xr))[1:n])

        # square transforms on strided views
        s_par = zeros(ET, 2N); s = @view s_par[1:2:end]
        mul!(s, getPlannedDCT(Float64, ET, :values2modes, N), x)
        @test flat(s) ≈ flat(iV * collect(x))
        @test all(iszero, flat(s_par[2:2:end]))
        mul!(s, getPlannedIDCT(Float64, ET, :modes2values, N), x)
        @test flat(s) ≈ flat(V * collect(x))
    end

    # inputs that have no pointer: ranges
    N, n = 10, 6
    r = range(-1.0, 1.0, length=N)
    iV = inv(ChebyshevVandermondeMatrix(N))
    @test getPlannedDCT(Float64, Float64, :values2modes, N) * r ≈ iV * collect(r)
    y = zeros(n)
    mul!(y, getPlannedRectangularDCT(Float64, Float64, N, n), r)
    @test y ≈ (iV * collect(r))[1:n]

    # allocation-free square transforms on contiguous SubArrays
    for ET in (Float64, SVector{3, Float64}, DT)
        N = 36
        x_big = myrand(ET, N + 4); x_sub = @view x_big[3:N+2]
        y_big = zeros(ET, N + 4);  y_sub = @view y_big[3:N+2]
        p = getPlannedDCT(Float64, ET, :values2modes, N)
        q = getPlannedIDCT(Float64, ET, :modes2values, N)
        assert_noalloc(() -> mul!(y_sub, p, x_sub))
        assert_noalloc(() -> mul!(y_sub, q, x_sub))
    end
end

@testset "views and other AbstractVectors" begin
    test_views()
end
