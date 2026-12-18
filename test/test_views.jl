# Transforms on inputs and outputs other than contiguous Vectors: strided and reversed views,
# ranges (no pointer). The rectangular transforms of JellySim used to copy through raw
# pointers, so a strided view gave wrong results and the output was written into the parent's
# skipped elements.

function test_views()
    for V in (Float64, SVector{3, Float64}, DT), (N, n) in ((16, 12), (11, 7), (9, 9))
        A = chebyshev_matrix(N)
        p = plan_chebyshev_transform(V, N; n)
        q = plan_ichebyshev_transform(V, N; n)

        # values → coefficients: strided input, strided output
        x_par = myrand(V, 2N); x = @view x_par[1:2:end]
        y_par = zeros(V, 2n);  y = @view y_par[2:2:end]
        mul!(y, p, x)
        @test matches(y, inv(A)[1:n, :], collect(x))
        @test all(iszero, flat(y_par[1:2:end]))                 # skipped slots untouched

        # coefficients → values: strided input, strided output
        c_par = myrand(V, 3n); c = @view c_par[3:3:end]
        z_par = zeros(V, 2N);  z = @view z_par[1:2:end]
        mul!(z, q, c)
        @test matches(z, A[:, 1:n], collect(c))
        @test all(iszero, flat(z_par[2:2:end]))

        # reversed views
        xr = @view x_par[end:-2:1]
        @test matches(p * xr, inv(A)[1:n, :], collect(xr))

        # in place
        if n == N
            w = myrand(V, N); w0 = copy(w)
            mul!(w, p, w)
            @test flat(w) == flat(p * w0)
        end
    end

    # inputs that have no pointer: ranges
    N, n = 10, 6
    r = range(-1.0, 1.0, length = N)
    @test plan_chebyshev_transform(r; n) * r ≈ (inv(chebyshev_matrix(N)) * collect(r))[1:n]

    # no allocations on contiguous SubArrays
    for V in (Float64, SVector{3, Float64}, DT)
        N = 36
        x_big = myrand(V, N + 4); x_sub = @view x_big[3:N+2]
        y_big = zeros(V, N + 4);  y_sub = @view y_big[3:N+2]
        p = plan_chebyshev_transform(V, N)
        q = plan_ichebyshev_transform(V, N)
        assert_noalloc(() -> mul!(y_sub, p, x_sub))
        assert_noalloc(() -> mul!(y_sub, q, x_sub))
    end
end

@testset "views and other AbstractVectors" begin
    test_views()
end
