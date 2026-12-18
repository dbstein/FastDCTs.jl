# The transforms against dense reference matrices, for every size, number of coefficients and
# ordering, and kinds of element; inverses; ForwardDiff.

# A plan sees only the float type and the width of the values. So the element types here cover
# both float types, widths 1, 2, 3 and 15, and each way of building a value from floats:
# SVectors, Duals (partials included), complex numbers, and a user type with a field of size
# zero. The ForwardDiff tests add plain Duals, and the batches SVector{3, Float32}.
const VALUE_TYPES = (Float64, Float32, SVector{3, Float64}, SVector{3, DT}, ComplexF64, Triple)
const DCT_VALUE_TYPES = (Float64, SVector{3, Float32}, SVector{3, DT})

function test_chebyshev_transforms(V)
    for N in (1, 2, 3, 4, 5, 11, 16, 64), ordering in (:increasing, :decreasing)
        A = chebyshev_matrix(N; ordering)
        iA = inv(A)
        for n in unique((N, cld(N, 2), 1))
            x = myrand(V, N)
            c = myrand(V, n)
            p = plan_chebyshev_transform(V, N; n, ordering)
            q = plan_ichebyshev_transform(V, N; n, ordering)
            @test matches(p * x, iA[1:n, :], x)
            @test matches(q * c, A[:, 1:n], c)
            @test matches(p * (q * c), I(n), c)                   # exact on degree < n
            @test flat(inv(p) * c) == flat(q * c)
            @test flat(p \ c) == flat(q * c)
            @test flat(inv(q) * x) == flat(p * x)
        end
    end
end

function test_dcts(V)
    for N in (1, 2, 3, 4, 11, 64)
        C = dct_matrix(N)
        x = myrand(V, N)
        p = plan_dct2(V, N)
        @test matches(p * x, C, x)
        @test matches(plan_dct3(V, N) * x, transpose(C), x)
        @test flat(inv(p) * x) == flat(plan_dct3(V, N) * x)
        @test matches(p \ (p * x), I(N), x)
    end
end

function test_forwarddiff()
    N, n = 16, 12
    for ordering in (:increasing, :decreasing)
        A = chebyshev_matrix(N; ordering)
        J = ForwardDiff.jacobian(x -> plan_chebyshev_transform(x; n, ordering) * x, rand(N))
        @test J ≈ inv(A)[1:n, :]
        J = ForwardDiff.jacobian(c -> plan_ichebyshev_transform(c; N, ordering) * c, rand(n))
        @test J ≈ A[:, 1:n]
    end
    # in place, with a plan made beforehand: the jacobian's Duals have another tag, and a plan
    # depends only on the float type and the width
    p = plan_chebyshev_transform(ForwardDiff.Dual{Nothing, Float64, 4}, N)
    f!(y, x) = mul!(y, p, x)
    y, x = zeros(N), rand(N)
    J = ForwardDiff.jacobian(f!, y, x, ForwardDiff.JacobianConfig(f!, y, x, ForwardDiff.Chunk{4}()))
    @test J ≈ inv(chebyshev_matrix(N))
    @test typeof(plan_chebyshev_transform(SVector{5, Float64}, 8)) ===
          typeof(plan_chebyshev_transform(ForwardDiff.Dual{:any, Float64, 4}, 8))
end

@testset "transforms" begin
    @testset "Chebyshev, $V" for V in VALUE_TYPES
        test_chebyshev_transforms(V)
    end
    @testset "DCT-II and DCT-III, $V" for V in DCT_VALUE_TYPES
        test_dcts(V)
    end
    @testset "FFTW's dct and idct" begin
        for N in (1, 2, 5, 64)
            f = rand(N)
            @test plan_dct2(f) * f ≈ FFTW.dct(f)
            @test plan_dct3(f) * f ≈ FFTW.idct(f)
        end
    end
    @testset "ForwardDiff" begin
        test_forwarddiff()
    end
    @testset "no allocations" begin
        for V in (Float64, SVector{3, Float64}, DT), (N, n) in ((36, 36), (36, 32))
            p = plan_chebyshev_transform(V, N; n)
            q = plan_ichebyshev_transform(V, N; n)
            x, y, c = myrand(V, N), zeros(V, N), zeros(V, n)
            assert_noalloc(() -> mul!(c, p, x))
            assert_noalloc(() -> mul!(y, q, c))
        end
    end
end
