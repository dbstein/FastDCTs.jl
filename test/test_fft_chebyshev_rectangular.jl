
function test_fft_chebyshev_rectangular()
    T = Float64
    N = 32
    Nsmall = 16

    ##### Scalar roundtrip #####

    rdct = getPlannedRectangularDCT(T, T, N, Nsmall)
    ridct = getPlannedRectangularIDCT(T, T, N, Nsmall)

    # Low-order coefficients should survive roundtrip exactly
    coeffs = zeros(Nsmall)
    coeffs[1] = 1.0
    coeffs[2] = 0.5
    coeffs[4] = 0.3

    vals = zeros(N)
    mul!(vals, ridct, coeffs)
    coeffs_rec = zeros(Nsmall)
    mul!(coeffs_rec, rdct, vals)
    @test coeffs ≈ coeffs_rec

    ##### SVector roundtrip #####

    ET = SVector{3, T}
    rdct_v = getPlannedRectangularDCT(T, ET, N, Nsmall)
    ridct_v = getPlannedRectangularIDCT(T, ET, N, Nsmall)

    coeffs_v = zeros(ET, Nsmall)
    coeffs_v[1] = SVector(1.0, 2.0, 3.0)
    coeffs_v[3] = SVector(0.1, 0.2, 0.3)

    vals_v = zeros(ET, N)
    mul!(vals_v, ridct_v, coeffs_v)
    coeffs_v_rec = zeros(ET, Nsmall)
    mul!(coeffs_v_rec, rdct_v, vals_v)
    @test coeffs_v ≈ coeffs_v_rec

    ##### ForwardDiff.Dual roundtrip #####

    DT = ForwardDiff.Dual{Nothing, T, 1}
    rdct_d = getPlannedRectangularDCT(T, DT, N, Nsmall)
    ridct_d = getPlannedRectangularIDCT(T, DT, N, Nsmall)

    coeffs_d = zeros(DT, Nsmall)
    coeffs_d[1] = DT(1.0)
    coeffs_d[2] = DT(0.5)

    vals_d = zeros(DT, N)
    mul!(vals_d, ridct_d, coeffs_d)
    coeffs_d_rec = zeros(DT, Nsmall)
    mul!(coeffs_d_rec, rdct_d, vals_d)
    @test coeffs_d ≈ coeffs_d_rec

    ##### Square case matches regular transform #####

    pdct = getPlannedDCT(T, T, :values2modes, N)
    pidct = getPlannedIDCT(T, T, :modes2values, N)
    rdct_sq = getPlannedRectangularDCT(T, T, N, N)
    ridct_sq = getPlannedRectangularIDCT(T, T, N, N)

    test_coeffs = randn(N)
    v1 = zeros(N)
    v2 = zeros(N)
    mul!(v1, pidct, test_coeffs)
    mul!(v2, ridct_sq, test_coeffs)
    @test v1 ≈ v2

    c1 = zeros(N)
    c2 = zeros(N)
    mul!(c1, pdct, v1)
    mul!(c2, rdct_sq, v1)
    @test c1 ≈ c2

    ##### Truncation discards high modes #####

    # Full transform of N values gives N coefficients; rectangular gives first Nsmall
    test_vals = sin.(ChebyshevTPoints(N, T))
    full_coeffs = zeros(N)
    mul!(full_coeffs, pdct, test_vals)
    rect_coeffs = zeros(Nsmall)
    mul!(rect_coeffs, rdct, test_vals)
    @test full_coeffs[1:Nsmall] ≈ rect_coeffs

    ##### Different Nsmall values #####

    for Ns in [1, 8, 24, 31, 32]
        rp = getPlannedRectangularDCT(T, T, N, Ns)
        rip = getPlannedRectangularIDCT(T, T, N, Ns)
        c = zeros(Ns)
        c[1] = 1.0
        v = zeros(N)
        mul!(v, rip, c)
        c_rec = zeros(Ns)
        mul!(c_rec, rp, v)
        @test c ≈ c_rec
    end

    ##### Cached access returns same object #####

    p1 = getPlannedRectangularDCT(T, T, N, Nsmall)
    p2 = getPlannedRectangularDCT(T, T, N, Nsmall)
    @test p1 === p2

    p3 = getPlannedRectangularIDCT(T, T, N, Nsmall)
    p4 = getPlannedRectangularIDCT(T, T, N, Nsmall)
    @test p3 === p4
end

@testset "FFT Chebyshev Rectangular" begin
    test_fft_chebyshev_rectangular()
end
