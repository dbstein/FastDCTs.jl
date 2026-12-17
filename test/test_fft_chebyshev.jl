
function test_fft_chebyshev()

    DT = ForwardDiff.Dual{nothing, Float64, 4}

    ############################################################################
    # DCT (values → modes)

    for N in (4, 11, 128)
        f = myrand(Float64, N)

        # :typeII matches FFTW's DCT-II (scalar Float64 only)
        p_fftw   = plan_dct(f; num_threads=1, flags=FFTW.ESTIMATE)
        p_typeII = PlannedDCT(Float64, Float64, :typeII, N; num_threads=1, flags=FFTW.ESTIMATE)
        @test p_fftw * f ≈ p_typeII * f

        # :values2modes matches inverse Vandermonde for all element types
        V  = ChebyshevVandermondeMatrix(N)
        iV = inv(V)
        for ET in (Float64, SVector{3, Float64}, DT, SVector{8, DT})
            f_ET  = myrand(ET, N)
            p_v2m = PlannedDCT(Float64, ET, :values2modes, N; flags=FFTW.ESTIMATE)
            @test iV * f_ET ≈ p_v2m * f_ET
        end
    end

    # DCT (values → modes)
    ############################################################################

    ############################################################################
    # IDCT (modes → values)

    for N in (4, 11, 128)
        f̂ = myrand(Float64, N)

        # :typeIII matches FFTW's DCT-III (scalar Float64 only)
        p_fftw    = plan_idct(f̂; num_threads=1, flags=FFTW.ESTIMATE)
        p_typeIII = PlannedIDCT(Float64, Float64, :typeIII, N; num_threads=1, flags=FFTW.ESTIMATE)
        @test p_fftw * f̂ ≈ p_typeIII * f̂

        # :modes2values matches Vandermonde for all element types
        V = ChebyshevVandermondeMatrix(N)
        for ET in (Float64, SVector{3, Float64}, DT, SVector{8, DT})
            f̂_ET  = myrand(ET, N)
            p_m2v = PlannedIDCT(Float64, ET, :modes2values, N; flags=FFTW.ESTIMATE)
            @test V * f̂_ET ≈ p_m2v * f̂_ET
        end
    end

    # IDCT (modes → values)
    ############################################################################

    ############################################################################
    # Allocation-free dict access

    assert_noalloc(() -> getPlannedDCT(Float64, Float64, :values2modes, 16; flags=FFTW.ESTIMATE))
    assert_noalloc(() -> getPlannedDCT(Float64, ForwardDiff.Dual{Nothing, Float64, 4}, :values2modes, 16; flags=FFTW.ESTIMATE))

    # Allocation-free dict access
    ############################################################################

    ############################################################################
    # ForwardDiff Jacobian

    function _Values2Modes(x::Vector{ET}) where ET
        T = ET <: ForwardDiff.Dual ? typeof(ForwardDiff.value(first(x))) : ET
        p = getPlannedDCT(T, ET, :values2modes, length(x); flags=FFTW.ESTIMATE)
        return p * x
    end
    x   = rand(16)
    cfg = ForwardDiff.JacobianConfig(nothing, zeros(16), ForwardDiff.Chunk{4}())
    J   = ForwardDiff.jacobian(_Values2Modes, x, cfg)

    function _Values2Modes!(y::Vector{ET}, x::Vector{ET}) where ET
        T = ET <: ForwardDiff.Dual ? typeof(ForwardDiff.value(first(x))) : ET
        p = getPlannedDCT(T, ET, :values2modes, length(x); flags=FFTW.ESTIMATE)
        mul!(y, p, x)
        return y
    end
    y    = similar(x)
    cfg! = ForwardDiff.JacobianConfig(nothing, zeros(16), zeros(16), ForwardDiff.Chunk{4}())
    J2   = zeros(16, 16)
    ForwardDiff.jacobian!(J2, _Values2Modes!, y, x, cfg!)
    @test J ≈ J2

    # ForwardDiff Jacobian
    ############################################################################

    ############################################################################
    # Rectangular DCT (values → truncated modes)

    for (N, Nsmall) in ((16, 12), (36, 32), (11, 7), (128, 100))
        iV = inv(ChebyshevVandermondeMatrix(N))
        for ET in (Float64, SVector{3, Float64}, DT, SVector{8, DT})
            f_ET = myrand(ET, N)
            p_rect = getPlannedRectangularDCT(Float64, ET, N, Nsmall)
            y_rect = Vector{ET}(undef, Nsmall)
            mul!(y_rect, p_rect, f_ET)
            y_ref = (iV * f_ET)[1:Nsmall]
            @test y_rect ≈ y_ref
        end
    end

    # Rectangular DCT (values → truncated modes)
    ############################################################################

    ############################################################################
    # Rectangular IDCT (zero-padded modes → values)

    for (N, Nsmall) in ((16, 12), (36, 32), (11, 7), (128, 100))
        V = ChebyshevVandermondeMatrix(N)
        for ET in (Float64, SVector{3, Float64}, DT, SVector{8, DT})
            f̂_ET = myrand(ET, Nsmall)
            p_rect = getPlannedRectangularIDCT(Float64, ET, N, Nsmall)
            y_rect = Vector{ET}(undef, N)
            mul!(y_rect, p_rect, f̂_ET)
            # Reference: zero-pad to N, then Vandermonde
            f̂_padded = [f̂_ET; zeros(ET, N - Nsmall)]
            y_ref = V * f̂_padded
            @test y_rect ≈ y_ref
        end
    end

    # Rectangular IDCT (zero-padded modes → values)
    ############################################################################

    ############################################################################
    # Rectangular roundtrip: DCT then IDCT recovers zero-padded input

    for (N, Nsmall) in ((16, 12), (36, 32))
        for ET in (Float64, SVector{3, Float64})
            f_ET = myrand(ET, N)
            coeffs = Vector{ET}(undef, Nsmall)
            mul!(coeffs, getPlannedRectangularDCT(Float64, ET, N, Nsmall), f_ET)
            vals = Vector{ET}(undef, N)
            mul!(vals, getPlannedRectangularIDCT(Float64, ET, N, Nsmall), coeffs)
            # Roundtrip through truncation loses high modes; for a smooth
            # function with fast-decaying coefficients the error is small.
            # Use a polynomial that lives entirely in the Nsmall-dimensional space.
            x = ChebyshevTPoints(N)
            poly_scalar = x .+ x.^2  # degree-2 polynomial, well within Nsmall
            poly = ET <: Real ? poly_scalar : [ET(fill(p, 3)...) for p in poly_scalar]
            coeffs_p = Vector{ET}(undef, Nsmall)
            mul!(coeffs_p, getPlannedRectangularDCT(Float64, ET, N, Nsmall), poly)
            vals_p = Vector{ET}(undef, N)
            mul!(vals_p, getPlannedRectangularIDCT(Float64, ET, N, Nsmall), coeffs_p)
            @test vals_p ≈ poly
        end
    end

    # Rectangular roundtrip
    ############################################################################

    ############################################################################
    # Allocation-free rectangular mul! — Vector inputs

    for ET in (Float64, SVector{3, Float64}, DT)
        N = 36; Nsmall = 32
        p_dct  = getPlannedRectangularDCT(Float64, ET, N, Nsmall)
        p_idct = getPlannedRectangularIDCT(Float64, ET, N, Nsmall)
        x_v = myrand(ET, N)
        y_v = Vector{ET}(undef, Nsmall)
        x̂_v = myrand(ET, Nsmall)
        z_v = Vector{ET}(undef, N)
        # warmup
        mul!(y_v, p_dct, x_v)
        mul!(z_v, p_idct, x̂_v)
        assert_noalloc(() -> mul!(y_v, p_dct, x_v))
        assert_noalloc(() -> mul!(z_v, p_idct, x̂_v))
    end

    # Allocation-free rectangular mul! — Vector inputs
    ############################################################################

    ############################################################################
    # Allocation-free rectangular mul! — SubArray inputs

    for ET in (Float64, SVector{3, Float64})
        N = 36; Nsmall = 32
        p_dct  = getPlannedRectangularDCT(Float64, ET, N, Nsmall)
        p_idct = getPlannedRectangularIDCT(Float64, ET, N, Nsmall)
        # SubArray input/output (simulates view-based access patterns)
        x_big = myrand(ET, N + 4)
        x_sub = @view x_big[1:N]
        y_big = Vector{ET}(undef, Nsmall + 4)
        y_sub = @view y_big[1:Nsmall]
        x̂_big = myrand(ET, Nsmall + 4)
        x̂_sub = @view x̂_big[1:Nsmall]
        z_big = Vector{ET}(undef, N + 4)
        z_sub = @view z_big[1:N]
        # warmup
        mul!(y_sub, p_dct, x_sub)
        mul!(z_sub, p_idct, x̂_sub)
        assert_noalloc(() -> mul!(y_sub, p_dct, x_sub))
        assert_noalloc(() -> mul!(z_sub, p_idct, x̂_sub))
    end

    # Allocation-free rectangular mul! — SubArray inputs
    ############################################################################

    ############################################################################
    # Allocation-free rectangular dict access

    getPlannedRectangularDCT(Float64, Float64, 36, 32)
    getPlannedRectangularIDCT(Float64, Float64, 36, 32)
    getPlannedRectangularDCT(Float64, SVector{3, Float64}, 36, 32)
    getPlannedRectangularIDCT(Float64, SVector{3, Float64}, 36, 32)
    assert_noalloc(() -> getPlannedRectangularDCT(Float64, Float64, 36, 32))
    assert_noalloc(() -> getPlannedRectangularIDCT(Float64, Float64, 36, 32))
    assert_noalloc(() -> getPlannedRectangularDCT(Float64, SVector{3, Float64}, 36, 32))
    assert_noalloc(() -> getPlannedRectangularIDCT(Float64, SVector{3, Float64}, 36, 32))

    # Allocation-free rectangular dict access
    ############################################################################

end

test_fft_chebyshev()
