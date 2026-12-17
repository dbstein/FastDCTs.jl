# Plans are made without FFTW.UNALIGNED (which costs 1.5-3× in the FFT) and applied to
# scratch buffers aligned by hand. Bumper's bump pointer can be at any byte offset when
# mul! is called inside the caller's own @no_escape, so every offset must work.

# mul! inside an enclosing @no_escape whose next allocation starts `offset` bytes later
function mul_after_offset!(y, p, x, offset)
    @no_escape begin
        pad = @alloc(UInt8, offset)
        mul!(y, p, x)
        nothing
    end
    return y
end

_fftw_plan(p) = hasproperty(p.plan, :ialign) ? p.plan : p.plan.p    # inverse: inside a ScaledPlan

function test_alignment()
    for T in (Float64, Float32), ET in (T, SVector{3, T})
        N, n = 13, 9
        x  = myrand(ET, N)
        xs = myrand(ET, n)
        plans = (
            (getPlannedDCT(T, ET, :values2modes, N), x, N),
            (getPlannedIDCT(T, ET, :modes2values, N; ordering=:decreasing), x, N),
            (getPlannedDCT(T, ET, :typeII, N), x, N),
            (getPlannedRectangularDCT(T, ET, N, n), x, n),
            (getPlannedRectangularIDCT(T, ET, N, n), xs, N),
        )
        for (p, input, nout) in plans
            sq = hasproperty(p, :square_plan) ? p.square_plan : p
            @test _fftw_plan(sq).flags & FFTW.UNALIGNED == 0
            @test _fftw_plan(sq).ialign == 0
            ref = mul!(Vector{ET}(undef, nout), p, input)
            y = Vector{ET}(undef, nout)
            @test all(flat(mul_after_offset!(y, p, input, offset)) == flat(ref) for offset in 0:63)
            assert_noalloc(() -> mul_after_offset!(y, p, input, 5))
        end
    end
end

@testset "alignment" begin
    test_alignment()
end
