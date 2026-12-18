# Plans are made without FFTW.UNALIGNED (which costs 1.5-3× in the FFT) and applied to scratch
# buffers aligned by hand. Bumper's bump pointer can be at any byte offset when mul! is called
# inside the caller's own @no_escape, so every offset must work.

# mul! inside an enclosing @no_escape whose next allocation starts `offset` bytes later
function mul_after_offset!(y, p, x, offset)
    @no_escape begin
        pad = @alloc(UInt8, offset)
        mul!(y, p, x)
        nothing
    end
    return y
end

function test_alignment()
    for T in (Float64, Float32), V in (T, SVector{3, T})
        N, n = 13, 9
        x  = myrand(V, N)
        xs = myrand(V, n)
        plans = (
            (plan_chebyshev_transform(V, N), x, N),
            (plan_ichebyshev_transform(V, N; ordering = :decreasing), x, N),
            (plan_dct2(V, N), x, N),
            (plan_chebyshev_transform(V, N; n), x, n),
            (plan_ichebyshev_transform(V, N; n), xs, N),
        )
        for (p, input, nout) in plans
            @test p.fft.flags & FFTW.UNALIGNED == 0
            @test p.fft.ialign == 0
            ref = mul!(Vector{V}(undef, nout), p, input)
            y = Vector{V}(undef, nout)
            @test all(flat(mul_after_offset!(y, p, input, offset)) == flat(ref) for offset in 0:63)
            assert_noalloc(() -> mul_after_offset!(y, p, input, 5))
        end
    end
end

@testset "alignment" begin
    test_alignment()
end
