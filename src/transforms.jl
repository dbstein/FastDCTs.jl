################################################################################
# The transforms: a DCT of length N through a real FFT of length N (Makhoul's algorithm).
#
# The input is viewed as an M×N real matrix (one column per element, M floats each); each of
# its M rows is transformed on its own, through two scratch matrices in which every transform
# is contiguous: an N×M real one and an (N÷2+1)×M complex one, for FFTW's real-to-complex FFT
# and its inverse (half the work of a complex FFT of the same length).
# - forward kinds: load the even-indexed values, then the odd-indexed ones reversed (real); FFT
#   (real to complex, the first N÷2+1 frequencies); unload the real part of the twiddled
#   result, the frequencies past N÷2 from the conjugates of the ones below (the FFT of real
#   data is conjugate symmetric)
# - inverse kinds: load the twiddled combinations x[k] - i x[N-k], k ≤ N÷2 (a conjugate
#   symmetric sequence, of which these are the first N÷2+1); backward FFT (complex to real);
#   unload the result reordered (the inverse of the forward load)

################################################################################
# Aligned scratch buffers
#
# FFTW uses its SIMD codelets only on arrays aligned like the array a plan was made on; a plan
# made with FFTW.UNALIGNED accepts any alignment but is 1.5-3× slower. Bumper allocates without
# alignment, so the scratch buffers are aligned by hand: _ALIGN - 1 extra bytes are allocated
# and each matrix starts at the first aligned address. Plans are made on matrices aligned the
# same way, so their recorded alignment always matches.

const _ALIGN = 64   # bytes: covers FFTW's SSE2 (16), AVX (32) and AVX-512 (64) requirements

# bytes to allocate for an aligned rows×cols matrix of eltype C
@inline _aligned_nbytes(::Type{C}, rows::Int, cols::Int) where C = rows * cols * sizeof(C) + _ALIGN - 1
# the rows×cols matrix of eltype C at the first _ALIGN-aligned address at or after ptr
@inline function _aligned_matrix(ptr::Ptr, ::Type{C}, rows::Int, cols::Int) where C
    address = (UInt(ptr) + UInt(_ALIGN - 1)) & ~UInt(_ALIGN - 1)
    return UnsafeArray(Ptr{C}(address), (rows, cols))
end

# The column stride, in elements of `bytes` bytes, of a scratch matrix with columns of `rows`
# elements: an odd number of 64-byte cache lines. Every column then starts on a cache line, and
# the columns spread over the cache's sets: with a stride of a multiple of 4 KiB they all fall
# in the same few sets, and loading 15 columns (N = 1024) took 7× as long.
@inline function _column_stride(rows::Int, bytes::Int)
    lines = cld(rows * bytes, 64)
    return (lines + iseven(lines)) * (64 ÷ bytes)
end

# The scratch of a transform of length N of elements of M floats of type T: the bytes to
# allocate, and the real N×M and complex (N÷2+1)×M matrices in them (views of matrices with
# padded columns)
@inline function _scratch_nbytes(::Type{T}, M::Int, N::Int) where T
    H = N ÷ 2 + 1
    return _aligned_nbytes(T, _column_stride(N, sizeof(T)), M) +
           _aligned_nbytes(Complex{T}, _column_stride(H, sizeof(Complex{T})), M)
end
@inline function _scratch(ptr::Ptr, ::Type{T}, M::Int, N::Int) where T
    H = N ÷ 2 + 1
    rstride, zstride = _column_stride(N, sizeof(T)), _column_stride(H, sizeof(Complex{T}))
    r = _aligned_matrix(ptr, T, rstride, M)
    z = _aligned_matrix(ptr + _aligned_nbytes(T, rstride, M), Complex{T}, zstride, M)
    return view(r, 1:N, :), view(z, 1:H, :)
end

################################################################################
# Load and unload
#
# x and y are M×N (or M×n) real matrices, one column per element; r (N×M) and z ((N÷2+1)×M)
# hold one transform per column. The loops run along the elements, reading and writing the M
# floats of an element together.

# forward kinds: r[:, j] = [x₀, x₂, x₄, …, …, x₅, x₃, x₁] (0-based), x being row j of x.
# Along x, two elements at a time: loops along every other element were vectorized with
# gathers when x is an UnsafeArray (batches), 7× slower.
function _load!(r::AbstractMatrix{T}, p::DCTPlan{<:ForwardKind, T, M},
                x::AbstractMatrix{T}) where {T, M}
    N = p.N
    for i in 0:fld(N, 2)-1
        for j in 1:M
            @inbounds r[i+1, j] = x[j, 2i+1]
            @inbounds r[N-i, j] = x[j, 2i+2]
        end
    end
    if isodd(N)
        for j in 1:M
            @inbounds r[fld(N, 2)+1, j] = x[j, N]
        end
    end
    return nothing
end

# forward kinds: the first n modes; mode k > N÷2 from frequency N - k, conjugated
function _unload!(y::AbstractMatrix{T}, p::DCTPlan{<:ForwardKind, T, M},
                  z::AbstractMatrix{Complex{T}}) where {T, M}
    N, n, w = p.N, p.n, p.twiddles
    H = N ÷ 2 + 1
    if M == 1
        # one transform: a loop along each half (faster here than the pairs below)
        for i in 1:min(n, H)
            @inbounds y[1, i] = real(w[i] * z[i, 1])
        end
        for i in H+1:n
            @inbounds y[1, i] = real(w[i] * conj(z[N-i+2, 1]))
        end
        return nothing
    end
    # Frequency k gives modes k and N - k; for 0 < k < N/2 (columns i = k + 1 and N - k + 1)
    # mode N - k is wanted for k ≥ N - n + 1.
    K = (N + 1) ÷ 2                         # last column i with a partner N - i + 2 > i
    for j in 1:M
        @inbounds y[j, 1] = real(w[1] * z[1, j])
    end
    for i in 2:min(K, n, N - n + 1)         # mode k only
        for j in 1:M
            @inbounds y[j, i] = real(w[i] * z[i, j])
        end
    end
    for i in max(2, N - n + 2):min(K, n)    # modes k and N - k
        @inbounds a, b = w[i], w[N-i+2]
        for j in 1:M
            @inbounds c = z[i, j]
            @inbounds y[j, i] = real(a * c)
            @inbounds y[j, N-i+2] = real(b * conj(c))
        end
    end
    if iseven(N) && N ÷ 2 < n               # mode N/2, its own partner
        for j in 1:M
            @inbounds y[j, H] = real(w[H] * z[H, j])
        end
    end
    return nothing
end

# inverse kinds: z[k] = w[k] (x[k] - i x[N-k]) for k = 0..N÷2 (x[N] = 0, and the modes past
# the n given are zero)
function _load!(z::AbstractMatrix{Complex{T}}, p::DCTPlan{<:InverseKind, T, M},
                x::AbstractMatrix{T}) where {T, M}
    N, n, w = p.N, p.n, p.twiddles
    H = N ÷ 2 + 1
    # With :increasing points the twiddle of column i carries (-1)^(i-1), but its partner
    # x[:, N-i+2] needs (-1)^(N-i+1): they differ by (-1)^N.
    imoddity = Complex{T}(0, (isodd(N) && p.ordering === :increasing) ? -1 : 1)
    for j in 1:M
        @inbounds z[1, j] = x[j, 1] * w[1]
    end
    # Column i pairs x[:, i] with x[:, N-i+2]; the partner exists (≤ n) for i ≥ a.
    # The ranges below partition 2:H; for n == N only the first is non-empty.
    a = N - n + 2
    for i in max(2, a):min(n, H)            # both present
        for j in 1:M
            @inbounds z[i, j] = w[i] * (x[j, i] - imoddity * x[j, N-i+2])
        end
    end
    for i in 2:min(n, a - 1, H)             # only x[:, i]
        for j in 1:M
            @inbounds z[i, j] = w[i] * x[j, i]
        end
    end
    for i in max(n + 1, a):H                # only the partner
        for j in 1:M
            @inbounds z[i, j] = w[i] * (-imoddity * x[j, N-i+2])
        end
    end
    for i in (n + 1):min(a - 1, H)          # neither
        for j in 1:M
            @inbounds z[i, j] = zero(Complex{T})
        end
    end
    return nothing
end

# inverse kinds: the inverse of the forward load, along y two elements at a time
function _unload!(y::AbstractMatrix{T}, p::DCTPlan{<:InverseKind, T, M},
                  r::AbstractMatrix{T}) where {T, M}
    N = p.N
    for i in 0:fld(N, 2)-1
        for j in 1:M
            @inbounds y[j, 2i+1] = r[i+1, j]
            @inbounds y[j, 2i+2] = r[N-i, j]
        end
    end
    if isodd(N)
        for j in 1:M
            @inbounds y[j, N] = r[fld(N, 2)+1, j]
        end
    end
    return nothing
end

################################################################################
# mul! and *

"""
    mul!(y::AbstractVector, p::DCTPlan, x::AbstractVector) -> y

Apply the plan `p` to `x`, writing the result to `y`, without allocating. The vectors may be
any `AbstractVector`s (views, reversed views, ranges, …) whose elements match the plan (see
[`DCTPlan`](@ref)), with `length(x) == size(p, 1)` and
`length(y) == AbstractFFTs.output_size(p, 1)`. `y` may be `x`.
"""
function LinearAlgebra.mul!(y::AbstractVector, p::DCTPlan{K, T, M}, x::AbstractVector) where {K, T, M}
    _check_eltype(eltype(x), T, Val(M))
    _check_eltype(eltype(y), T, Val(M))
    length(x) == _input_length(p) || _throw_length("input", _input_length(p), length(x))
    length(y) == _output_length(p) || _throw_length("output", _output_length(p), length(y))
    xr = _as_real_matrix(T, Val(M), x)
    yr = _as_real_matrix(T, Val(M), y)
    @no_escape begin
        r, z = _scratch(@alloc_ptr(_scratch_nbytes(T, M, p.N)), T, M, p.N)
        _transform!(yr, p, xr, r, z)
        nothing
    end
    return y
end

# The transform of the real matrix xr into yr, through the aligned scratch matrices r and z.
# Nothing is checked. The scratch matrices have the sizes, strides and alignment the FFTW plan
# was made for (_scratch), so the FFT skips FFTW.jl's checks of these, which cost 5-10 ns.
@inline function _transform!(yr::AbstractMatrix{T}, p::DCTPlan{<:ForwardKind, T, M}, xr::AbstractMatrix{T},
                             r::AbstractMatrix{T}, z::AbstractMatrix{Complex{T}}) where {T, M}
    _load!(r, p, xr)
    FFTW.unsafe_execute!(p.fft, r, z)
    _unload!(yr, p, z)
    return nothing
end
@inline function _transform!(yr::AbstractMatrix{T}, p::DCTPlan{<:InverseKind, T, M}, xr::AbstractMatrix{T},
                             r::AbstractMatrix{T}, z::AbstractMatrix{Complex{T}}) where {T, M}
    _load!(z, p, xr)
    FFTW.unsafe_execute!(p.fft, z, r)           # (overwrites z)
    _unload!(yr, p, r)
    return nothing
end

Base.:*(p::DCTPlan, x::AbstractVector) = mul!(similar(x, _output_length(p)), p, x)

# The M×N real matrix view of a vector of N elements each made of M values of type T
# (1×N for M == 1: reinterpret(reshape, T, x) would be the vector itself)
@inline _as_real_matrix(::Type{T}, ::Val{1}, x::AbstractVector) where T = transpose(reinterpret(T, x))
@inline _as_real_matrix(::Type{T}, ::Val{M}, x::AbstractVector) where {T, M} = reinterpret(reshape, T, x)

# (lazy strings: the message is built only if the error is shown, which keeps the callers free
# of runtime dispatch)
@noinline _throw_length(what::String, expected::Int, got::Int) =
    throw(DimensionMismatch(lazy"$what vector must have length $expected, got $got"))
