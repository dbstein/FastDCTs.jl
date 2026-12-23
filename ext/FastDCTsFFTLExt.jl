# Batched transforms on GPUs (GPUBatchedDCTPlan): FFTL's real DCTs for every size, or, when the
# plan is made with `onepass = true`, a kernel of our own for the sizes that are powers of two.
#
# Segments with the same (N, n) form a class. By default each class goes through FFTL's real DCT
# (REDFT10, a DCT-II, for forward kinds; REDFT01, a DCT-III, for inverse kinds), reading the
# source and writing the destination in place: FFTL indexes its arrays linearly, and the arrays
# it gets (_SegmentArray) map its indices to the class's segments, with the scaling, the
# ordering's signs ((-1)^k for coefficient k with :increasing points), the zeros past the n
# coefficients of inverse kinds and the truncation to n coefficients of forward kinds. For even
# N whose N/2 has only small prime factors, FFTL does the whole DCT in one kernel (Makhoul's
# permutation, a complex FFT of N/2 and the post-processing), so that the class takes one pass
# through memory. (On CUDA, FFTL compiles its kernels for arrays of other types than CuArray
# from the branch array-hooks of github.com/dbstein/FFTL.jl on, which is not yet in a release;
# from its commit 1e4f9cf on, its DCTs take a segment's start once per segment, see
# FFTL.itembase below.)
#
# With `onepass = true`, the classes whose N is a power of two (4 ≤ N, and M·N floats fit in
# local memory) go through one kernel instead: each workgroup reads a few of their segments into
# local memory, transforms them there and writes the results (see "One pass" below), every such
# class in the same launch. FFTL takes a launch per class, and on Metal (Metal.jl 1.13) a task's
# launches run one after another, so for small batches in several sizes the one kernel is
# faster: on an Apple M3 Max, for SVector{3, Float32} values with N from 32 to 256, FFTL took
# 1.9–3.3 times the one-pass kernel's time for 10² segments, 1.4–2.9 for 10³, 0.7–1.5 for 10⁴
# and 1.04–1.12 for 10⁵ (each call synchronized; the ranges are over several runs, as small
# batches vary from one process to the next). On CUDA GPUs, where the classes run side by side
# (ext/FastDCTsCUDAExt.jl), the one-pass kernel was 1.1–2.2 times faster for 10² segments (an
# RTX A6000, an H100 and an RTX PRO 6000), and for larger batches it was faster or slower by the
# value type and the GPU (on the H100, SVector{3, Float64} 1.2–1.8 times faster from 10³
# segments on; with SVector{3, Dual{4, Float64}}, FFTL 1.1–1.3 times faster on every GPU). Until
# December 2026 the one-pass kernel was the default.
module FastDCTsFFTLExt

using FastDCTs: FastDCTs, Segments, GPUBatchedDCTPlan, ValuesToCoefficients, CoefficientsToValues,
    DCT2, DCT3, ForwardKind, InverseKind, ChebyshevKind, _elements_per_value, _check_input_ranges,
    _check_output_ranges, _extents
import FFTL
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index, @Const, @localmem, @synchronize
import Adapt
using GPUArraysCore: AbstractGPUArray, AbstractGPUVector
using LinearAlgebra: LinearAlgebra, mul!

FastDCTs._backend(X::AbstractGPUArray) = KA.get_backend(X)

# Rows of the class table of the one-pass kernel (one column per class). Ends are cumulative
# over the classes, so class c has tiles end[c-1]:end[c]-1 (0-based).
const FIRST = 1         # the class's first segment in the segment table (0-based)
const SIZE_N = 2        # N
const SIZE_n = 3        # n
const COUNT = 4         # S, its number of segments
const ONEPASS_END = 5   # one-pass tiles (classes whose N is a power of two): ⌈S/G⌉, G per tile

# Work-items per workgroup of the one-pass kernel
const GROUP = 256

# local memory for one tile, on every GPU backend (Metal has 32 KiB)
const LOCAL_BYTES = 32768

# The classes that go through the one-pass kernel: N a power of two, at least 4 (its
# post-processing takes pairs of points), and one segment's M·N floats in local memory (in two
# planes, a little more: see _local_floats).
_onepass(N, M, T) = N >= 4 && ispow2(N) && _local_floats(M * N, T) * sizeof(T) <= LOCAL_BYTES

# A tile of the one-pass kernel holds G = ⌊CAP/(M·N)⌋ segments of a class, CAP floats: 6 KiB, or
# more if a segment of the plan's largest one-pass N needs it (one kernel for all the classes,
# so the larger tiles serve the smaller N as well). On an M3 Max, tiles of 6 KiB were faster than
# of 12 KiB.
const ONEPASS_BYTES = 6144

# The most floats an item of the one-pass kernel loads before storing them (see _onepass_load!)
const LOAD_CHUNK = 8

# A class that goes through FFTL: its segments' starts in the source and in the destination
# (device, 0-based elements, S of them: the live ones, then the padding, see _padded), and
# FFTL's DCT of its array (see _SegmentArray)
struct FFTLClass{I, T, P}
    N::Int
    n::Int
    S::Int                # segments, padding included
    live::Int             # segments without the padding
    in_starts::I
    out_starts::I
    scales::NTuple{2, T}  # of coefficient 0 and of the others
    fft::P
end

struct Execution{I, R, W, C, F, S}
    classes::I            # device, 5 × classes: the rows above
    members::I            # device, 2 × segments, by class: where their inputs and outputs start
                          # (0-based elements of the source and destination)
    scales::R             # device, 2 × classes: the scale of coefficient 0, and of the others
    onepass_tiles::Int
    twiddles::W           # device: e^{-iπj/2Nmax}, j < 2Nmax, Nmax the largest one-pass N
    onepass_tile::C       # Val(CAP)
    fftl::Vector{F}       # the classes that go through FFTL
    streams::S            # their streams, or nothing (FastDCTs._class_streams)
end

# The scales of coefficient 0 and of the others, between the coefficients and FFTL's DCTs:
# REDFT10 gives Yₖ = 2 Σⱼ xⱼ cos(πk(2j+1)/2N); REDFT01 gives yⱼ = X₀ + 2 Σₖ Xₖ cos(πk(2j+1)/2N).
_scales(::Type{ValuesToCoefficients}, N) = (1 / (2N), 1 / N)
_scales(::Type{CoefficientsToValues}, N) = (1.0, 0.5)
_scales(::Type{DCT2}, N) = (sqrt(1 / N) / 2, sqrt(1 / (2N)))
_scales(::Type{DCT3}, N) = (sqrt(1 / N), sqrt(1 / (2N)))

_fftl_kind(::Type{<:ForwardKind}) = FFTL.REDFT10
_fftl_kind(::Type{<:InverseKind}) = FFTL.REDFT01

FastDCTs._gpu_batched_plan(::KA.CPU, ::Type{K}, ::Type{T}, ::Val{M}, s::Segments,
                           ordering::Symbol, onepass::Bool) where {K, T, M} =
    throw(ArgumentError("batched transforms on the CPU use FFTW: leave `backend` out"))

function FastDCTs._gpu_batched_plan(backend::KA.Backend, ::Type{K}, ::Type{T}, ::Val{M}, s::Segments,
                                    ordering::Symbol, onepass::Bool) where {K, T, M}
    in_starts = K <: ForwardKind ? s.value_starts : s.coefficient_starts
    out_starts = K <: ForwardKind ? s.coefficient_starts : s.value_starts
    sizes = sort!(unique!(collect(zip(s.N, s.n))))
    in_one_pass = [onepass && _onepass(N, M, T) for (N, _) in sizes]
    all(in_one_pass) || _check_fftl(backend)
    Nmax = maximum((N for ((N, _), o) in zip(sizes, in_one_pass) if o); init = 1)
    CAP = max(fld(ONEPASS_BYTES, sizeof(T)), M * Nmax)
    class_of = Dict(size => c for (c, size) in enumerate(sizes))
    members = [Int[] for _ in sizes]
    for f in sortperm(in_starts)          # within a class, by where the inputs start
        push!(members[class_of[(s.N[f], s.n[f])]], f)
    end

    classes = zeros(Int, 5, length(sizes))
    table = zeros(Int, 2, length(s))
    scales = zeros(T, 2, length(sizes))
    onepass_end = first = 0
    for (c, (N, n)) in enumerate(sizes)
        S = length(members[c])
        in_one_pass[c] && (onepass_end += cld(S, fld(CAP, M * N)))
        classes[:, c] .= (first, N, n, S, onepass_end)
        for (i, f) in enumerate(members[c])
            table[:, first + i] .= (in_starts[f] - 1, out_starts[f] - 1)
        end
        scales[:, c] .= _scales(K, N)
        first += S
    end
    # 32-bit indices when every index fits: into the arrays, and into the arrays FFTL transforms
    fftl = findall(!, in_one_pass)
    bound = max(M * (maximum(table; init = 0) + maximum(s.N; init = 0)),
                maximum((M * sizes[c][1] * _padded(classes[COUNT, c]) for c in fftl); init = 0))
    I = bound < typemax(Int32) ? Int32 : Int64

    strided = _strided(M)
    fftl_classes = map(fftl) do c
        (N, n), live = sizes[c], classes[COUNT, c]
        S = _padded(live)
        own = table[:, classes[FIRST, c]+1:classes[FIRST, c]+live]
        # (the padding reads the first segment and writes nothing)
        ins = I[own[1, :]; fill(own[1, 1], S - live)]
        outs = I[own[2, :]; zeros(I, S - live)]
        fft = FFTL.plan_ka_r2r(backend, T, strided ? (M, N, S) : (N, M * S), (_fftl_kind(K),);
                               region = strided ? (2:2) : (1:1))
        FFTLClass(N, n, S, live, _to_device(backend, ins), _to_device(backend, outs), T.(_scales(K, N)), fft)
    end
    twiddles = [Complex{T}(cispi(-j / (2Nmax))) for j in 0:2Nmax-1]
    exec = Execution(_to_device(backend, I.(classes)), _to_device(backend, I.(table)),
                     _to_device(backend, scales), onepass_end, _to_device(backend, twiddles), Val(CAP),
                     fftl_classes, FastDCTs._class_streams(backend, length(fftl_classes), onepass_end > 0))
    output_order = sortperm(out_starts)
    return GPUBatchedDCTPlan{K, T, M, typeof(backend), typeof(exec)}(
        s, output_order, _extents(K, Val(M), s, output_order), ordering, onepass, backend, exec)
end

# FFTL compiles its CUDA kernels for the plan's CuArrays; for other array types (as
# _SegmentArray) from the branch array-hooks of github.com/dbstein/FFTL.jl on.
function _check_fftl(backend)
    nameof(typeof(backend)) === :CUDABackend || return nothing
    isdefined(Base.get_extension(FFTL, :FFTLKernelAbstractionsExt), :other_kernel) ||
        throw(ArgumentError("batched transforms on CUDA GPUs need FFTL's kernels for other array types: " *
                            "FFTL from the branch array-hooks of https://github.com/dbstein/FFTL.jl"))
    return nothing
end

function _to_device(backend, A::Array)
    D = KA.allocate(backend, eltype(A), size(A))
    copyto!(D, A)
    return D
end

################################################################################
# Applying a plan

function LinearAlgebra.mul!(Y::AbstractVector, p::GPUBatchedDCTPlan{K, T, M}, X::AbstractVector) where {K, T, M}
    rx = _elements_per_value(eltype(X), T, Val(M))
    ry = _elements_per_value(eltype(Y), T, Val(M))
    _check_device_array(p, "source", X)
    _check_device_array(p, "destination", Y)
    Base.mightalias(X, Y) && throw(ArgumentError("the source and destination of a batched transform must not share memory"))
    _check_input_ranges(p, length(X), rx)
    _check_output_ranges(p, length(Y), ry)
    e = p.exec
    I = eltype(e.classes)
    flip = K <: ChebyshevKind && p.ordering === :increasing
    y, x = reinterpret(T, Y), reinterpret(T, X)
    fftl(i) = (c = e.fftl[i]; _fftl!(y, x, c, K, Val(M), Val(c.N), Val(_strided(M)), flip, M ÷ rx, M ÷ ry))
    function onepass()
        e.onepass_tiles > 0 || return nothing
        _onepass!(p.backend, GROUP)(y, x, e.classes, e.members, e.scales, e.twiddles, Val(M),
                                    e.onepass_tile, Val(K <: ForwardKind), flip, I(M ÷ rx), I(M ÷ ry);
                                    ndrange = GROUP * e.onepass_tiles)
        return nothing
    end
    FastDCTs._run_classes(fftl, onepass, e.streams, length(e.fftl))
    return Y
end

function _check_device_array(p::GPUBatchedDCTPlan, what::String, A::AbstractVector)
    A isa AbstractGPUVector ||
        throw(ArgumentError("the $what of a batched transform on a GPU must be a GPU vector (or a contiguous view of one), got a $(typeof(A))"))
    typeof(KA.get_backend(A)) === typeof(p.backend) ||
        throw(ArgumentError("the $what is on $(KA.get_backend(A)), the plan on $(p.backend)"))
    return nothing
end

# The class of tile g (0-based), by the row `which` of tile ends, and g's index in its class.
@inline function _class_of(classes, which::Int, g)
    c = one(g)
    @inbounds while classes[which, c] <= g
        c += one(g)
    end
    @inbounds start = c == one(g) ? zero(g) : classes[which, c - one(g)]
    return c, g - start
end


################################################################################
# FFTL: the other classes

# The array FFTL transforms for a class (S segments, padding included, of N values of M floats):
# - plain layout: N × (M·S), the DCTs along dimension 1. Line l = s·M + m (0-based) is float m
#   of the values of segment s, its element j at index l·N + j.
# - strided layout: M × N × S, the DCTs along dimension 2. Float m of value j of segment s is at
#   index m + M·j + M·N·s, M·j + m past the segment's start, where the segment keeps it.
# FFTL reads a line of the plain layout element by element, so that neighbouring threads read
# floats M apart. In the strided layout they read neighbouring floats, but FFTL's workgroups
# take one segment each (their lines divide M). The strided layout's time over the plain one's
# for 10⁵ segments, N from 32 to 256 or from 48 to 224, on an RTX A6000: Float32 1.4 (M = 2),
# 1.05–1.2 (M = 3), 0.9–1.0 (M = 4), 0.4 (M = 15); Float64 1.8–3.4 (M = 2 to 4) and 0.9–1.0
# (M = 15), where the A6000's Float64 arithmetic is the limit. On an H100, with FFTL's item
# hooks (FFTL.itembase, below), for 24000 segments of N = 96, forward and inverse: Float32 1.3
# and 1.8 (M = 3), 0.36 and 0.37 (M = 15); Float64 0.9 and 1.4 (M = 3), 0.3 and 0.5 (M = 15).
_strided(M) = M >= 4

# A class's segment count, padded: FFTL compiles its kernels for each array size, and takes the
# lines of a workgroup as a divisor of the number of lines (a small one if that number has a
# large prime factor). The next multiple of the largest power of two ≤ S/8: at most 1/8 more.
_padded(S) = S < 16 ? S : (q = prevpow(2, S ÷ 8); cld(S, q) * q)

# A class's array for FFTL, over the source (W = :read) or the destination (W = :write), in the
# strided layout (ST) or the plain one. Reading, elements j ≥ n are zero; writing, only the
# elements j < n of the live segments go out (segments from `live` on are the padding, whose
# starts are the first segment's in the source). With SC, the elements are multiplied by the
# scale of coefficient j (sc0 for j = 0, else sc1, negated for odd j with flip).
struct _SegmentArray{W, T, N, M, ST, SC, J, D, I, R} <: AbstractArray{T, R}
    data::D             # the source or destination, as floats
    starts::I           # per segment: where it starts, in elements of the source or destination (0-based)
    E::J                # floats per element
    S::J                # segments, padding included
    live::J
    n::J
    sc0::T
    sc1::T
    flip::Bool
end

_SegmentArray{W, T, N, M, ST, SC}(data::D, starts::I, E::J, S::J, live::J, n::J, sc0, sc1,
                                  flip::Bool) where {W, T, N, M, ST, SC, J, D, I} =
    _SegmentArray{W, T, N, M, ST, SC, J, D, I, ST ? 3 : 2}(data, starts, E, S, live, n, T(sc0), T(sc1), flip)

Base.size(A::_SegmentArray{W, T, N, M, false}) where {W, T, N, M} = (N, M * Int(A.S))
Base.size(A::_SegmentArray{W, T, N, M, true}) where {W, T, N, M} = (M, N, Int(A.S))
Base.IndexStyle(::Type{<:_SegmentArray}) = IndexLinear()

_rewrap(A::_SegmentArray{W, T, N, M, ST, SC}, data, starts) where {W, T, N, M, ST, SC} =
    _SegmentArray{W, T, N, M, ST, SC}(data, starts, A.E, A.S, A.live, A.n, A.sc0, A.sc1, A.flip)
Adapt.adapt_structure(to, A::_SegmentArray) = _rewrap(A, Adapt.adapt(to, A.data), Adapt.adapt(to, A.starts))
# (FFTL's CUDA kernels read their source through Base.Experimental.Const)
Base.Experimental.Const(A::_SegmentArray{:read}) =
    _rewrap(A, Base.Experimental.Const(A.data), Base.Experimental.Const(A.starts))

# The segment s, value j and the float's place r in the segment (0-based) of linear index i
@inline function _locate(A::_SegmentArray{W, T, N, M, false}, i) where {W, T, N, M}
    U = unsigned(typeof(A.S))
    i0 = (i - one(i)) % U
    l = i0 ÷ U(N)
    j = i0 - l * U(N)
    s = l ÷ U(M)
    return s, j, U(M) * j + (l - s * U(M))
end
@inline function _locate(A::_SegmentArray{W, T, N, M, true}, i) where {W, T, N, M}
    U = unsigned(typeof(A.S))
    i0 = (i - one(i)) % U
    s = i0 ÷ U(M * N)
    r = i0 - s * U(M * N)
    return s, r ÷ U(M), r
end

# where that float is in the source or destination (1-based)
@inline _float_index(A::_SegmentArray, s, r) =
    (@inbounds A.starts[s + one(s)]) * A.E + r % typeof(A.E) + one(A.E)

@inline _scaled(A::_SegmentArray{W, T, N, M, ST, true}, v, j) where {W, T, N, M, ST} =
    v * _coefficient_scale(A.sc0, A.sc1, j, A.flip)
@inline _scaled(A::_SegmentArray{W, T, N, M, ST, false}, v, j) where {W, T, N, M, ST} = v

@inline function Base.getindex(A::_SegmentArray{:read, T}, i::Integer) where T
    s, j, r = _locate(A, i)
    j < A.n % typeof(j) || return zero(T)
    return _scaled(A, @inbounds(A.data[_float_index(A, s, r)]), j)
end
Base.getindex(::_SegmentArray{:write}, ::Integer) =
    throw(ArgumentError("the destination FFTL writes for a batched transform can't be read"))

@inline function Base.setindex!(A::_SegmentArray{:write}, v, i::Integer)
    s, j, r = _locate(A, i)
    if (j < A.n % typeof(j)) & (s < A.live % typeof(s))
        @inbounds A.data[_float_index(A, s, r)] = _scaled(A, v, j)
    end
    return A
end

# FFTL's DCT kernels read and write a batch item from its base (FFTL.itembase, from commit
# 1e4f9cf of the branch array-hooks of github.com/dbstein/FFTL.jl on), so that a segment's start is looked up once per
# item and not for every element. An item is a segment (strided layout: its element r is float
# r mod M of value ⌊r/M⌋) or a line (plain layout: line s·M + m, its element r is float m of
# value r). The base is where the item's element 0 is in the source or destination, in floats
# (0-based); -1 for the padding segments in the destination. Linear indexing stays for FFTL's
# other kernels.
@static if isdefined(FFTL, :itembase)
    @inline function FFTL.itembase(A::_SegmentArray{W, T, N, M, ST}, o, len) where {W, T, N, M, ST}
        J = typeof(A.E)
        U = unsigned(J)
        q = o % U
        s = ST ? q : q ÷ U(M)
        m = ST ? zero(J) : (q - s * U(M)) % J
        W === :read || s < A.live % U || return -one(J)
        return (@inbounds A.starts[s + one(U)]) * A.E + m
    end

    # value j of the item's element r, and where the element is past the base
    @inline function _item_place(A::_SegmentArray{W, T, N, M, ST}, r) where {W, T, N, M, ST}
        J = typeof(A.E)
        U = unsigned(J)
        j = ST ? r % U ÷ U(M) : r % U
        return j, ST ? r % J : J(M) * (r % J)
    end

    @inline function FFTL.loaditem(A::_SegmentArray{:read, T}, b, r) where T
        j, k = _item_place(A, r)
        j < A.n % typeof(j) || return zero(T)
        return _scaled(A, @inbounds(A.data[b + k + one(k)]), j)
    end

    @inline function FFTL.storeitem!(A::_SegmentArray{:write}, b, r, v)
        j, k = _item_place(A, r)
        if (j < A.n % typeof(j)) & (b >= zero(b))
            @inbounds A.data[b + k + one(k)] = _scaled(A, v, j)
        end
        return nothing
    end
end

# Class c's DCT, FFTL reading the source x and writing the destination y (both as floats, Ex
# and Ey floats per element)
function _fftl!(y, x, c::FFTLClass{I, T}, ::Type{K}, ::Val{M}, ::Val{N}, ::Val{ST}, flip::Bool,
                Ex, Ey) where {I, T, K, M, N, ST}
    J = eltype(I)
    S, live = J(c.S), J(c.live)
    if K <: ForwardKind      # the values in; the first n coefficients out, scaled
        X = _SegmentArray{:read, T, N, M, ST, false}(x, c.in_starts, J(Ex), S, live, J(N), 1, 1, false)
        Y = _SegmentArray{:write, T, N, M, ST, true}(y, c.out_starts, J(Ey), S, live, J(c.n), c.scales..., flip)
    else                     # the n coefficients in, scaled; the values out
        X = _SegmentArray{:read, T, N, M, ST, true}(x, c.in_starts, J(Ex), S, live, J(c.n), c.scales..., flip)
        Y = _SegmentArray{:write, T, N, M, ST, false}(y, c.out_starts, J(Ey), S, live, J(N), 1, 1, false)
    end
    mul!(Y, c.fft, X)
    return nothing
end

################################################################################
# One pass: the classes whose N is a power of two
#
# Makhoul's DCT through a complex FFT of half the length (J. Makhoul, "A fast cosine transform
# in one and two dimensions", IEEE Trans. ASSP 28, 1980), all in local memory. A workgroup takes
# one tile, G = ⌊CAP/(M·N)⌋ segments of a class; float m of the tile's sl-th segment is its line
# l = sl·M + m. With L = N/2:
# - forward kinds (REDFT10, Yₖ = 2 Σⱼ xⱼ cos(πk(2j+1)/2N)): the values go in reordered,
#   v_j = x_2j and v_{N-1-j} = x_2j+1, as the L complex numbers z_j = v_2j + i v_2j+1, in
#   bit-reversed order; the FFT Z of z, in place, in natural order; then, with
#   Vₖ = Zₖ + conj(Z_{L-k}) - i e^{-2πik/N} (Zₖ - conj(Z_{L-k})) and u = e^{-iπk/2N} Vₖ,
#   Yₖ = Re u and Y_{N-k} = -Im u for 0 < k < L, Y₀ = 2(Re Z₀ + Im Z₀), Y_L = √2 (Re Z₀ - Im Z₀);
#   the first n of them, scaled, go out.
# - inverse kinds (REDFT01, yⱼ = X₀ + 2 Σₖ Xₖ cos(πk(2j+1)/2N), the transpose of REDFT10 but
#   for X₀'s factor): the n coefficients go in scaled, then zeros; with
#   Uₖ = e^{iπk/2N} (Xₖ - i X_{N-k}) (X_N = 0), so that U_{k+L} = conj(U_{L-k}),
#   Zₖ = (Uₖ + U_{k+L}) + i e^{2πik/N} (Uₖ - U_{k+L}) for k < L; the inverse FFT z of Z (as the
#   conjugate of the FFT of conj(Z), so that both directions use the same stages); then
#   v_2j = Re z_j and v_2j+1 = Im z_j, and the values y_2j = v_j, y_2j+1 = v_{N-1-j} go out.
# The FFT is radix-2 decimation in time, two stages per pass through local memory (radix 2²)
# and a last single stage when log₂L is odd. Its twiddles come from a table, e^{-iπj/2Nmax}.
# Every phase is done by the GROUP work-items of the workgroup, item `item` taking the
# phase's units (floats, butterflies, coefficient pairs) item, item + GROUP, ….
#
# Local memory holds a line as L complex numbers (z, Z, U) or N real coefficients (X, Y), in
# two planes: point c of line l is x = l·L + c of the first plane (its real part) and of the
# second (its imaginary part); real coefficient q of line l is point q mod L of plane ⌊q/L⌋.
# A plane keeps point x at x ⊻ S(x ≫ B), S(h) = (h ⊻ h≪2 ⊻ h≪3 ⊻ h≪4 ⊻ h≫4) mod 2^B, where
# 2^B banks serve an access: 32 banks of 4 bytes serve a warp's 4-byte floats (B = 5), and
# NVIDIA GPUs serve 8-byte floats a half-warp at a time, from 16 banks of 8 bytes (B = 4). The
# second plane starts half the banks past the first. In a radix-2² stage of half-span 2^lh, the
# points of a warp's 32 butterflies are the butterflies' indices with two bits inserted at bit
# lh: they cover x's bits {0, …, lh-1} ∪ {lh+2, …, 6}, and S's columns for x's bits 5 and 6 put
# back bank bits lh and lh+1, whatever lh is. So the FFT's stages have no bank conflicts; the
# pre- and post-processing take up to 1.5 times the accesses' minimum number of passes through
# the banks, and the loads and stores, whose values' M floats go to M lines, up to 2.75 times
# (counted for N = 32 to 1024 and M = 1, 3 and 15). (Lines of N interleaved floats without S
# took 4 to 15 times, the most for the widest values, and the kernel was bound by local memory.)

# log₂ of the banks that serve one access to local memory (see above)
@inline _bank_bits(::Type{T}) where T = sizeof(T) == 8 ? 4 : 5

# Where point x of a plane sits in it (0-based). Linear over GF(2):
# _swizzle(x ⊻ y) = _swizzle(x) ⊻ _swizzle(y).
@inline function _swizzle(x, ::Val{B}) where B
    h = x >> B
    return x ⊻ ((h ⊻ (h << 2) ⊻ (h << 3) ⊻ (h << 4) ⊻ (h >> 4)) & typeof(x)((1 << B) - 1))
end

# For a tile of CAP floats: where the second plane starts, past the first plane's CAP/2 floats
# and half the banks on; and the local memory the tile takes, in floats.
@inline _plane_offset(CAP, B) = cld(CAP ÷ 2, 1 << B) * (1 << B) + (1 << (B - 1))
@inline _local_floats(CAP, ::Type{T}) where T = _plane_offset(CAP, _bank_bits(T)) + CAP ÷ 2

# The scale of coefficient k: sc0 for k = 0, sc1 for the others, negated for odd k if flip.
@inline _coefficient_scale(sc0, sc1, k, flip::Bool) = k == 0 ? sc0 : ifelse(flip & isodd(k), -sc1, sc1)

# Index arithmetic: shifts and masks for N (a power of two), multiplies (and multiplies-high,
# for ÷ M) by the constant M, no divisions. Shift amounts are masked to below the bit width:
# Julia defines x >> n and x << n for every n, and GPUs execute the selects for n < 0 and
# n ≥ the bit width, which the compiler drops for a masked amount.
@inline _shr(x, n) = x >> ((n % UInt32) & UInt32(8sizeof(x) - 1))
@inline _shl(x, n) = x << ((n % UInt32) & UInt32(8sizeof(x) - 1))

# The lowest lg bits of i, reversed (1 ≤ lg ≤ 32): one instruction on GPUs. (LLVM's intrinsic:
# Base.bitreverse is written out in shifts and masks, which compile to about 15 instructions.)
@inline _bitreverse32(u::UInt32) = ccall("llvm.bitreverse.i32", llvmcall, UInt32, (UInt32,), u)
@inline _bitreverse(i, lg) = _shr(_bitreverse32(i % UInt32), UInt32(32) - (lg % UInt32)) % typeof(i)

# e^{-2πi num/2^lg} from the table e^{-iπj/2Nmax}, j < 2Nmax, with stride = 4Nmax >> lg
# (2^lg ≤ 4Nmax)
@inline _twiddle(table, num, stride) = @inbounds table[num * stride + one(num)]

# (r + i·i) w, as a pair of floats
@inline _cmul(r, i, w) = (r * real(w) - i * imag(w), r * imag(w) + i * real(w))

# Makhoul's order: where value j of a line goes among v (and where it comes back from)
@inline _makhoul(j, N) = iseven(j) ? j >> 1 : N - one(N) - (j >> 1)

# The one-pass tile of workgroup `group` (0-based): its class's N, n, log₂N and scales; its
# first segment (0-based, in the class's order in `members`), its number of segments ns and of
# lines ns·M; tw = 4Nmax, for the twiddles' strides; and where the two planes start in local
# memory (1-based).
@inline function _onepass_tile(classes, scales, twiddles, group, ::Val{M}, ::Val{CAP}, ::Val{B}) where {M, CAP, B}
    I = eltype(classes)
    c, t = _class_of(classes, ONEPASS_END, group)
    @inbounds N, n, S = classes[SIZE_N, c], classes[SIZE_n, c], classes[COUNT, c]
    lgN = trailing_zeros(N) % I
    G = _shr(I(CAP ÷ M), lgN)                     # ⌊CAP/(M·N)⌋ segments per tile
    s0 = t * G
    ns = min(G, S - s0)
    @inbounds return (; N, n, lgN, first = classes[FIRST, c] + s0, ns, lines = ns * I(M),
                        tw = I(2) * (length(twiddles) % I),
                        sc0 = scales[1, c], sc1 = scales[2, c],
                        re = 1, im = _plane_offset(CAP, B) + 1)
end

# Float f of a tile is float m of value j of the tile's segment sl, f = (sl·N + j)·M + m. (A
# work-item works out each of its floats f = item, item + GROUP, … from f, rather than
# stepping from one to the next: in registers, a chain of steps takes more of them, and the
# compiler can recompute f where it needs it.)
@inline function _split(f, tl, ::Val{M}) where M
    I = typeof(f)
    r = ((f % UInt32) ÷ UInt32(M)) % I            # unsigned: a multiply-high and a shift
    return _shr(r, tl.lgN), r & (tl.N - one(I)), f - r * I(M)
end

# One pass, 1: the tile's segments from the source, M·N (forward) or M·n (inverse) contiguous
# floats each, into local memory: forward kinds in Makhoul's order, as complex numbers in
# bit-reversed order; inverse kinds as real coefficients, scaled, and zeros past the n
# coefficients. An item loads in chunks of at most LOAD_CHUNK floats, all of a chunk's loads
# before its stores (the more registers a chunk takes, the fewer workgroups fit for wide
# values).
@inline function _onepass_load!(buf, x, members, tl, E, item, m::Val{M}, ::Val{CAP}, ::Val{forward},
                                flip::Bool, bb::Val) where {M, CAP, forward}
    (; N, n, lgN, first, ns, sc0, sc1, re, im) = tl
    I = typeof(N)
    L = N >> 1
    nr = forward ? N : n
    K = cld(CAP, GROUP)                   # floats per item
    C = cld(K, LOAD_CHUNK)                # chunks
    W = cld(K, C)                         # floats per chunk
    ntuple(@inline(c -> begin
        v = ntuple(@inline(k -> begin
            sl, j, mm = _split(item + I(((c - 1) * W + k - 1) * GROUP), tl, m)
            @inbounds sl < ns && j < nr ?
                x[members[I(2) * (first + sl) + one(I)] * E + j * I(M) + mm + one(I)] : zero(eltype(buf))
        end), Val(W))
        ntuple(@inline(k -> begin
            # (where the float goes worked out whether or not it is the tile's, and only the
            # store skipped: a predicated store rather than a branch)
            sl, j, mm = _split(item + I(((c - 1) * W + k - 1) * GROUP), tl, m)
            line = _shl(sl * I(M) + mm, lgN - one(I))            # l·L, for line l = sl·M + m
            if forward
                p = _makhoul(j, N)
                a = ifelse(isodd(p), I(im), I(re)) + _swizzle(line | _bitreverse(p >> 1, lgN - one(I)), bb)
                value = v[k]
            else
                a = ifelse(j >= L, I(im), I(re)) + _swizzle(line | (j & (L - one(I))), bb)
                value = v[k] * _coefficient_scale(sc0, sc1, j, flip)
            end
            if sl < ns
                @inbounds buf[Int(a)] = value
            end
            nothing
        end), Val(W))
        nothing
    end), Val(C))
    return nothing
end

# The post-processing (forward kinds) and pre-processing (inverse kinds) take a line's points
# in pairs: point k and point L - k, for 0 < k < L/2, and points 0 and L/2. A line has L/2 pairs,
# pair kk of line l taking points a = l·L + kk and b; between them they hold four real
# coefficients, Y_k, Y_{N-k}, Y_{L-k} and Y_{L+k} (Y_0, Y_L, Y_{L/2} and Y_{3L/2} for kk = 0), and
# these need Z_k and Z_{L-k}, and only them (and the other way round for X and Z).

# Pair u = l·L/2 + kk of a tile: kk, the other point pb = L - kk (L/2 for kk = 0), and l·L
@inline function _pair(u, N)
    I = typeof(u)
    L = N >> 1
    kk = u & ((L >> 1) - one(I))
    return kk, ifelse(kk == zero(I), L >> 1, L - kk), (u ⊻ kk) << 1
end

# One pass, inverse kinds: conj(Z_k) as a pair of floats, from X_k, X_{N-k}, X_{L-k} and X_{L+k}
# (sN and sQ: the strides of e^{-2πik/N} and e^{-iπk/2N})
@inline function _dct3_point(a0, b0, c0, d0, k, sN, sQ, twiddles)
    s = inv(sqrt(typeof(a0)(2)))
    w = conj(_twiddle(twiddles, k, sQ))                       # e^{iπk/2N}
    Ur, Ui = _cmul(a0, -b0, w)                                 # U_k
    Br, Bi = _cmul(c0, d0, w)
    Br, Bi = (Br + Bi) * s, (Bi - Br) * s                      # e^{-iπ/4} e^{iπk/2N} (c + id) = U_{k+L}
    Or, Oi = _cmul(Ur - Br, Ui - Bi, conj(_twiddle(twiddles, k, sN)))   # × e^{2πik/N}
    return Ur + Br - Oi, -(Ui + Bi + Or)                       # conj(Z_k) = conj(E + iO)
end

# One pass, inverse kinds, 2a: for each line and pair, from its four real coefficients,
# conj(Z_kk) and conj(Z_b) into registers
@inline function _dct3_read(buf, twiddles, tl, item, ::Val{M}, ::Val{CAP}, bb::Val) where {M, CAP}
    (; N, lgN, lines, tw, re, im) = tl
    I = typeof(N)
    units = _shl(lines, lgN - I(2))                        # L/2 pairs per line
    sN, sQ = _shr(tw, lgN), _shr(tw, lgN + I(2))
    return ntuple(@inline(k -> begin
        u = item + I((k - 1) * GROUP)
        if u < units
            kk, pb, line = _pair(u, N)
            a, b = Int(_swizzle(line | kk, bb)), Int(_swizzle(line | pb, bb))
            @inbounds ra, ia, rb, ib = buf[re + a], buf[im + a], buf[re + b], buf[im + b]
            # X_k, X_{N-k}, X_{L-k}, X_{L+k}, then X_{L-k}, X_{L+k}, X_k, X_{N-k}; for kk = 0
            # X_0, 0, X_L, X_L, then X_{L/2}, X_{3L/2}, X_{L/2}, X_{3L/2} (selected, not branched:
            # a warp would run both branches)
            z0 = kk == zero(I)
            (_dct3_point(ra, ifelse(z0, zero(ra), ib), ifelse(z0, ia, rb), ia, kk, sN, sQ, twiddles)...,
             _dct3_point(rb, ifelse(z0, ib, ia), ifelse(z0, rb, ra), ib, pb, sN, sQ, twiddles)...)
        else
            ntuple(_ -> zero(eltype(buf)), Val(4))
        end
    end), Val(cld(CAP, 4GROUP)))
end

# One pass, inverse kinds, 2b: each pair's conj(Z_kk) and conj(Z_b) into local memory, in
# bit-reversed order
@inline function _dct3_write!(buf, P, tl, item, ::Val{M}, ::Val{CAP}, bb::Val) where {M, CAP}
    (; N, lgN, lines, re, im) = tl
    I = typeof(N)
    units = _shl(lines, lgN - I(2))
    ntuple(@inline(k -> begin
        u = item + I((k - 1) * GROUP)
        if u < units
            kk, pb, line = _pair(u, N)
            zr, zi, wr, wi = P[k]
            a = Int(_swizzle(line | _bitreverse(kk, lgN - one(I)), bb))
            b = Int(_swizzle(line | _bitreverse(pb, lgN - one(I)), bb))
            @inbounds buf[re + a], buf[im + a] = zr, zi
            @inbounds buf[re + b], buf[im + b] = wr, wi
        end
        nothing
    end), Val(cld(CAP, 4GROUP)))
    return nothing
end

# One pass, 3: one radix-2 stage of half-span h = 2^lh, the butterflies (i, i + h) in blocks of
# 2h, N/4 per line: butterfly u = l·N/4 + t is at i = l·L + (t ÷ h)·2h + t mod h = 2u - u mod h
@inline function _radix2!(buf, twiddles, tl, lh, item, ::Val{M}, ::Val{CAP}, bb::Val) where {M, CAP}
    (; lgN, lines, tw, re, im) = tl
    I = typeof(lgN)
    h = _shl(one(I), lh)
    dh = _swizzle(h, bb)                                   # point i + h: i ⊻ h
    st = _shr(tw, lh + one(I))                             # e^{-2πi pos/2h}
    units = _shl(lines, lgN - I(2))
    ntuple(@inline(k -> begin
        u = item + I((k - 1) * GROUP)
        if u < units
            pos = u & (h - one(I))
            a0 = _swizzle(((u ⊻ pos) << 1) | pos, bb)
            i0, i1 = Int(a0), Int(a0 ⊻ dh)
            @inbounds ar, ai, br, bi = buf[re + i0], buf[im + i0], buf[re + i1], buf[im + i1]
            tr, ti = _cmul(br, bi, _twiddle(twiddles, pos, st))
            @inbounds buf[re + i0], buf[im + i0] = ar + tr, ai + ti
            @inbounds buf[re + i1], buf[im + i1] = ar - tr, ai - ti
        end
        nothing
    end), Val(cld(CAP, 4GROUP)))
    return nothing
end

# One pass, 3: two radix-2 stages, of half-spans h = 2^lh and 2h, on the points (i, i + h,
# i + 2h, i + 3h) in blocks of 4h, N/8 per line: butterfly u is at i = 4u - 3(u mod h)
@inline function _radix4!(buf, twiddles, tl, lh, item, ::Val{M}, ::Val{CAP}, bb::Val) where {M, CAP}
    (; lgN, lines, tw, re, im) = tl
    I = typeof(lgN)
    h = _shl(one(I), lh)
    d1 = _swizzle(h, bb)                                   # points i + h, i + 2h: i ⊻ h, i ⊻ 2h
    d2 = _swizzle(I(2) * h, bb)
    sA = _shr(tw, lh + one(I))                             # e^{-2πi pos/2h}
    sB = sA >> 1                                           # e^{-2πi pos/4h}
    units = _shl(lines, lgN - I(3))
    ntuple(@inline(k -> begin
        u = item + I((k - 1) * GROUP)
        if u < units
            pos = u & (h - one(I))
            a0 = _swizzle(((u ⊻ pos) << 2) | pos, bb)
            a2 = a0 ⊻ d2
            i0, i1, i2, i3 = Int(a0), Int(a0 ⊻ d1), Int(a2), Int(a2 ⊻ d1)
            @inbounds a0r, a0i, a1r, a1i = buf[re + i0], buf[im + i0], buf[re + i1], buf[im + i1]
            @inbounds a2r, a2i, a3r, a3i = buf[re + i2], buf[im + i2], buf[re + i3], buf[im + i3]
            wA = _twiddle(twiddles, pos, sA)
            wB = _twiddle(twiddles, pos, sB)
            tr, ti = _cmul(a1r, a1i, wA)
            b0r, b0i, b1r, b1i = a0r + tr, a0i + ti, a0r - tr, a0i - ti
            tr, ti = _cmul(a3r, a3i, wA)
            b2r, b2i, b3r, b3i = a2r + tr, a2i + ti, a2r - tr, a2i - ti
            tr, ti = _cmul(b2r, b2i, wB)
            @inbounds buf[re + i0], buf[im + i0], buf[re + i2], buf[im + i2] = b0r + tr, b0i + ti, b0r - tr, b0i - ti
            tr, ti = _cmul(b3r, b3i, wB)
            tr, ti = ti, -tr                               # × e^{-2πi (pos + h)/4h}: -i wB
            @inbounds buf[re + i1], buf[im + i1], buf[re + i3], buf[im + i3] = b1r + tr, b1i + ti, b1r - tr, b1i - ti
        end
        nothing
    end), Val(cld(CAP, 8GROUP)))
    return nothing
end

# One pass, forward kinds: Y_k and Y_{N-k}, scaled, from A = Z_k and B = conj(Z_{L-k}) (sN and
# sQ: the strides of e^{-2πik/N} and e^{-iπk/2N})
@inline function _dct2_point(Ar, Ai, Br, Bi, k, tl, sN, sQ, twiddles, flip::Bool)
    (; N, sc0, sc1) = tl
    Or, Oi = _cmul(Ai - Bi, Br - Ar, _twiddle(twiddles, k, sN))               # -i e^{-2πik/N} (A - B)
    ur, ui = _cmul(Ar + Br + Or, Ai + Bi + Oi, _twiddle(twiddles, k, sQ))     # × e^{-iπk/2N}
    return ur * _coefficient_scale(sc0, sc1, k, flip), -ui * _coefficient_scale(sc0, sc1, N - k, flip)
end

# One pass, forward kinds, 4: for each line and pair, from Z_kk and Z_b, its four real
# coefficients, scaled, in place (a pair's floats are its own: no barrier between reads and
# writes)
@inline function _dct2!(buf, twiddles, tl, flip::Bool, item, ::Val{M}, ::Val{CAP}, bb::Val) where {M, CAP}
    (; N, lgN, lines, tw, sc0, sc1, re, im) = tl
    I = typeof(N)
    T = eltype(buf)
    L = N >> 1
    units = _shl(lines, lgN - I(2))                        # L/2 pairs per line
    sN, sQ = _shr(tw, lgN), _shr(tw, lgN + I(2))
    ntuple(@inline(k -> begin
        u = item + I((k - 1) * GROUP)
        if u < units
            kk, pb, line = _pair(u, N)
            a, b = Int(_swizzle(line | kk, bb)), Int(_swizzle(line | pb, bb))
            @inbounds Ar, Ai, Pr, Pi = buf[re + a], buf[im + a], buf[re + b], buf[im + b]
            # Y_k, Y_{N-k} from Z_k, conj(Z_{L-k}); Y_{L-k}, Y_{L+k} from Z_{L-k}, conj(Z_k). For
            # kk = 0, the first with B = conj(Z_0) gives Y_0 (and 0), the second with
            # B = conj(Z_{L/2}) gives Y_{L/2}, Y_{3L/2}, and Y_L comes apart. (Selected, not
            # branched: a warp would run both branches.)
            z0 = kk == zero(I)
            r1, s1 = _dct2_point(Ar, Ai, ifelse(z0, Ar, Pr), ifelse(z0, -Ai, -Pi), kk, tl, sN, sQ, twiddles, flip)
            r2, s2 = _dct2_point(Pr, Pi, ifelse(z0, Pr, Ar), ifelse(z0, -Pi, -Ai), pb, tl, sN, sQ, twiddles, flip)
            yL = sqrt(T(2)) * (Ar - Ai) * _coefficient_scale(sc0, sc1, L, flip)
            @inbounds buf[re + a], buf[im + a] = r1, ifelse(z0, yL, s2)
            @inbounds buf[re + b], buf[im + b] = r2, ifelse(z0, s2, s1)
        end
        nothing
    end), Val(cld(CAP, 4GROUP)))
    return nothing
end

# One pass, 5: the lines into the destination, M·n (forward) or M·N (inverse) contiguous floats
# per segment: forward kinds the real coefficients; inverse kinds value j from v at Makhoul's
# place p, local memory holding conj(z) (so v_p is minus its float for odd p).
@inline function _onepass_store!(y, buf, members, tl, E, item, m::Val{M}, ::Val{CAP}, ::Val{forward},
                                 bb::Val) where {M, CAP, forward}
    (; N, n, lgN, first, ns, re, im) = tl
    I = typeof(N)
    L = N >> 1
    nw = forward ? n : N
    ntuple(@inline(k -> begin
        sl, j, mm = _split(item + I((k - 1) * GROUP), tl, m)
        line = _shl(sl * I(M) + mm, lgN - one(I))                # l·L, for line l = sl·M + m
        if forward
            a = ifelse(j >= L, I(im), I(re)) + _swizzle(line | (j & (L - one(I))), bb)
        else
            p = _makhoul(j, N)
            a = ifelse(isodd(p), I(im), I(re)) + _swizzle(line | (p >> 1), bb)
        end
        if sl < ns && j < nw
            @inbounds w = buf[Int(a)]
            v = forward ? w : ifelse(isodd(_makhoul(j, N)), -w, w)
            @inbounds y[members[I(2) * (first + sl) + I(2)] * E + j * I(M) + mm + one(I)] = v
        end
        nothing
    end), Val(cld(CAP, GROUP)))
    return nothing
end

# (unsafe_indices: no splitting at @synchronize, so that registers live across it; the
# ndrange is whole workgroups. @synchronize also fences device memory: on an M3 Max, barriers
# for local memory alone were 2% faster, but they need KernelInterface, which only recent
# KernelAbstractions 0.10 releases have. Workgroups that looped over tiles, reading the next
# while transforming the current one, were slower there.)
@kernel unsafe_indices = true function _onepass!(y, @Const(x), @Const(classes), @Const(members), @Const(scales),
                                                 @Const(twiddles), m::Val{M}, cap::Val{CAP}, fw::Val{forward},
                                                 flip::Bool, Ein, Eout) where {M, CAP, forward}
    bb = Val(_bank_bits(eltype(y)))
    buf = @localmem eltype(y) (_local_floats(CAP, eltype(y)),)
    I = eltype(classes)
    item = (@index(Local, Linear) - 1) % I
    tl = _onepass_tile(classes, scales, twiddles, (@index(Group, Linear) - 1) % I, m, cap, bb)
    _onepass_load!(buf, x, members, tl, Ein, item, m, cap, fw, flip, bb)
    @synchronize
    if !forward
        P = _dct3_read(buf, twiddles, tl, item, m, cap, bb)
        @synchronize
        _dct3_write!(buf, P, tl, item, m, cap, bb)
        @synchronize
    end
    lgL = tl.lgN - one(I)
    for s in zero(I):(lgL >> 1) - one(I)
        _radix4!(buf, twiddles, tl, I(2) * s, item, m, cap, bb)
        @synchronize
    end
    if isodd(lgL)
        _radix2!(buf, twiddles, tl, lgL - one(I), item, m, cap, bb)
        @synchronize
    end
    if forward
        _dct2!(buf, twiddles, tl, flip, item, m, cap, bb)
        @synchronize
    end
    # (The store takes its floats as item ⊻ 1, not item: a warp still takes the same floats, but
    # otherwise its index arithmetic is the load's, which the compiler then keeps in registers
    # through every phase instead of doing it again.)
    _onepass_store!(y, buf, members, tl, Eout, item ⊻ one(I), m, cap, fw, bb)
end

end
