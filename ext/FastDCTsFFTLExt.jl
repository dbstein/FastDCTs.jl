# Batched transforms on GPUs (GPUBatchedDCTPlan), with FFTL's real DCTs and KernelAbstractions
# kernels.
#
# Segments with the same (N, n) form a class. Each class has an N × (M·S) matrix in a scratch
# buffer (S segments of that class, M floats per value): column (s-1)·M + m holds float m of the
# values (or coefficients) of the class's s-th segment, so that FFTL's DCTs run along contiguous
# columns. (In the transposed layout, rows (s-1)·M + m and DCTs along dimension 2, FFTL's DCT of
# N = 256 for 25,000 segments of SVector{3, Float32} took 2–4× longer on an Apple M3 Max, by a
# factor that changed with the number of rows.) A call:
# 1. gather: one kernel copies every segment from the source into its class's matrix (inverse
#    kinds: the coefficients scaled, the missing ones as zero);
# 2. one FFTL DCT per class, into a second scratch buffer of the same layout (forward kinds:
#    REDFT10, a DCT-II; inverse kinds: REDFT01, a DCT-III);
# 3. scatter: one kernel copies the results into the destination (forward kinds: the first n
#    modes, scaled).
# The ordering's signs ((-1)^k for coefficient k with :increasing points) go into the scaling.
#
# Gather and scatter transpose each segment: in the source its floats go value after value (the
# M floats of a value together), in the matrix column after column (float m of every value
# together). Each workgroup moves one tile, TS segments × TJ values, through local memory, so
# that it reads and writes contiguous runs of floats on both sides: M·TJ floats of each segment
# in the source, TJ floats of each of the tile's M·TS columns in the matrix. The work per float is
# small enough to matter in Float32: each item does all its loads before its stores, in unrolled
# code, with its index arithmetic in the class table's integer type (Int32 when it fits). With
# the transposed layout (above), measured on an H100: without tiles the writes on one side came
# in pieces of M floats, 12 bytes for SVector{3, Float32}, and ran at about half of copy speed;
# the tiles alone were no faster than no tiles; with the other changes the gather and scatter
# took a quarter less time than without tiles.
module FastDCTsFFTLExt

using FastDCTs: FastDCTs, Segments, GPUBatchedDCTPlan, ValuesToCoefficients, CoefficientsToValues,
    DCT2, DCT3, ForwardKind, InverseKind, ChebyshevKind, _elements_per_value, _check_input_ranges,
    _check_output_ranges
import FFTL
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index, @Const, @localmem, @synchronize
using GPUArraysCore: AbstractGPUArray, AbstractGPUVector
using LinearAlgebra: LinearAlgebra, mul!

FastDCTs._backend(X::AbstractGPUArray) = KA.get_backend(X)

# Rows of the class table (one column per class). Ends are cumulative over the classes, so
# class c has tiles end[c-1]:end[c]-1 (0-based).
const GATHER_END = 1    # gather tiles: ⌈S/TS⌉·⌈N/TJ⌉
const SCATTER_END = 2   # scatter tiles: ⌈S/TS⌉·⌈n/TJ⌉ (forward kinds) or ⌈S/TS⌉·⌈N/TJ⌉ (inverse)
const BASE = 3          # where the class's matrix starts in the scratch buffers (0-based)
const FIRST = 4         # the class's first segment in the segment table (0-based)
const SIZE_N = 5        # N
const SIZE_n = 6        # n
const COUNT = 7         # S, its number of segments

# Work-items per workgroup of the gather and scatter
const GROUP = 256

# A tile of the gather and scatter: TS segments × TJ values, about 2048 floats: 32 values
# (fewer for values of more than 64 floats) and as many segments as fit. Its segments are runs
# of M·TJ floats in the source or destination, its M·TS columns in the class's matrix runs of TJ
# floats (for SVector{3}: 96 and 32). Smaller tiles were slower, in Float32 especially.
function _tile_shape(M::Int)
    TJ = clamp(fld(2048, M), 1, 32)
    return (max(1, fld(2048, M * TJ)), TJ)
end

# local memory for one tile, on every GPU backend (Metal has 32 KiB)
const LOCAL_BYTES = 32768

struct Execution{I, R, A, X, P}
    classes::I            # device, 7 × classes: the rows above
    members::I            # device, 2 × segments, by class: where their inputs and outputs start
                          # (0-based elements of the source and destination)
    scales::R             # device, 2 × classes: the scale of coefficient 0, and of the others
    gather_tiles::Int
    scatter_tiles::Int
    input::A              # device scratch: the gathered inputs of all classes
    output::A             # device scratch: their DCTs
    inputs::Vector{X}     # per class: its N × (M·S) matrix in `input`
    outputs::Vector{X}    # and in `output`
    ffts::Vector{P}       # per class: FFTL's DCT along dimension 1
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
                           ordering::Symbol) where {K, T, M} =
    throw(ArgumentError("batched transforms on the CPU use FFTW: leave `backend` out"))

function FastDCTs._gpu_batched_plan(backend::KA.Backend, ::Type{K}, ::Type{T}, ::Val{M}, s::Segments,
                                    ordering::Symbol) where {K, T, M}
    forward = K <: ForwardKind
    TS, TJ = _tile_shape(M)
    M * TS * TJ * sizeof(T) <= LOCAL_BYTES ||
        throw(ArgumentError("values of $M $T are too wide for batches on GPUs (at most $(LOCAL_BYTES ÷ sizeof(T)) floats)"))
    in_starts = forward ? s.value_starts : s.coefficient_starts
    out_starts = forward ? s.coefficient_starts : s.value_starts
    sizes = sort!(unique!(collect(zip(s.N, s.n))))
    class_of = Dict(size => c for (c, size) in enumerate(sizes))
    members = [Int[] for _ in sizes]
    for f in sortperm(in_starts)          # within a class, by where the inputs start
        push!(members[class_of[(s.N[f], s.n[f])]], f)
    end

    classes = zeros(Int, 7, length(sizes))
    table = zeros(Int, 2, length(s))
    scales = zeros(T, 2, length(sizes))
    gather_end = scatter_end = base = first = 0
    for (c, (N, n)) in enumerate(sizes)
        S = length(members[c])
        gather_end += cld(S, TS) * cld(N, TJ)
        scatter_end += cld(S, TS) * cld(forward ? n : N, TJ)
        classes[:, c] .= (gather_end, scatter_end, base, first, N, n, S)
        for (i, f) in enumerate(members[c])
            table[:, first + i] .= (in_starts[f] - 1, out_starts[f] - 1)
        end
        scales[:, c] .= _scales(K, N)
        base += M * S * N
        first += S
    end
    # 32-bit indices when every index into the arrays fits (faster on GPUs)
    bound = max(base, M * (maximum(table; init = 0) + maximum(s.N; init = 0)))
    I = bound < typemax(Int32) ? Int32 : Int64

    input = KA.zeros(backend, T, base)
    output = KA.zeros(backend, T, base)
    matrix(buffer, c) = (S = classes[COUNT, c]; N = classes[SIZE_N, c]; b = classes[BASE, c];
                         reshape(view(buffer, b+1:b+M*S*N), N, M * S))
    inputs = [matrix(input, c) for c in eachindex(sizes)]
    outputs = [matrix(output, c) for c in eachindex(sizes)]
    ffts = [FFTL.plan_ka_r2r(backend, T, size(inputs[c]), (_fftl_kind(K),); region = 1:1)
            for c in eachindex(sizes)]
    exec = Execution(_to_device(backend, I.(classes)), _to_device(backend, I.(table)),
                     _to_device(backend, scales), gather_end, scatter_end, input, output,
                     inputs, outputs, ffts)
    return GPUBatchedDCTPlan{K, T, M, typeof(backend), typeof(exec)}(
        s, sortperm(out_starts), ordering, backend, exec)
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
    e.gather_tiles == 0 && return Y
    I = eltype(e.classes)
    flip = K <: ChebyshevKind && p.ordering === :increasing
    TS, TJ = _tile_shape(M)
    _gather!(p.backend, GROUP)(e.input, reinterpret(T, X), e.classes, e.members, e.scales,
                               Val(M), Val(TS), Val(TJ), Val(K <: InverseKind), flip, I(M ÷ rx);
                               ndrange = GROUP * e.gather_tiles)
    for c in eachindex(e.ffts)
        mul!(e.outputs[c], e.ffts[c], e.inputs[c])
    end
    _scatter!(p.backend, GROUP)(reinterpret(T, Y), e.output, e.classes, e.members, e.scales,
                                Val(M), Val(TS), Val(TJ), Val(K <: ForwardKind), flip, I(M ÷ ry);
                                ndrange = GROUP * e.scatter_tiles)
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
    c = 1
    @inbounds while classes[which, c] <= g
        c += 1
    end
    @inbounds start = c == 1 ? zero(g) : classes[which, c - 1]
    return c, g - start
end

@inline _scale(scales, c, k, flip::Bool) =
    @inbounds (k == 0 ? scales[1, c] : scales[2, c]) * ifelse(flip & isodd(k), -1, 1)

# The tile of workgroup `group` (0-based) of the gather or scatter: its class c, the class's N,
# n and S, the tile's first segment s0 and first value j0 (0-based), and its numbers of
# segments and of values. The class's matrix has `wide ? N : n` values to cover.
@inline function _tile(classes, which::Int, group, ::Val{TS}, ::Val{TJ}, wide::Bool) where {TS, TJ}
    I = eltype(classes)
    c, t = _class_of(classes, which, group % I)
    @inbounds N, n, S = classes[SIZE_N, c], classes[SIZE_n, c], classes[COUNT, c]
    width = wide ? N : n
    blocks = cld(width, I(TJ))
    s0, j0 = (t ÷ blocks) * I(TS), (t % blocks) * I(TJ)
    return c, N, n, S, s0, j0, min(I(TS), S - s0), min(I(TJ), width - j0)
end

# In local memory a tile is an (M·TS) × TJ matrix: float m of value jl of the tile's sl-th
# segment at sl·M + m + M·TS·jl (0-based); its row sl·M + m is a run of TJ floats of the class's
# matrix, in column (s0 + sl)·M + m. Each phase below is
# done by the GROUP work-items of a workgroup, item `item` (0-based) taking the tile's floats
# item, item + GROUP, …; the phases recompute the tile from `group`, so nothing but the tile
# lives across @synchronize.

# Gather, phase 1: the tile's segments from the source, M·TJ contiguous floats each (the
# values the source has: n for inverse kinds). All of an item's loads come before its stores,
# so that many loads are in flight at once.
@inline function _gather_read!(tile, x, classes, members, ::Val{M}, ts::Val{TS}, tj::Val{TJ},
                               ::Val{inverse}, E, group, item) where {M, TS, TJ, inverse}
    I = eltype(classes)
    c, N, n, S, s0, j0, ns, nj = _tile(classes, GATHER_END, group, ts, tj, true)
    nr = clamp((inverse ? n : N) - j0, zero(I), nj)
    @inbounds first = classes[FIRST, c] + s0 + one(I)
    it = item % I
    v = ntuple(@inline(k -> begin
        sl, q = divrem(it + I((k - 1) * GROUP), I(M * TJ))
        @inbounds sl < ns && q < I(M) * nr ?
            x[members[1, first + sl] * E + j0 * I(M) + q + one(I)] : zero(eltype(tile))
    end), Val(cld(M * TS * TJ, GROUP)))
    ntuple(@inline(k -> begin
        sl, q = divrem(it + I((k - 1) * GROUP), I(M * TJ))
        if sl < ns && q < I(M) * nr
            jl, m = divrem(q, I(M))
            @inbounds tile[sl * I(M) + m + I(M * TS) * jl + one(I)] = v[k]
        end
        nothing
    end), Val(cld(M * TS * TJ, GROUP)))
    return nothing
end

# Gather, phase 2: the tile into the class's matrix, M·TS runs of TJ contiguous floats
# (inverse kinds: scaled, and zero past the n coefficients).
@inline function _gather_write!(buffer, tile, classes, scales, ::Val{M}, ts::Val{TS}, tj::Val{TJ},
                                ::Val{inverse}, flip::Bool, group, item) where {M, TS, TJ, inverse}
    I = eltype(classes)
    c, N, n, S, s0, j0, ns, nj = _tile(classes, GATHER_END, group, ts, tj, true)
    nr = clamp((inverse ? n : N) - j0, zero(I), nj)
    @inbounds base = classes[BASE, c] + s0 * I(M) * N + j0 + one(I)
    it = item % I
    ntuple(@inline(k -> begin
        r, jl = divrem(it + I((k - 1) * GROUP), I(TJ))
        if r < I(M) * ns && jl < nj
            v = jl < nr ? (@inbounds tile[r + I(M * TS) * jl + one(I)]) : zero(eltype(buffer))
            if inverse
                v *= _scale(scales, c, j0 + jl, flip)
            end
            @inbounds buffer[base + r * N + jl] = v
        end
        nothing
    end), Val(cld(M * TS * TJ, GROUP)))
    return nothing
end

# Scatter, phase 1: the tile from the class's matrix, M·TS runs of TJ contiguous floats
# (forward kinds: of the first n coefficients, scaled). Loads first, as in the gather.
@inline function _scatter_read!(tile, buffer, classes, scales, ::Val{M}, ts::Val{TS}, tj::Val{TJ},
                                ::Val{forward}, flip::Bool, group, item) where {M, TS, TJ, forward}
    I = eltype(classes)
    c, N, n, S, s0, k0, ns, nk = _tile(classes, SCATTER_END, group, ts, tj, !forward)
    @inbounds base = classes[BASE, c] + s0 * I(M) * N + k0 + one(I)
    it = item % I
    v = ntuple(@inline(i -> begin
        r, kl = divrem(it + I((i - 1) * GROUP), I(TJ))
        @inbounds r < I(M) * ns && kl < nk ? buffer[base + r * N + kl] : zero(eltype(tile))
    end), Val(cld(M * TS * TJ, GROUP)))
    ntuple(@inline(i -> begin
        r, kl = divrem(it + I((i - 1) * GROUP), I(TJ))
        if r < I(M) * ns && kl < nk
            @inbounds tile[r + I(M * TS) * kl + one(I)] =
                forward ? v[i] * _scale(scales, c, k0 + kl, flip) : v[i]
        end
        nothing
    end), Val(cld(M * TS * TJ, GROUP)))
    return nothing
end

# Scatter, phase 2: the tile's segments into the destination, M·TJ contiguous floats each.
@inline function _scatter_write!(y, tile, classes, members, ::Val{M}, ts::Val{TS}, tj::Val{TJ},
                                 ::Val{forward}, E, group, item) where {M, TS, TJ, forward}
    I = eltype(classes)
    c, N, n, S, s0, k0, ns, nk = _tile(classes, SCATTER_END, group, ts, tj, !forward)
    @inbounds first = classes[FIRST, c] + s0 + one(I)
    it = item % I
    ntuple(@inline(i -> begin
        sl, q = divrem(it + I((i - 1) * GROUP), I(M * TJ))
        if sl < ns && q < I(M) * nk
            kl, m = divrem(q, I(M))
            @inbounds y[members[2, first + sl] * E + k0 * I(M) + q + one(I)] =
                tile[sl * I(M) + m + I(M * TS) * kl + one(I)]
        end
        nothing
    end), Val(cld(M * TS * TJ, GROUP)))
    return nothing
end

@kernel function _gather!(buffer, @Const(x), @Const(classes), @Const(members), @Const(scales),
                          m::Val{M}, ts::Val{TS}, tj::Val{TJ}, inverse::Val, flip::Bool, E) where {M, TS, TJ}
    tile = @localmem eltype(buffer) (M * TS * TJ,)
    _gather_read!(tile, x, classes, members, m, ts, tj, inverse, E,
                  @index(Group, Linear) - 1, @index(Local, Linear) - 1)
    @synchronize
    _gather_write!(buffer, tile, classes, scales, m, ts, tj, inverse, flip,
                   @index(Group, Linear) - 1, @index(Local, Linear) - 1)
end

@kernel function _scatter!(y, @Const(buffer), @Const(classes), @Const(members), @Const(scales),
                           m::Val{M}, ts::Val{TS}, tj::Val{TJ}, forward::Val, flip::Bool, E) where {M, TS, TJ}
    tile = @localmem eltype(y) (M * TS * TJ,)
    _scatter_read!(tile, buffer, classes, scales, m, ts, tj, forward, flip,
                   @index(Group, Linear) - 1, @index(Local, Linear) - 1)
    @synchronize
    _scatter_write!(y, tile, classes, members, m, ts, tj, forward, E,
                    @index(Group, Linear) - 1, @index(Local, Linear) - 1)
end

end
