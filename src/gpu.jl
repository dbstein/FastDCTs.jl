################################################################################
# Batches on GPUs: the plan type. Making and applying these plans needs FFTL.jl and
# KernelAbstractions.jl, in ext/FastDCTsFFTLExt.jl.

"""
    GPUBatchedDCTPlan{K, T, M}

A batched plan (see [`BatchedDCTPlan`](@ref)) on a GPU. Made by the batch forms of the plan
functions from a GPU array, or with `backend` a KernelAbstractions GPU backend:

    plan_chebyshev_transform(X::AbstractGPUVector, s::Segments; ordering = :increasing)
    plan_chebyshev_transform(V::Type, s::Segments; ordering, backend = CUDABackend())

and likewise `plan_ichebyshev_transform`, `plan_dct2` and `plan_dct3`. Needs FFTL.jl
(`using FFTL`) as well as the GPU's package (CUDA.jl, Metal.jl, AMDGPU.jl, oneAPI.jl).

Apply it with `mul!(Y, p, X)`, as a `BatchedDCTPlan`, where `X` and `Y` are GPU vectors on the
plan's backend (or contiguous views of them). Differences from the CPU:
- The call returns once the work is queued, on the task's stream, like other GPU operations.
- FFTL's plans for some sizes hold scratch memory on the device, so a plan must not run on
  two streams at once (from two tasks, for example). Make one plan per stream.
- Sizes N that are powers of two, from 4 up, are transformed in one kernel, in the GPU's
  local memory (if a segment's values fit in a little under 32 KiB). The others go through
  FFTL's real DCTs (one per size of the batch), which read the segments and write the results
  in place; on CUDA GPUs they need FFTL from the branch `array-hooks` of
  github.com/dbstein/FFTL.jl until it is in a release. The results agree with the CPU's to
  rounding (not bitwise).
- `flags` and `ntasks` don't apply.

Properties: `segments`, `ordering`, `backend`.
"""
struct GPUBatchedDCTPlan{K, T, M, B, E} <: AbstractBatchedDCTPlan{K, T, M}
    segments::Segments
    output_order::Vector{Int}    # the segments by where their outputs start
    extents::Vector{_Extent}
    ordering::Symbol
    backend::B                   # a KernelAbstractions GPU backend
    exec::E                      # device tables and FFTL plans (ext/FastDCTsFFTLExt.jl)
end

# Where an array is: nothing for the CPU, else its KernelAbstractions backend (GPU arrays,
# ext/FastDCTsFFTLExt.jl).
_backend(::AbstractArray) = nothing

# made in ext/FastDCTsFFTLExt.jl for KernelAbstractions GPU backends. (onepass = false: every
# size through FFTL, for comparisons, in benchmark/run.jl and the tests.)
_gpu_batched_plan(backend, ::Type{K}, ::Type{T}, ::Val{M}, s::Segments, ordering::Symbol;
                  onepass::Bool = true) where {K, T, M} =
    throw(ArgumentError("no batched transforms for the backend $backend: GPU backends need FFTL.jl " *
                        "and KernelAbstractions.jl (`using FFTL`, with the GPU's package); " *
                        "for the CPU, leave `backend` out"))

Base.inv(p::GPUBatchedDCTPlan{K, T, M}) where {K, T, M} =
    _gpu_batched_plan(p.backend, _inverse_kind(K), T, Val(M), p.segments, p.ordering)

function Base.show(io::IO, p::GPUBatchedDCTPlan)
    _show_batch(io, p)
    print(io, ", on ", nameof(typeof(p.backend)))
end

################################################################################
# Serialization (see SerializedDCTPlan): the backend is stored as it is, so loading needs the
# GPU's package and FFTL.

struct SerializedGPUBatchedDCTPlan
    kind::Symbol
    T::DataType
    M::Int
    segments::Segments
    ordering::Symbol
    backend::Any
end
SerializedGPUBatchedDCTPlan(p::GPUBatchedDCTPlan{K, T, M}) where {K, T, M} =
    SerializedGPUBatchedDCTPlan(nameof(K), T, M, p.segments, p.ordering, p.backend)

function GPUBatchedDCTPlan(s::SerializedGPUBatchedDCTPlan)
    K = get(_KINDS, s.kind, nothing)
    K === nothing && throw(ArgumentError("unknown transform kind $(repr(s.kind))"))
    return _gpu_batched_plan(s.backend, K, s.T, Val(s.M), s.segments, s.ordering)
end
