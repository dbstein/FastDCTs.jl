# FastDCTs API redesign: proposal

Status: step 1 (single-fiber CPU plans) is implemented; the rest is a proposal. Names marked
*(name?)* are open.

## Decisions already made

- Design for GPUs now. FFTW stays the default (CPU) backend; FFTL.jl is the GPU backend.
- Names: `plan_chebyshev_transform` / `plan_ichebyshev_transform`; the orthonormal DCTs stay, as
  `plan_dct2` / `plan_dct3`.
- Plans keep JLD2 serialization: JellySim saves whole states (e.g. `@save … FibManager`), and the
  fiber manager holds plans.
- Metal is tested later, on a Mac.
- Both node orderings: `:increasing` (JellySim's, the default) and `:decreasing` (the textbook cos((2j−1)π/2N)).
- Batches: each fiber's values sit contiguously in one long vector (`XL::Vector{SVector{3,T}}`,
  fiber f = `XL[a_f:b_f]`). All fibers are handed over in one call. There are usually several
  sizes N, grouped so there aren't too many.
- `T` is a float or a ForwardDiff `Dual` over floats.

## What the measurements imply

- GPU: one fiber per call is hopeless (37 µs for one fiber vs 18 µs for 1000 at N = 64).
  Batching is the whole point.
- GPU: gathering fibers from arbitrary offsets costs 3–8 µs (about one kernel launch). In Float64
  the gather pays for itself, because FFTL is 2–3.5× faster when the fiber index sits next to the
  component index than in the natural layout.
- CPU: one batched FFTW call is only 1.0–1.24× faster than per-fiber calls; the load/unload steps
  are half to two thirds of the time. The CPU gain comes from threads across fibers.
- KernelAbstractions takes 1.5–1.9 s to load (FFTW: 0.17 s), so it can't be a hard dependency.

## Concepts

- **Value type `V`**: what one node holds. `Float64`, `SVector{3,Float32}`, `Dual{Tag,Float64,4}`,
  `SVector{3,Dual{...}}`, `ComplexF64`, …: any bits type made only of one float type `T` (Float32
  or Float64) with no padding. The transform acts on every float field independently, which is
  correct because it is linear with real coefficients. Found by walking `fieldtypes`, so the
  package no longer depends on ForwardDiff or StaticArrays.
- **Kinds** become types (the plan's first type parameter), not symbols:
  `ValuesToCoefficients`, `CoefficientsToValues` (Chebyshev, first-kind nodes, with an ordering),
  and the orthonormal `DCT2`, `DCT3`.
- **Sizes**: `N` values, `n` coefficients, `1 ≤ n ≤ N`. Truncation (`n < N`) is a field of the one
  plan type, replacing the four separate rectangular types.

## Single fiber (CPU): implemented

```julia
p = plan_chebyshev_transform(x; n = length(x), ordering = :increasing)  # values → coefficients
c = p * x               # allocates; length n
mul!(c, p, x)           # no allocations
q = inv(p)              # coefficients → values; modes n+1:N are taken as zero
mul!(x, q, c)
p \ c                   # inv(p) * c

p = plan_chebyshev_transform(V, N; n, ordering)                # from a type, when no array is at hand
q = plan_ichebyshev_transform(c; N = length(c), ordering)      # inverse directly
p = plan_dct2(x); q = plan_dct3(x)                             # orthonormal; n == N only
```

- One plan type, `DCTPlan{K, T, M, P} <: AbstractFFTs.Plan{T}`: kind `K`, float type `T`, `M`
  floats per element, FFTW plan type `P`. It depends only on `T` and `M`, so one plan serves
  Duals of any tag. Immutable, and safe to share between threads (scratch comes from Bumper
  per call, as before).
- `x` and `c` may be any `AbstractVector` whose elements match, including views, reversed views
  and ranges; `y` may be `x`.
- The FFTW plans and twiddles are cached inside the package (`LazyCache`, kept internal for its
  lock-free reads), so making a plan is two lookups and allocates nothing. The `getPlanned*`
  functions and the public caches are gone.
- `flags` and `num_threads` (FFTW's own threads) stay as keywords.
- The inverse uses FFTW's unnormalized `bfft` with 1/N folded into the twiddles. Measured against
  the previous commit, single thread: inverse transforms 1.2–1.8× faster, forward 1.0–1.5×
  (the element width is now a compile-time constant).
- Plans save with JLD2 through the extension `FastDCTsJLD2Ext`, as their parameters
  (`FastDCTs.SerializedDCTPlan`); loading makes them again.

## Batches (CPU and GPU)

```julia
fibers = Segments(N_in, first_in, first_out; n_out = N_in)     # (name?)
p = plan_chebyshev_transform(X, fibers; ordering)              # device and V come from X
mul!(C, p, X)           # every fiber, one call
mul!(X, inv(p), C)      # back
```

- Per fiber f: `N_in[f]` values start at element `first_in[f]` of the source and `n_out[f]`
  results start at element `first_out[f]` of the destination. Each argument is a vector (one
  entry per fiber) or a single integer for all fibers.
- **Offsets count elements of the array they index.** One value occupies
  `sizeof(V) ÷ sizeof(eltype(A))` consecutive elements of an array `A`: one element of
  `XL::Vector{SVector{3,TT}}`, three of JellySim's flat state vector `Vector{TT}`. So JellySim can
  pass `node_off[f] + 1` and `state_off[f] + 1` unchanged, and the same `Segments` works for
  Float32 and every Dual width.
- When the source's element type isn't the value type (e.g. decoding from the flat state vector),
  pass `value_type = SVector{3,TT}`.
- Fibers with the same `(N_in, n_out)` form one class. Classes are grouped internally; fibers
  don't need to be sorted or contiguous.
- Source and destination must not overlap.

JellySim example (positions; tension is the same with `V = TT` and its own offsets):

```julia
fibers = Segments(Nnodal, node_off[1:end-1] .+ 1, state_off .+ 1; n_out = NcoeffV)
encode = plan_chebyshev_transform(X, fibers)      # X: nodal Vector{SVector{3,TT}}, CPU or GPU
mul!(u, encode, X)                                # position coefficients into the state vector
mul!(X, inv(encode), u)                           # decode
```

**CPU execution.** Each class uses one shared single-fiber plan. Fibers are split across
`ntasks` tasks (keyword; default `Threads.nthreads()`; `ntasks = 1` allocates nothing).

**GPU execution** (extension `FastDCTsFFTLExt`, loaded by `using FFTL`):

1. One gather kernel for all classes: copies each fiber into its class's FFT buffer, laid out with
   the fiber index next to the component index, applying the ordering's signs and the scaling.
2. One FFTL DCT per class (`REDFT10` forward, `REDFT01` inverse), batched over the class.
3. One scatter kernel for all classes: writes the first `n` modes (forward) or the values
   (inverse, with the missing modes treated as zero) to the destination.

That is 2 + (number of classes) launches per call. The first version may use three launches per
class and fuse later. GPU plans own their device buffers and the offset tables, so a plan built
for one fiber layout is rebuilt if the layout changes. Calls are asynchronous on the task's
stream, and one plan must not run on two streams at once.

The CPU keeps today's complex-FFT algorithm and the GPU uses FFTL's real DCT; the tests compare
both against the dense reference and each other.

## Dependencies

| | before step 1 | after step 1 | planned |
|---|---|---|---|
| hard | FFTW, Bumper, UnsafeArrays, LinearAlgebra, ForwardDiff, StaticArrays, JLD2 | FFTW, AbstractFFTs, Bumper, UnsafeArrays, LinearAlgebra | + GPUArraysCore (a clear error for GPU arrays when FFTL isn't loaded) |
| extension | none | JLD2 | + FFTL with KernelAbstractions (GPU) |
| test only | | StaticArrays, ForwardDiff, JLD2 | + CUDA (when a GPU is present) |

- `LazyCache` stays, internal: its lock-free reads keep making plans cheap inside threaded loops.
  JellySim keeps its own copy for its other caches.

## JellySim switch-over (later, on a branch there)

- `src/math/chebyshev.jl`: `Values2Coefficients!`/`Coefficients2Values!` no longer choose between
  square and rectangular plans. JellySim keeps the plans in its own cache.
- `src/managers/fiber_manager.jl`: `_warm_plan_pair` builds and stores plans.
- `src/math/fast_chebyshev_evaluator.jl`: a `:decreasing` plan replaces the inverse plus `reverse!(F.u)`.
- `DeviceFiberManager`: the fused dense encode/decode maps could become batched GPU plans built from
  `node_off`/`state_off`. Worth measuring on JellySim's real sizes first.
- JellySim gets the rectangular-view bug fix for free.
- **Old saved states.** They contain JellySim's own `SerializedPlannedDCT`, `SerializedPlannedIDCT`
  (and rectangular) types. JellySim keeps those type definitions with `JLD2.rconvert` methods that
  make the new plans, or the states won't load.

## Small N on the CPU

Measured, values → coefficients with `n = N`, single thread. Ratios are FFT time ÷ dense time.

- A dense product using the matrix's even/odd symmetry (`W[k, N+1-i] = (-1)^k W[k, i]`, half the
  multiply-adds) with N a runtime value is 1.2–3.5× faster than the FFT up to:
  - N ≈ 12 for Float64 (barely);
  - N ≈ 16–24 for `SVector{3,Float64}`;
  - N = 32 for `SVector{3,Dual}`.
- Fully unrolled static matrices (StaticArrays, also using the symmetry, N a type parameter)
  cost 3–20 ns for N ≤ 8: 5–10× faster than the FFT, 2–5× faster than the runtime loop. Each
  (element type, N) compiles in 30–400 ms. Beyond N ≈ 8, StaticArrays' kernel choice makes it
  erratic for wide elements (Dual{4}).

Both have API consequences:
- The runtime loop fits inside `DCTPlan` (chosen automatically below a cutoff, with an override).
- The unrolled version needs N in the plan's type, e.g. `plan_chebyshev_transform(V, Val(8))`,
  stored in concretely typed fields to pay off.

Decision: no small-N path in the single-fiber plans for now. JellySim uses N ≈ 32–256, where
the FFT wins except for wide Duals at N = 32 (1.1–1.6×). A planned panelized version would use
many panels of k ≈ 6–12 coefficients; it may be optimized inside JellySim. If it comes here, it
belongs in the batched plans: a class of same-size panels can use an unrolled kernel with
`Val(k)`, and the one dynamic dispatch per class and call is shared by all its panels, so N
never has to appear in a user-facing type. On a GPU, such a class is a tiny dense product over
many panels.

## Open questions

1. **Package scope and name**: whether JellySim's Fourier (RFFT) plans join.
2. **Julia 1.10 (LTS) support**, or 1.11+ only. Nothing in step 1 needs 1.11.

## Implementation order

1. Single-fiber CPU plans: kind types, one plan type with `n ≤ N`, generic `V`, `bfft`, internal
   caches, AbstractFFTs interface, JLD2 as an extension. Done.
2. CPU batches: `Segments`, classes, tasks.
3. GPU extension: gather/scatter kernels and FFTL. Tested against the CPU results on CUDA here.
4. Documentation, CI, Julia version range.
5. JellySim switch-over.
