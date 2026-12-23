# FastDCTs API redesign: proposal

Status: steps 1 (single-fiber CPU plans), 2 (CPU batches) and 3 (GPU batches; tested on CUDA,
Metal not yet) are implemented; the rest is a proposal.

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
- Julia 1.10 and later: no feature needs a newer one, and the tests pass on 1.10, 1.11, 1.12 and 1.13. FFTW.jl 1.10 needs Julia 1.10.
- Batch names: `Segments` (exported), `BatchedDCTPlan`, `GPUBatchedDCTPlan`.
- GPU plans don't pad their shapes. Every new count of segments of a size compiles FFTL's
  kernels for a new shape (up to about 1 s). JellySim's fiber counts do change during a run,
  but it already limits how often it rebuilds its operators. If it turns out to matter: round
  each class's number of rows up to a few sizes (say powers of 2^(1/4), at most 19% extra
  work), padding with unused rows, so that nearby counts share kernels. (Later: counts are
  rounded up by at most 1/8, and FFTL's kernels serve every count of the same workgroup shape;
  see Ideas for later.)
- `Pkg.test()` stays under a minute; the GPU tests on JLArrays (`"gpu"`) and Aqua.jl's checks
  (`"aqua"`) run on request, and in CI.
- GPUs transform every size with FFTL by default; the one-pass kernel for powers of two is an
  opt-in, `onepass = true` (2026-12-22). FFTL in place came within 1.0–1.6× of the one-pass
  kernel either way on an RTX A6000, an H100 and an RTX PRO 6000 (it stayed faster with few
  segments, 1.1–2.2× at 10², and in `Float64` on the H100; FFTL was faster for wide values, up
  to 2.4×), FFTL runs on every GPU, and its improvements come for free. The first plan was to
  delete the kernel (branch fftl-only). On Metal (Apple M3 Max, Metal.jl 1.13, `Float32`) it
  stayed clearly faster for small batches in several sizes: FFTL took 2.1–3.2× its time with
  10² segments in four sizes and 1.8–2.9× with 10³ (synchronized calls; 2.5–4.2× and 2.8–3.0×
  back to back), about the same from 10⁴ on. (Later runs of the same code, synchronized, varied
  from one process to the next: 1.9–3.3× with 10², 1.4–2.9× with 10³ and 0.7–1.5× with 10⁴
  over all of them; see benchmark/README.md.) FFTL launches a kernel per size, and Metal.jl runs
  a task's launches one after another (one command buffer, a serial compute encoder); the
  one-pass kernel does every size in one launch. So the kernel stays, off by default: on Metal
  and on CUDA it pays for small batches in several sizes. A Metal counterpart of the CUDA
  streams (a command queue per size) was prototyped on the Mac: it brought FFTL to 1.3–1.6× of
  the one-pass kernel for synchronized small calls, but slowed back-to-back calls and needed
  Metal.jl internals (its buffer tracking makes queues wait for each other), so it isn't in the
  package; a concurrent compute encoder would be the natural way, which Metal.jl doesn't
  offer.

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
- The inverse uses FFTW's unnormalized backward FFT with 1/N folded into the twiddles. Measured
  against the previous commit, single thread: inverse transforms 1.2–1.8× faster, forward
  1.0–1.5× (the element width is now a compile-time constant). (Since then the FFTs are real:
  see "Real FFTs" below.)
- Plans save with JLD2 through the extension `FastDCTsJLD2Ext`, as their parameters
  (`FastDCTs.SerializedDCTPlan`); loading makes them again.

## Batches: implemented

```julia
s = Segments(N, value_starts, coefficient_starts; n = N)
p = plan_chebyshev_transform(X, s; ordering, flags, ntasks)    # V = eltype(X); runs where X is
p = plan_chebyshev_transform(V, s; ordering, flags, ntasks, backend)  # V given; backend: nothing (CPU) or a GPU backend
mul!(C, p, X)           # every segment, one call
mul!(X, inv(p), C)      # back
q = plan_ichebyshev_transform(C, s)                            # likewise plan_dct2, plan_dct3
```

- Segment f has `N[f]` values starting at element `value_starts[f]` of the values' vector, and
  `n[f]` coefficients starting at element `coefficient_starts[f]` of the coefficients' vector.
  Each argument is a vector (one entry per segment) or an integer for all. Naming the starts by
  what they hold (values, coefficients) rather than by input and output keeps the inverse plan
  unambiguous: it reads coefficients and writes values with the same `Segments`.
- **Starts count elements of the array they index.** One value occupies
  `sizeof(V) ÷ sizeof(eltype(A))` consecutive elements of an array `A`: one element of
  `XL::Vector{SVector{3,TT}}`, three of JellySim's flat state vector `Vector{TT}`. So JellySim can
  pass `node_off[f] + 1` and `state_off[f] + 1` unchanged, and the same `Segments` works for
  Float32 and every Dual width. The element type may differ between source and destination and
  between calls; each must be made of the plan's float type, in a number of floats dividing M.
- When an array's elements aren't whole values (decoding from the flat state vector), make the
  plan from the type: `plan_ichebyshev_transform(SVector{3,TT}, s)`.
- Segments may sit anywhere, in any order, with gaps; inputs may overlap (two segments may read
  the same values). Every call checks, in one pass each: element types, that both arrays are
  contiguous (stride 1), that they don't share memory (`Base.mightalias`), that every segment is
  in bounds, and that no two outputs overlap (the plan keeps the segments sorted by output
  start).
- The batched plan, `BatchedDCTPlan{K,T,M,P}`, is not an `AbstractFFTs.Plan`: its input and
  output lengths depend on the arrays' element types, so it has no `size`, `*` or `\`. `inv`
  makes the inverse plan anew (it allocates), so keep it.
- Saved with JLD2 like single plans (`SerializedBatchedDCTPlan`, holding the `Segments`).

JellySim example (positions; tension is the same with `V = TT` and its own starts):

```julia
s = Segments(Nnodal, node_off[1:end-1] .+ 1, state_off .+ 1; n = NcoeffV)
encode = plan_chebyshev_transform(X, s)     # X: nodal Vector{SVector{3,TT}}
mul!(u, encode, X)                          # position coefficients into the state vector
mul!(X, inv(encode), u)                     # decode
```

**CPU execution.**
- Segments with the same `(N, n)` share one single-fiber plan, and each segment runs the same
  load → FFT → unload as a single plan, through pointers into the arrays, so results are
  bitwise identical to single plans (tested).
- One task: 1.03–1.25× faster than a loop of single-plan `mul!` calls on views (1000 segments,
  N = 32–256), since it skips the per-call checks and Bumper setup. Allocates nothing.
- Tasks: `ntasks` (default `Threads.nthreads()`), the calling task included. The segments are
  ordered by input position and split into about 4 pieces of equal work per task; the tasks
  take pieces from an atomic counter. The scratch matrices of all tasks come from the caller's
  Bumper buffer, so spawned tasks don't each create one.
- Batches below about 70 µs of single-thread work run in one task: spawning and waiting costs
  about 25 µs a call here, and past the cutoff more tasks always beat fewer.

Measured on this workstation (Xeon Gold 6244, 2 × 8 cores, fresh process with 8 threads,
back-to-back calls for 1 s; speedup over one task):

| batch (N ∈ 32–256, mixed) | 2 tasks | 4 tasks | 8 tasks |
|---|---|---|---|
| 1000 × `SVector{3,Float64}` (1.3 ms on one task) | 1.7 | 1.9–2.8 | 4.7–5.0 |
| 1000 × `SVector{3,Dual{4}}` (7.1 ms) | 1.7–1.8 | 3.1–3.2 | 6.0 |
| 100 × `SVector{3,Float64}` (130 µs) | 1.3–1.5 | 2.1–2.4 | 3.0–3.4 |

The ranges span Julia's default (idle threads sleep) and spinning idle threads
(`JULIA_THREAD_SLEEP_THRESHOLD=infinite`). Benchmarks here are sensitive to the CPU's power
management: idle cores sit at 1.2 GHz (powersave governor) and take milliseconds to speed up,
so a task woken on an idle core runs up to 3× slower at first. Two consequences:
- Static splitting (one equal piece per task) scaled erratically (4 tasks slower than 2), as the
  slowest core decided. Pieces taken dynamically fixed that: with sleeping threads, 4 tasks
  went from 1.1× to 1.9–2.0× and 8 tasks with Duals from 3.1× to 5.8×. Ordering segments by
  position rather than by size added about 10%.
- Short benchmarks with idle gaps understate the speedup a busy simulation would see.

**GPU execution** (implemented: extension `FastDCTsFFTLExt`, loaded with FFTL,
KernelAbstractions and GPUArraysCore; the GPU packages load the last two). A plan made from a
GPU array, or with `backend` a KernelAbstractions GPU backend, is a `GPUBatchedDCTPlan`; a call:

1. One gather kernel for all classes: copies each segment into its class's (M·S) × N matrix in
   a scratch buffer (the segment index next to the component index, the layout in which FFTL is
   fastest). Inverse kinds scale the coefficients here (with the ordering's signs) and write
   zeros for the missing modes.
2. One FFTL DCT per class (`REDFT10` forward, `REDFT01` inverse) along dimension 2, into a
   second scratch buffer (FFTL documents only out-of-place calls).
3. One scatter kernel for all classes: writes the first `n` modes (forward, scaled) or the
   values (inverse) to the destination.

The kernels find each item's class by a short search over the class table, and use 32-bit
indices when everything fits (64-bit otherwise, tested by building a plan's tables in Int64).
Calls are asynchronous on the task's stream; one plan must not run on two streams at once.
`mul!` checks the same things as on the CPU, plus that both arrays are GPU vectors on the
plan's backend. A CPU plan given GPU arrays not in CPU memory throws, pointing to the GPU form.

Measured on an RTX A6000 (µs per call, 1000 segments, values → coefficients; the GPU column is
device time; queueing a call costs the CPU 10–35 µs):

| values | N | CPU, 1 task | GPU | of which gather + scatter |
|---|---|---|---|---|
| `SVector{3,Float64}` | 32, 64, 128, 256 (250 each) | 1377 | 74 | 14 |
| `SVector{3,Float64}` | 64 | 520 | 27 | 10 |
| `SVector{3,Dual{4}}` (Float64) | 32, 64, 128, 256 | 7378 | 232 | 91 |
| `SVector{3,Float32}` | 32, 64, 128, 256 | 1187 | 28 | 13 |
| `SVector{3,Dual{4}}` (Float32) | 32, 64, 128, 256 | 5476 | 85 | 54 |

That is 19–90× one CPU thread; against 8 threads (taking them as 4.7–6× one thread, as measured
in fresh processes), roughly 3–14×. The gather and scatter kernels run at 580–940 GB/s, about the
card's bandwidth (768 GB/s). Below about 50 segments of N = 64 the CPU is faster: 10 segments
take 5 µs on the CPU and 13 µs on the GPU.

**Compilation.** FFTL compiles its kernels for each shape (M·S) × N it transforms: 0.3–1 s per
new shape, most of it on the first call (CUDA and JLArrays alike). Before that, FFTL's first
plan and first transform in a session take about 20 s together, and the extension's own code
about 5 s more. So a plan pays up to about 1 s per class the first time, and plans for batches
whose numbers of segments per size keep changing pay it again for each new count.

The results agree with the CPU's to rounding (relative 4e-16 in Float64, 1.2e-7 in Float32
over all kinds, orderings and element types tested), not bitwise: the GPU uses FFTL's real
DCTs, the CPU its complex-FFT algorithm.

**Tests.** `test/gpu_batch_tests.jl` compares GPU plans with CPU plans for an array type.
`Pkg.test(; test_args = ["gpu"])` adds a lean set on JLArrays (GPU arrays in CPU memory, run
through the same kernels and FFTL code) to the CPU tests: one value type on a few shapes, about
45 s, nearly all of it compiling. Plain `Pkg.test()` leaves it out, to stay under a minute (the
CPU tests take about 45 s); CI runs it. `test/cuda` and `test/metal` are environments whose
`runtests.jl` run the thorough set on a real GPU (Metal in Float32 only).

## Dependencies

| | before step 1 | now |
|---|---|---|
| hard | FFTW, Bumper, UnsafeArrays, LinearAlgebra, ForwardDiff, StaticArrays, JLD2 | FFTW, AbstractFFTs, Bumper, UnsafeArrays, LinearAlgebra |
| extension | none | JLD2; FFTL with KernelAbstractions and GPUArraysCore (GPU) |
| test only | | StaticArrays, ForwardDiff, JLD2, FFTL, JLArrays; CUDA or Metal in test/cuda, test/metal |

GPUArraysCore stayed out of the hard dependencies: a CPU plan recognizes GPU arrays by their
pointer type (not a `Ptr`) and throws a clear error.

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

1. **JellySim's Fourier (RFFT) plans.** Recommendation: leave them out. They serve a periodic
   representation that only JellySim's own tests use, and share only infrastructure (element
   types, caches, aligned scratch, batches) with the Chebyshev code. If they come in later,
   the package name `FastDCTs` becomes too narrow.
2. **FFTL's first plan and transform take about 20 s** in a fresh session (compiling). Its
   precompile workload covers only its CPU plans; one for its GPU code would remove most of
   this. One to raise with FFTL.

## Real FFTs

The transforms first ran a complex FFT of length N on real data, the M transforms of a value
interleaved (an M×N complex matrix, the FFT along its rows). They now run FFTW's
real-to-complex FFT (forward kinds) and its complex-to-real inverse (inverse kinds), with each
transform contiguous: an N×M real and an (N÷2+1)×M complex scratch matrix. The forward unload
takes the modes past N÷2 from the conjugates of the frequencies below, and the inverse load
writes only the first N÷2+1 of its conjugate-symmetric sequence.

- Columns are padded to an odd number of 64-byte cache lines. With N = 1024 the columns of
  the real matrix were exactly 8 KiB apart, all in the same few cache sets: the forward load of
  15 columns took 7× as long, and FFTW's FFT and the unload over twice as long.
- The FFTs skip FFTW.jl's argument checks (`FFTW.unsafe_execute!`, 5–10 ns a call): the scratch
  matrices have the plan's sizes, strides and alignment by construction.
- For values of several floats the forward unload takes the modes in pairs (k, N − k), which
  share a frequency.
- The forward load and the inverse unload run along the values two at a time. Along every
  other value, LLVM vectorized them with AVX-512 gathers and scatters when the values are
  behind a raw pointer (batches), 7× slower than scalar code. Batches also view each segment
  as single vectors are viewed, with the width M in the type (`_segment`): with M a run-time
  size, the loads still got gathers.
- Measured against the complex version on a Xeon Gold 6244, one thread, time per transform:
  1.3–2.6× faster from N = 256 up for every value type and both directions, and wide values
  now cost the same per transform as `Float64` there (they were up to 1.4× slower). From N = 8
  to 128 1.0–2.2× faster, a few within 3% either way. Slower: the forward transform of a
  single `Float64` vector at N ≤ 32 (0.85–0.94×, up to 9 ns: FFTW's real-FFT kernels are not
  vectorized at these sizes, its complex ones are), and `SVector{3, Float32}` forward at
  N = 128 with FFTW's default plans (0.88×; with `MEASURE`, FFTW's real FFT of three Float64
  columns at N = 128 is 1.3× faster than the complex one). Batches of 10⁴ fibers of
  `SVector{3, Float64}` or `SVector{3, Dual{4}}` with N from 32 to 256: 1.2–1.25× faster on 1
  and 8 tasks (they also move every value to and from memory, which didn't change).
- `flags = FFTW.MEASURE` makes the transforms up to 1.5× faster again from N = 128 up (FFTW's
  estimated plans are poor at some sizes), for tens to hundreds of milliseconds of planning per
  size and element width. It is the default (the user's decision, 2026-12-21);
  `flags = FFTW.ESTIMATE` gives instant planning and the same plan, so the same rounding, in
  every run, which the docstrings and the README point out. The default `Pkg.test()` takes
  51 s of tests with it (44 s before the real FFTs and `MEASURE`).

## Ideas for later

- **Faster GPU batches.** For 10⁵ fibers of `SVector{3, T}` (N from 32 to 256), the time of a
  call, its parts, and cuFFT's real FFT of the same matrices for reference, with the tiled
  gather and scatter (before tiling in parentheses):

  | | H100, Float32 | H100, Float64 | RTX PRO 6000, Float32 | RTX PRO 6000, Float64 |
  |---|---|---|---|---|
  | call | 0.61 ms (0.77) | 1.03 ms (1.11) | 1.04 ms (1.21) | 2.30 ms (2.32) |
  | gather + scatter | 0.44 ms (0.60) | 0.69 ms (0.77) | 0.64 ms (0.85) | 1.15 ms (1.17) |
  | FFTL's DCTs | 0.17 ms | 0.34 ms | 0.37–0.40 ms | 1.15 ms |
  | cuFFT's rfft | 0.16 ms | 0.31 ms | 0.17–0.20 ms | 1.5 ms |
  | plain copy | 1.8–2.1 TB/s | | 1.2–1.3 TB/s | |

  - Gather and scatter are transposes, now tiled through local memory, with unrolled
    loads-then-stores and Int32 index arithmetic. In Float64 they move data at 90% of the
    copy speed of a kernel on the H100 (80% on the RTX PRO 6000); in Float32 at 70%, where
    the work per float still counts. On an RTX A6000 they run at copy speed in both.
    On the H100 in Float32, tiling alone was no faster (0.60 → 0.67 ms); loads issued all
    before the stores brought 0.53 ms, and Int32 instead of Int64 index arithmetic (64-bit
    integer division is slow on GPUs) 0.44 ms.
  - They still take 60–70% of a call on the H100. Reading the fibers in place inside the DCT
    (no gather and scatter at all) would take most of that away, but needs DCT kernels of our
    own or FFTL's support for a gathered input.
  - FFTL's DCTs match cuFFT's rfft on the H100 but take about twice as long on the RTX PRO
    6000 in Float32. FFTL's rules are tuned on an M1 Max; one to raise with FFTL.
  - In Float64 the RTX PRO 6000 is slow with cuFFT too (5× the H100): its FP64 throughput.
  - The H100 has 1.6× the memory bandwidth, so it stays ahead on large batches. At 10⁴ fibers
    the RTX PRO 6000's 128 MB L2 cache holds the whole batch, and it is faster in Float32.

- **The one-pass kernel's index arithmetic (2026-12-22).** About 70% of its instructions were
  integer index arithmetic, with no divisions left in the loops. What helped:
  - LLVM's bit-reverse intrinsic: one instruction (`Base.bitreverse` is written in shifts and
    masks, about 15);
  - shift amounts masked to below the bit width (Julia's shifts handle every amount, with
    selects the GPU executes);
  - local-memory indices widened to `Int` before the planes' constant offsets are added, so
    that the offsets fold into the accesses;
  - the store taking its floats as `item ⊻ 1`: otherwise the compiler keeps the load's index
    arithmetic in registers through every phase (75–90 registers for `Dual` values).

  Registers per thread: Float32 48 → 40, `Dual{4, Float32}` 80 → 48, `Dual{4, Float64}`
  128 → 80; 20–25% fewer instructions. At 10⁵ fibers (N from 32 to 256), forward/inverse:
  Float32 1.17–1.19× faster on an RTX A6000, 1.10× on an H100, 1.12× on an RTX PRO 6000;
  `Dual{4, Float32}` 1.16–1.24×, 1.39–1.48×, 1.15–1.20×; `Dual{4, Float64}` 1.27–1.31× on the
  H100 (on the others, Float64 arithmetic is the limit). Stepping each index from one float
  to the next, instead of splitting it again, took as many instructions and more registers.
- **Room left in the one-pass kernel.** For 10⁵ fibers (powers of two from 32 to 256) it is
  1.3–2.5× faster than the same batches through FFTL (gather, FFTL's DCTs, scatter), but
  FFTL's DCTs alone, on matrices already in their layout, are 1.1–2.3× faster than it (most in
  Float32: 221 µs against 512 µs on an H100). It is bound by instruction issue: mostly the
  layout's address arithmetic (the swizzle, Makhoul's order) and local-memory traffic.
- **FFTL reading and writing the segments in place (2026-12-22).** For every size we use
  (powers of two and 48, 96, 160, 224 among them) FFTL's DCT-II and DCT-III already run in one
  kernel: Makhoul's permutation, the complex FFT of N/2 and the post-processing. The only other
  passes through memory were our gather and scatter. FFTL's kernels index their arrays
  linearly, so arrays whose `getindex`/`setindex!` map an index to a segment's float (with the
  scaling, signs, zeros and truncation) replace both (`_SegmentArray`). FFTL's KernelAbstractions
  path (Metal, JLArrays) takes them as they are; its CUDA path compiles each pass for the
  plan's CuArrays, and our fork's branch `array-hooks` (github.com/dbstein/FFTL.jl) compiles it
  for other argument types on their first call. At 10⁵ fibers, values to coefficients, the old
  path (gather, DCTs, scatter) against the new:
  - other sizes (48 to 224), `SVector{3, T}`: Float32 1.98 → 0.61 ms on an RTX A6000, 805 →
    399 µs on an H100, 982 → 325 µs on an RTX PRO 6000; Float64 1.31 → 0.63 ms on the H100;
    `Dual{4, Float32}` 3.71 → 1.15 ms and `Dual{4, Float64}` 5.73 → 2.32 ms on the H100.
  - powers of two, against the one-pass kernel. The prototype seemed faster for large batches
    (Float32 508 → 369 µs on the H100), but the plans' times included range checks of every
    segment on the CPU, about 190 µs per call at 10⁵ segments (CPU batches too). Each plan now
    keeps the furthest extents of its segments (`_Extent`), so a call checks in constant time.
    After that, at 10⁵ fibers, one pass against FFTL in place: Float32 572 / 640 µs on the A6000,
    360 / 391 µs on the H100, 410 / 402 µs on the RTX PRO 6000; Float64 3.36 / 3.06 ms, 551 /
    768 µs, 1.32 / 1.28 ms; `Dual{4, Float64}` 15.4 / 14.0 ms, 2.32 / 2.18 ms, 5.68 / 5.08 ms.
    For small batches the one-pass kernel wins (Float32 on the A6000: 22 against 38 µs for 10³
    fibers), where FFTL's one launch per size costs the CPU about 4 µs each and its workgroups
    are small. So powers of two stay in the one-pass kernel for now.
  - the layout of FFTL's arrays: plain (N × M·S, along dimension 1) or strided (M × N × S,
    along dimension 2, as the segments keep their floats); strided from M = 4 floats per value
    on (numbers in `_strided`).
  - segment counts rounded up to a multiple of the largest power of two ≤ S/8: FFTL compiles per
    array size and takes a workgroup's lines as a divisor of their number. Float64 on the A6000,
    plain layout: 4.24 → 3.01 ms (powers of two), 5.22 → 4.23 ms (other sizes); elsewhere within
    ±5%.
  - up to 1.7× slower than FFTL's DCTs of plain arrays of the same sizes (Float32 on the
    H100: 391 against 228 µs; 1.0–1.3× on the A6000 and the RTX PRO 6000). Profiling on the H100
    (one class, N = 96, 24 000 segments) put it on looking up a segment's start for every
    element, which each load had to wait for, not on the layout or on workgroup size (grouping
    several segments per workgroup gained nothing in Float32). Our fork's branch now lets FFTL
    ask an array for a batch item's start once (`FFTL.itembase`, `loaditem`, `storeitem!`,
    commit 1e4f9cf), serves every number of batch items with one compiled kernel (0ee2790), and
    launches other argument types through a prebuilt parameter block (eb517a1).
  - the classes side by side (CUDA, ext/FastDCTsCUDAExt.jl): with few segments each class is a
    few small kernels, and one after another they left the GPU idle. Each FFTL class now runs on
    a stream of the plan's own, waiting for the task stream's earlier work, and the task's stream
    waits for them. FFTL needs no change: it launches on the task-local stream of the moment.
    On the A6000, synchronized, `SVector{3, T}` with sizes 48–224 (and the same with powers of
    two 32–256 added, which go through the one-pass kernel alongside): 10² fibers 1.1–1.2×
    (Float32), 1.6–2.1× (Float64), 1.5–1.9× (`Dual{4, Float64}`); 10³ 1.1–1.3×, 1.4–1.6×,
    1.2×; 10⁴ 1.25–1.4×, 1.15–1.2×, 1.03–1.06×; 10⁵ 1.0–1.07×. Never slower; results bitwise
    the same. The H100 and the RTX PRO 6000 gain alike: over all three GPUs, 1.1–2.1× at 10²
    fibers, 1.1–1.65× at 10³, 1.0–1.6× at 10⁴, 1.0–1.17× at 10⁵. Queueing a call costs the CPU
    about 2 µs more per class (A6000, 4 sizes: 12 → 19 µs; 8 sizes: 16 → 24 µs), but calls
    queued back to back still finish 1.2–1.3× (`Float32`) and 1.15–2.5× (`Float64`) sooner, for
    10² to 10⁴ fibers.
  - powers of two again, after the item hooks and the streams: FFTL in place against the
    one-pass kernel (time through FFTL / one pass; synchronized; sizes 32–256; forward and
    inverse). Neither wins everywhere:
    - 10² fibers: 1.1–2.2 on all three GPUs, for every value type (the one pass faster).
    - 10³: 1.7–2.0 in `Float32`; in `Float64` 1.8–2.0 on the H100, 1.3–1.5 on the RTX PRO
      6000, even on the A6000; with Duals 0.7–1.0 (FFTL faster), except `Dual{4, Float32}`
      on the RTX PRO 6000 (1.4).
    - 10⁴–10⁵: `Float32` 0.92–1.5; `Float64` 1.3–1.6 on the H100, 0.6–0.9 on the A6000 and
      the RTX PRO 6000 (FFTL's inverses fastest); Duals 0.41–0.95, most on the H100 with
      `Dual{4, Float32}` at 10⁵ fibers (2.29 ms one pass, 0.94 ms through FFTL).

## Implementation order

1. Single-fiber CPU plans: kind types, one plan type with `n ≤ N`, generic `V`, `bfft`, internal
   caches, AbstractFFTs interface, JLD2 as an extension. Done.
2. CPU batches: `Segments`, classes, tasks taking pieces dynamically, JLD2. Done.
3. GPU batches, as an extension: FFTL reading and writing the segments in place for every
   size, and the one-pass kernel for powers of two as an opt-in. Done; tested on CUDA,
   JLArrays and Metal (test/metal).
4. Documentation, CI (Julia 1.10, the minimum, and the latest release). CI (GitHub Actions,
   with the GPU tests on JLArrays and Aqua) done; repository github.com/dbstein/FastDCTs.jl.
5. JellySim switch-over.
