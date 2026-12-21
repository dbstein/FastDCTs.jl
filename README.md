# FastDCTs.jl

Fast discrete cosine transforms and Chebyshev transforms, built on FFTW (and on GPUs, FFTL),
for vectors whose elements are floats or bits types made of floats: `SVector`s, ForwardDiff
`Dual`s (so the transforms are differentiable), complex numbers, your own structs. Planned
once, then applied without allocating, from any number of threads.

- `plan_chebyshev_transform`: values at the `N` first-kind Chebyshev points
  `cos((2j-1)π/2N)` → the first `n ≤ N` Chebyshev coefficients
- `plan_ichebyshev_transform`: `n` coefficients (the rest taken as zero) → values at the
  `N` points
- `plan_dct2`, `plan_dct3`: the orthonormal DCT-II and DCT-III (as `FFTW.dct`, `FFTW.idct`)
- `chebyshev_points`: the points, in either order (`ordering = :increasing`, the default,
  or `:decreasing`, the usual one)

```julia
using FastDCTs, LinearAlgebra
x = chebyshev_points(16)                     # increasing
f = exp.(x)
p = plan_chebyshev_transform(f)              # or plan_chebyshev_transform(Float64, 16)
c = p * f                                    # f ≈ Σ c[k+1] Tₖ(x)
mul!(c, p, f)                                # without allocating
p \ c ≈ f                                    # inv(p) is the inverse plan

q = plan_chebyshev_transform(Float64, 16; n = 10, ordering = :decreasing)
q * reverse(f) ≈ c[1:10]                     # true
```

Plans are `AbstractFFTs.Plan`s. A plan depends only on the float type and the number of
floats in an element, so one plan serves `SVector{5, Float64}` and `ForwardDiff.Dual`s of
any tag with 4 partials. Making a plan is cheap once an FFTW plan with the same float type,
element width, `N`, `flags` and `num_threads` exists (they are cached), but keep plans rather
than making them in hot loops.

## Batches

Many segments of long vectors, each transformed on its own, in one call, shared among tasks:

```julia
using FastDCTs, LinearAlgebra, StaticArrays
N = [64, 128, 64]                                  # values per segment
X = rand(SVector{3, Float64}, sum(N))              # the segments' values, one after the other
s = Segments(N, [1, 65, 193], [1, 200, 600]; n = [60, 120, 60])
p = plan_chebyshev_transform(X, s)                 # values → coefficients
u = zeros(1000)                                    # coefficients, 3 floats each, with gaps
mul!(u, p, X)                                      # u[1:180]: the 60 coefficients of segment 1, …
mul!(X, inv(p), u)                                 # back (the dropped coefficients as zero)
```

- Segment `f` has `N[f]` values starting at element `value_starts[f]` of the values' vector,
  and `n[f] ≤ N[f]` coefficients starting at element `coefficient_starts[f]` of the
  coefficients' vector. Starts count elements of the vector they index into, which may hold
  whole values (`Vector{SVector{3, Float64}}`) or parts of them (`Vector{Float64}`).
- The segments may sit in any order, with gaps; the outputs must not overlap, and the source
  and destination must be contiguous vectors that don't share memory (all checked).
- `ntasks` (default `Threads.nthreads()`) tasks share the work; batches that would take less
  than about 70 µs run in the calling task, without allocating.

### On GPUs

Load [FFTL.jl](https://github.com/JuliaMath/FFTL.jl) and the GPU's package, and make the plan
from a GPU array (or give `backend`, a KernelAbstractions backend, with a value type):

```julia
using CUDA, FFTL                                   # or Metal, AMDGPU, oneAPI
Xd, ud = CuArray(X), CUDA.zeros(1000)
p = plan_chebyshev_transform(Xd, s)                # a GPUBatchedDCTPlan
mul!(ud, p, Xd)                                    # queued on the task's stream
```

- The results agree with the CPU's to rounding. Calls are asynchronous, and a plan holds
  scratch memory on the device: don't run one plan from two tasks at once.
- Each call launches a kernel that gathers the segments, one FFTL DCT per size (N, n) and a
  kernel that scatters the results; see [Benchmarks](#benchmarks) for timings. Queueing a
  call costs the CPU 10–35 µs, so small batches (below about 50 segments) are faster on the
  CPU.
- FFTL compiles kernels for each shape it transforms: the first GPU plan and call in a
  session take about 25 s, and each new combination of a size (N, n) and its number of
  segments 0.3–1 s, mostly on its first call. Plans for a batch whose numbers of segments
  keep changing pay this again for each new combination.

## Saving

Loading JLD2 enables saving plans, batched or not (for example inside a saved simulation
state): a plan is stored as its parameters and made again on loading. A GPU plan stores its
backend, so loading it needs the GPU's package and FFTL.

## Benchmarks

Median times of values → coefficients (`n = N`, default plans), with Julia 1.12.6. CPU times
are on an Intel Xeon 6960P. To reproduce, from the package directory:

```
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark -t <cores> benchmark/run.jl
```

**One vector, one thread.** FFTW's own DCT-II (`REDFT10`) of the same `Float64` vector is
shown for comparison; it is the bare transform, without the scaling to Chebyshev coefficients.
A value of m floats is m transforms (a `Dual{4}` is 5 floats: the value and 4 partials), and
its time per transform is in parentheses.

| N | FFTW's DCT-II, `Float64` | `Float64` | `SVector{3, Float64}`, 3 transforms | `SVector{3, Dual{4, Float64}}`, 15 transforms |
|---:|---:|---:|---:|---:|
| 16 | 85.0 ns | 47.0 ns | 83.5 ns (27.8 ns/transform) | 443 ns (29.5 ns/transform) |
| 32 | 111 ns | 66.2 ns | 157 ns (52.3 ns/transform) | 814 ns (54.3 ns/transform) |
| 64 | 242 ns | 190 ns | 315 ns (105 ns/transform) | 1.74 µs (116 ns/transform) |
| 128 | 472 ns | 397 ns | 663 ns (221 ns/transform) | 3.92 µs (261 ns/transform) |
| 256 | 776 ns | 776 ns | 2.28 µs (760 ns/transform) | 13.0 µs (867 ns/transform) |
| 1024 | 3.29 µs | 3.29 µs | 11.8 µs (3.93 µs/transform) | 70.5 µs (4.70 µs/transform) |

- Per transform, values of several floats are faster than `Float64` up to N = 128: the fixed
  cost of a call is shared by more transforms, and the m transforms run side by side through
  the same loops.
- From N = 256 up they are slower, by up to 1.4×. The m transforms are done as one FFTW batch
  of m interleaved FFTs, and from these sizes on that batch is slower than m separate FFTs of
  contiguous data.

**Batches.** Fibers with N drawn from 32, 64, 128 and 256 (120 on average): the values of all
fibers in one `Vector{SVector{3, T}}` and their coefficients in one flat `Vector{T}`, fiber
after fiber. CPU times are on 1 and on 18 cores; GPU times include waiting for the result, but
not the first call's compilation (see [On GPUs](#on-gpus)).

| fibers | values | CPU, 1 thread | CPU, 18 threads | H100 | RTX PRO 6000 Blackwell |
|---:|:---|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 1.28 ms | 243 µs | 41.5 µs | 61.3 µs |
| 10⁴ | | 12.0 ms | 1.60 ms | 119 µs | 201 µs |
| 10⁵ | | 159 ms | 14.0 ms | 1.07 ms | 2.79 ms |
| 10³ | `SVector{3, Float32}` | 937 µs | 206 µs | 35.0 µs | 34.8 µs |
| 10⁴ | | 9.71 ms | 1.53 ms | 86.8 µs | 66.4 µs |
| 10⁵ | | 100 ms | 11.9 ms | 705 µs | 1.13 ms |
| 10³ | `SVector{3, Dual{4, Float64}}` | 5.67 ms | 781 µs | 68.2 µs | 102 µs |
| 10⁴ | | 64.5 ms | 4.53 ms | 482 µs | 1.09 ms |
| 10⁵ | | 856 ms | 59.4 ms | 4.42 ms | 8.60 ms |

- The H100 is 9–18× faster than 18 cores for 10⁴ fibers and more, and 6–11× for 10³.
- In `Float32` the RTX PRO 6000 ties the H100 at 10³ fibers and is 1.3× faster at 10⁴, where
  its 128 MB L2 cache holds the whole batch. At 10⁵ it is 1.6× slower: it has less memory
  bandwidth (a plain copy moves 1.2–1.3 TB/s on it, 2.1 TB/s on the H100), and FFTL's DCTs,
  which are not tuned for it, take twice as long there as cuFFT's FFTs of the same data.
- In `Float64` and with Duals the RTX PRO 6000 is 1.5–2.6× slower than the H100, consistent
  with its low FP64 throughput.

## Tests

`Pkg.test("FastDCTs")` runs the CPU tests, in under a minute. Two more sets run on request:

```julia
Pkg.test("FastDCTs"; test_args = ["gpu", "aqua"])
```

- `"gpu"`: the GPU batches on JLArrays (GPU arrays in CPU memory, through the same kernels),
  about 45 s more, mostly FFTL compiling.
- `"aqua"`: [Aqua.jl](https://github.com/JuliaTesting/Aqua.jl)'s package checks, about 10 s.

CI runs both, on Julia 1.10 and the latest release. On a real GPU, use the environments in
`test/cuda` and `test/metal`; their `runtests.jl` say how.

## Provenance

Extracted from JellySim.jl (`src/math/fft_chebyshev.jl`, `src/math/fft_chebyshev_rectangular.jl`,
`src/math/lazy_cache.jl` and their tests), then redesigned: see `docs/design/api-redesign.md`.
