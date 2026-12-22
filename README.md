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

**Planner flags and repeatable results.** By default (`flags = FFTW.MEASURE`) FFTW times
several algorithms for the first plan of each float type, element width and `N` (tens to
hundreds of milliseconds, once per session) and keeps the fastest. Which one wins can change
from run to run, and with it the rounding of the results, in the last bits. Pass
`flags = FFTW.ESTIMATE` for results that are the same in every run (and plans made at once):
FFTW then picks its algorithm without timing, at up to 1.5× the transform time from `N = 128` up.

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
- Sizes N that are powers of two, from 4 up (to segments of a little under 32 KiB), are
  transformed in one kernel, in the GPU's local memory. For the other sizes each call launches
  a kernel that gathers the segments, one FFTL DCT per size (N, n) and a kernel that scatters
  the results; see [Benchmarks](#benchmarks) for timings. Queueing a call costs the CPU
  10–35 µs, so small batches (below about 50 segments) are faster on the CPU.
- FFTL compiles kernels for each shape it transforms: the first GPU plan and call in a
  session take about 25 s, and each new combination of a size (N, n) and its number of
  segments 0.3–1 s, mostly on its first call. Plans for a batch whose numbers of segments
  keep changing pay this again for each new combination. Powers of two don't use FFTL: their
  kernel compiles once for each value type and kind (on an M3 Max, 8 s for the first plan and
  call in a session, and 0.4 s for its inverse).

## Saving

Loading JLD2 enables saving plans, batched or not (for example inside a saved simulation
state): a plan is stored as its parameters and made again on loading. A GPU plan stores its
backend, so loading it needs the GPU's package and FFTL.

## Benchmarks

Median times of values → coefficients (`n = N`, default plans, so `FFTW.MEASURE`), with Julia
1.12.6, on a workstation with two Intel Xeon Gold 6244 (16 cores) and an RTX A6000. To
reproduce, from the package directory:

```
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark -t <cores> benchmark/run.jl        # add `gpu` for the GPU only
julia --project=benchmark/metal -e 'using Pkg; Pkg.instantiate()'     # on a Mac, with Metal
julia --project=benchmark/metal -t <performance cores> benchmark/run.jl
```

The benchmark environments take FFTL from its main branch (commit 648bc38: 0.3.5 and fixes since)
until its next release.

**One vector, one thread.** FFTW's own DCT-II (`REDFT10`, also planned with `FFTW.MEASURE`)
of the same `Float64` vector is shown for comparison; it is the bare transform, without the
scaling to Chebyshev coefficients. A value of m floats is m transforms (a `Dual{4}` is 5
floats: the value and 4 partials), and its time per transform is in parentheses.

| N | FFTW's DCT-II, `Float64` | `Float64` | `SVector{3, Float64}`, 3 transforms | `SVector{3, Dual{4, Float64}}`, 15 transforms |
|---:|---:|---:|---:|---:|
| 16 | 137 ns | 73.2 ns | 129 ns (43.0 ns/transform) | 414 ns (27.6 ns/transform) |
| 32 | 192 ns | 113 ns | 237 ns (79.1 ns/transform) | 948 ns (63.2 ns/transform) |
| 64 | 283 ns | 180 ns | 458 ns (153 ns/transform) | 1.92 µs (128 ns/transform) |
| 128 | 511 ns | 287 ns | 766 ns (255 ns/transform) | 3.88 µs (259 ns/transform) |
| 256 | 1.00 µs | 503 ns | 1.53 µs (511 ns/transform) | 7.38 µs (492 ns/transform) |
| 1024 | 4.44 µs | 2.25 µs | 6.43 µs (2.14 µs/transform) | 30.0 µs (2.00 µs/transform) |

- The Chebyshev transform of a `Float64` vector takes 50–65% of the time of FFTW's DCT-II.
- Per transform, values of several floats are as fast as `Float64` or faster at every N: the
  fixed cost of a call is shared by more transforms.

**Batches.** The values of all fibers in one `Vector{SVector{3, T}}` and their coefficients in
one flat `Vector{T}`, fiber after fiber, with N drawn from powers of two, which GPUs transform
in one kernel, or from other sizes, which they transform through FFTL. CPU times are on 1 and
on 16 cores of the workstation. GPU times include waiting for the result, but not the first
call's compilation (see [On GPUs](#on-gpus)); the H100, the RTX PRO 6000 Blackwell and the
Apple M3 Max (40-core GPU, through Metal, with Julia 1.12.7) were measured on other machines,
with the same code. Metal has no `Float64`, so the M3 Max has `Float32` times only.

N from 32, 64, 128 and 256 (120 on average):

| fibers | values | CPU, 1 thread | CPU, 16 threads | RTX A6000 | H100 | RTX PRO 6000 Blackwell | Apple M3 Max (Metal) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 848 µs | 168 µs | 52.7 µs | 20.3 µs | 28.3 µs | — |
| 10⁴ | | 12.8 ms | 2.12 ms | 395 µs | 82.6 µs | 155 µs | — |
| 10⁵ | | 144 ms | 30.4 ms | 4.28 ms | 701 µs | 1.51 ms | — |
| 10³ | `SVector{3, Float32}` | 724 µs | 137 µs | 16.9 µs | 19.3 µs | 16.9 µs | 178 µs |
| 10⁴ | | 9.75 ms | 1.00 ms | 76.6 µs | 61.2 µs | 38.6 µs | 315 µs |
| 10⁵ | | 121 ms | 16.3 ms | 786 µs | 511 µs | 482 µs | 1.40 ms |
| 10³ | `SVector{3, Dual{4, Float64}}` | 5.83 ms | 550 µs | 217 µs | 41.7 µs | 85.9 µs | — |
| 10⁴ | | 58.3 ms | 15.4 ms | 1.90 ms | 265 µs | 766 µs | — |
| 10⁵ | | 604 ms | 167 ms | 17.4 ms | 2.42 ms | 5.99 ms | — |

N from 48, 96, 160 and 224 (132 on average):

| fibers | values | CPU, 1 thread | CPU, 16 threads | RTX A6000 | H100 | RTX PRO 6000 Blackwell | Apple M3 Max (Metal) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 933 µs | 175 µs | 105 µs | 50.6 µs | 63.6 µs | — |
| 10⁴ | | 15.1 ms | 2.45 ms | 966 µs | 194 µs | 459 µs | — |
| 10⁵ | | 165 ms | 32.8 ms | 7.36 ms | 1.32 ms | 2.95 ms | — |
| 10³ | `SVector{3, Float32}` | 804 µs | 151 µs | 43.0 µs | 44.3 µs | 37.8 µs | 288 µs |
| 10⁴ | | 11.5 ms | 1.18 ms | 205 µs | 110 µs | 67.6 µs | 671 µs |
| 10⁵ | | 138 ms | 18.7 ms | 2.04 ms | 814 µs | 1.04 ms | 3.46 ms |
| 10³ | `SVector{3, Dual{4, Float64}}` | 5.64 ms | 644 µs | 405 µs | 88.8 µs | 155 µs | — |
| 10⁴ | | 65.4 ms | 17.5 ms | 3.41 ms | 621 µs | 1.48 ms | — |
| 10⁵ | | 666 ms | 180 ms | 26.2 ms | 5.66 ms | 10.6 ms | — |

The one-pass kernel against FFTL, for 10⁵ fibers with N from 32, 64, 128 and 256: the same
batches through FFTL as the other sizes go (a kernel that gathers the segments into one matrix
per size, FFTL's real DCTs of the matrices, and a kernel that scatters the results), and
FFTL's DCTs alone, as if the values were already in their matrices:

| values | GPU | one pass | through FFTL | FFTL's DCTs alone |
|:---|:---|---:|---:|---:|
| `SVector{3, Float64}` | RTX A6000 | 4.29 ms | 6.26 ms | 3.58 ms |
| | H100 | 703 µs | 1.20 ms | 399 µs |
| | RTX PRO 6000 | 1.63 ms | 2.52 ms | 1.44 ms |
| `SVector{3, Float32}` | RTX A6000 | 786 µs | 1.98 ms | 461 µs |
| | H100 | 512 µs | 747 µs | 221 µs |
| | RTX PRO 6000 | 491 µs | 1.02 ms | 222 µs |
| | Apple M3 Max | 1.43 ms | 2.99 ms | 1.12 ms |
| `SVector{3, Dual{4, Float64}}` | RTX A6000 | 17.4 ms | 22.6 ms | 13.2 ms |
| | H100 | 2.44 ms | 5.06 ms | 1.74 ms |
| | RTX PRO 6000 | 5.96 ms | 9.06 ms | 4.89 ms |

- On 16 cores (two sockets) the workstation is 3.6–11× faster than on one. On a single-socket
  Xeon 6960P, an earlier version was 4.5–14× faster on 18 cores than on one, most for the
  largest batches.
- For powers of two, the RTX A6000 is 3–21× faster than the 16 cores and the H100 7–69×; for
  the other sizes, 2–9× and 3–32×.
- The one-pass kernel is 1.3–2.5× faster than the same batches through FFTL. FFTL's DCTs
  alone are faster still, by 1.1–2.3×: the one-pass kernel moves the data once, but spends
  more time on index arithmetic and in local memory, so there is room left.
- In `Float32` the RTX PRO 6000 is as fast as the H100 or faster for powers of two (1.6× at
  10⁴ fibers, where its 128 MB L2 cache holds the whole batch). For the other sizes the H100
  is 1.3× faster at 10⁵ fibers; it has more memory bandwidth (a plain copy moves 1.78 TB/s on
  it, 1.26 TB/s on the RTX PRO 6000).
- In `Float64` and with Duals the RTX PRO 6000 is 1.3–2.9× slower than the H100, consistent
  with its low FP64 throughput.
- On the Apple M3 Max, in `Float32`: at 10⁵ fibers its GPU is 2.7× faster than its 12
  performance cores for powers of two and 1.4× for the other sizes (26× and 11× faster than
  one core). At 10³ fibers the 12 cores are 2.9–3.6× faster: most of a GPU call's time is a
  fixed cost (10× the fibers take 1.8–2.3× the time). At 10⁵ fibers its GPU is 1.8–2.9×
  slower than the NVIDIA GPUs for powers of two and 1.7–4.3× for the other sizes; a plain copy
  moves 326 GB/s on it.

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
