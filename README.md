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

- The results agree with the CPU's to rounding. Calls are asynchronous, and FFTL's plans for
  some sizes hold scratch memory on the device: don't run one plan from two tasks at once.
- The segments go through FFTL's real DCTs, one per size (N, n), which read the segments and
  write the results in place: for even N whose N/2 has only small prime factors, in one
  kernel; see [Benchmarks](#benchmarks) for timings. Queueing a call costs the CPU 10–35 µs, so small batches (below about 50 segments)
  are faster on the CPU.
- On CUDA GPUs this needs FFTL from the branch `array-hooks` of
  [github.com/dbstein/FFTL.jl](https://github.com/dbstein/FFTL.jl) until it is in a release:
  its CUDA kernels then compile for the arrays that map FFTL's DCTs to the segments. Other
  GPUs work with FFTL's release. From commit 1e4f9cf of that branch, FFTL's DCTs look up a
  segment's start once per segment rather than for every element, on every GPU.
- On CUDA GPUs the batch's sizes run side by side, each on a stream of the plan's own; to
  the task, the call is still queued on its stream like any other. With few segments the GPU
  was otherwise mostly idle: on an RTX A6000, an H100 and an RTX PRO 6000, calls with 10² to
  10³ segments became 1.1–2.1× faster, with 10⁴ segments 1.0–1.6×, and with 10⁵ 1.0–1.2×.
- With `onepass = true` (`plan_chebyshev_transform(Xd, s; onepass = true)`), sizes N that are
  powers of two (from 4 up, while a segment's values fit in a little under 32 KiB) go through
  one kernel of this package's own instead, all of them in one launch; the other sizes still
  go through FFTL. It pays for small batches in several sizes, where FFTL's launch per size
  dominates: on an Apple M3 Max (Metal), with up to 10³ segments of `SVector{3, Float32}` values
  in four sizes, calls were 1.8–3.2× faster; for CUDA GPUs see [Benchmarks](#benchmarks). For
  large batches FFTL is about as fast or faster for most value types. The kernel compiles once
  per value type and kind, and not again for new numbers of segments.
- FFTL compiles kernels for each size and shape of its workgroups. On an RTX A6000, for a batch
  of four sizes, the first GPU plan took 15–18 s in a session and its first call 7 s; the next
  plan took 6 s more, once, as FFTL recompiles its planner (its release does too). A new
  number of segments of a size compiles again only when it changes FFTL's workgroups: from
  1000 to 1500 segments of each size cost 1.4 s to plan and 1.5 s on the first call; 1001,
  997–1021 and, after 1500, 3007 cost nothing. Numbers of segments are rounded up (by at most
  1/8) to keep those changes few.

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
```

The benchmark environment takes FFTL from the branch `array-hooks` of
[github.com/dbstein/FFTL.jl](https://github.com/dbstein/FFTL.jl) (commit 1e4f9cf: FFTL's main
branch after 0.3.5, CUDA kernels for other array types, and item hooks), until that is in a
release.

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
one flat `Vector{T}`, fiber after fiber, with N drawn from powers of two or from other sizes;
GPUs transform both with FFTL reading and writing the segments in place. CPU times are on 1
and on 16 cores of the workstation. GPU times include waiting for the result, but not the
first call's compilation (see [On GPUs](#on-gpus)); the H100 and RTX PRO 6000 Blackwell were
measured on other machines, with the same code.

N from 32, 64, 128 and 256 (120 on average):

| fibers | values | CPU, 1 thread | CPU, 16 threads | RTX A6000 | H100 | RTX PRO 6000 Blackwell |
|---:|:---|---:|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 865 µs | 178 µs | 58.9 µs | 33.5 µs | 41.7 µs |
| 10⁴ | | 12.9 ms | 2.02 ms | 324 µs | 95.5 µs | 120 µs |
| 10⁵ | | 144 ms | 27.9 ms | 3.02 ms | 692 µs | 1.24 ms |
| 10³ | `SVector{3, Float32}` | 724 µs | 139 µs | 29.4 µs | 30.3 µs | 32.6 µs |
| 10⁴ | | 9.68 ms | 960 µs | 76.0 µs | 47.7 µs | 41.9 µs |
| 10⁵ | | 119 ms | 16.3 ms | 609 µs | 329 µs | 429 µs |
| 10³ | `SVector{3, Dual{4, Float64}}` | 5.24 ms | 586 µs | 197 µs | 36.5 µs | 75.9 µs |
| 10⁴ | | 59.0 ms | 15.6 ms | 1.57 ms | 220 µs | 729 µs |
| 10⁵ | | 604 ms | 167 ms | 13.4 ms | 1.87 ms | 5.02 ms |

N from 48, 96, 160 and 224 (132 on average):

| fibers | values | CPU, 1 thread | CPU, 16 threads | RTX A6000 | H100 | RTX PRO 6000 Blackwell |
|---:|:---|---:|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 936 µs | 179 µs | 67.0 µs | 33.6 µs | 46.5 µs |
| 10⁴ | | 14.9 ms | 2.30 ms | 444 µs | 92.7 µs | 306 µs |
| 10⁵ | | 166 ms | 35.2 ms | 4.18 ms | 716 µs | 1.61 ms |
| 10³ | `SVector{3, Float32}` | 810 µs | 149 µs | 30.5 µs | 31.4 µs | 32.7 µs |
| 10⁴ | | 10.1 ms | 1.13 ms | 72.6 µs | 46.2 µs | 42.0 µs |
| 10⁵ | | 137 ms | 18.3 ms | 614 µs | 354 µs | 309 µs |
| 10³ | `SVector{3, Dual{4, Float64}}` | 5.68 ms | 634 µs | 237 µs | 40.8 µs | 94.9 µs |
| 10⁴ | | 65.5 ms | 17.2 ms | 2.08 ms | 238 µs | 905 µs |
| 10⁵ | | 667 ms | 193 ms | 18.1 ms | 2.01 ms | 6.68 ms |

FFTL reading and writing the segments in place, against FFTL's DCTs of plain arrays of the same
sizes (as if the values were already laid out for FFTL), for 10⁵ fibers:

| values | N | GPU | in place | FFTL's DCTs alone |
|:---|:---|:---|---:|---:|
| `SVector{3, Float64}` | 32–256 | RTX A6000 | 3.02 ms | 2.68 ms |
| | | H100 | 693 µs | 419 µs |
| | | RTX PRO 6000 | 1.19 ms | 1.07 ms |
| | 48–224 | RTX A6000 | 4.17 ms | 3.77 ms |
| | | H100 | 717 µs | 457 µs |
| | | RTX PRO 6000 | 1.60 ms | 1.46 ms |
| `SVector{3, Float32}` | 32–256 | RTX A6000 | 610 µs | 490 µs |
| | | H100 | 329 µs | 208 µs |
| | | RTX PRO 6000 | 429 µs | 428 µs |
| | 48–224 | RTX A6000 | 614 µs | 536 µs |
| | | H100 | 355 µs | 238 µs |
| | | RTX PRO 6000 | 417 µs | 430 µs |
| `SVector{3, Dual{4, Float64}}` | 32–256 | RTX A6000 | 13.9 ms | 12.3 ms |
| | | H100 | 1.87 ms | 1.74 ms |
| | | RTX PRO 6000 | 5.00 ms | 4.53 ms |
| | 48–224 | RTX A6000 | 18.5 ms | 16.3 ms |
| | | H100 | 2.01 ms | 1.93 ms |
| | | RTX PRO 6000 | 6.68 ms | 6.05 ms |

FFTL (the default) against the one-pass kernel (`onepass = true`), N from 32, 64, 128 and 256:
the time of each, and how many times faster the one-pass kernel is.

| fibers | values | RTX A6000 | H100 | RTX PRO 6000 Blackwell |
|---:|:---|---:|---:|---:|
| 10² | `SVector{3, Float64}` | 35.1 → 17.0 µs (2.1×) | 31.7 → 14.3 µs (2.2×) | 37.5 → 20.0 µs (1.9×) |
| 10³ | | 54.6 → 50.2 µs (1.1×) | 33.4 → 18.6 µs (1.8×) | 42.2 → 28.8 µs (1.5×) |
| 10⁴ | | 310 → 353 µs (0.9×) | 98.5 → 68.2 µs (1.4×) | 119 → 150 µs (0.8×) |
| 10⁵ | | 2.98 → 3.35 ms (0.9×) | 691 → 568 µs (1.2×) | 1.24 → 1.32 ms (0.9×) |
| 10² | `SVector{3, Float32}` | 26.3 → 12.0 µs (2.2×) | 29.6 → 15.7 µs (1.9×) | 31.2 → 16.3 µs (1.9×) |
| 10³ | | 28.3 → 15.4 µs (1.8×) | 30.1 → 17.8 µs (1.7×) | 32.6 → 17.0 µs (1.9×) |
| 10⁴ | | 76.3 → 64.6 µs (1.2×) | 47.4 → 46.7 µs (1.0×) | 41.7 → 29.8 µs (1.4×) |
| 10⁵ | | 593 → 577 µs (1.0×) | 331 → 358 µs (0.9×) | 391 → 357 µs (1.1×) |
| 10² | `SVector{3, Dual{4, Float64}}` | 48.5 → 45.5 µs (1.1×) | 33.3 → 21.1 µs (1.6×) | 48.6 → 41.9 µs (1.2×) |
| 10³ | | 185 → 215 µs (0.9×) | 36.3 → 40.2 µs (0.9×) | 75.9 → 86.2 µs (0.9×) |
| 10⁴ | | 1.58 → 1.81 ms (0.9×) | 218 → 258 µs (0.8×) | 701 → 771 µs (0.9×) |
| 10⁵ | | 13.5 → 15.4 ms (0.9×) | 1.89 → 2.44 ms (0.8×) | 5.00 → 5.68 ms (0.9×) |

- On 16 cores (two sockets) the workstation is 3.5–10× faster than on one. On a single-socket
  Xeon 6960P, an earlier version was 4.5–14× faster on 18 cores than on one, most for the
  largest batches.
- For powers of two, the RTX A6000 is 3.0–27× faster than the 16 cores and the H100 4.6–89×;
  for the other sizes, 2.7–30× and 4.7–96×.
- Reading and writing the segments in place costs 1.0–1.2× the time of FFTL's DCTs of plain
  arrays on the RTX A6000 and the RTX PRO 6000; on the H100 1.0–1.1× with Duals and 1.5–1.7×
  for 3 floats per value, where FFTL's neighbouring threads read the segments' floats 3 apart.
- In `Float32` the RTX PRO 6000 is about as fast as the H100 at 10³ fibers, and 1.1× faster
  at 10⁴ fibers, where its 128 MB L2 cache holds the whole batch. At 10⁵ fibers the H100 is
  1.3× faster for powers of two and the RTX PRO 6000 1.15× faster for the other sizes; the
  H100 has more memory bandwidth (a plain copy moves 1.78 TB/s on it, 1.23 TB/s on the RTX
  PRO 6000).
- In `Float64` and with Duals the RTX PRO 6000 is 1.2–3.8× slower than the H100, consistent
  with its low FP64 throughput.
- The one-pass kernel is faster for 10² fibers on all three GPUs: 1.9–2.2× with 3 floats per
  value, 1.1–1.6× with Duals. For 10³ fibers it is 1.7–1.9× faster in `Float32` and 1.1–1.8×
  in `Float64`, but FFTL is 1.1–1.2× faster with Duals. From 10⁴ fibers FFTL is about as fast
  or faster (up to 1.3×), except in `Float64` on the H100 (one pass 1.2–1.4× faster) and in
  `Float32` at 10⁴ fibers on the RTX A6000 and the RTX PRO 6000 (1.2× and 1.4×).
- On an Apple M3 Max (Metal, measured on the Mac with the same code, `Float32` only), FFTL's
  launches for the sizes run one after another, and the one-pass kernel gains more: FFTL took
  2.1–3.2× its time for 10² fibers and 1.8–2.9× for 10³ (`SVector{3, Float32}`, each call
  synchronized), 0.9–1.5× for 10⁴ and 1.04–1.12× for 10⁵; with `SVector{3, Dual{4, Float32}}`,
  1.8–2.1× for 10² fibers and about the same (0.9–1.2×) from 10⁴ on.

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
