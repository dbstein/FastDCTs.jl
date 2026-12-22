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
julia --project=benchmark -t <cores> benchmark/run.jl
```

**One vector, one thread.** FFTW's own DCT-II (`REDFT10`, also planned with `FFTW.MEASURE`)
of the same `Float64` vector is shown for comparison; it is the bare transform, without the
scaling to Chebyshev coefficients. A value of m floats is m transforms (a `Dual{4}` is 5
floats: the value and 4 partials), and its time per transform is in parentheses.

| N | FFTW's DCT-II, `Float64` | `Float64` | `SVector{3, Float64}`, 3 transforms | `SVector{3, Dual{4, Float64}}`, 15 transforms |
|---:|---:|---:|---:|---:|
| 16 | 139 ns | 73.8 ns | 130 ns (43.3 ns/transform) | 412 ns (27.4 ns/transform) |
| 32 | 191 ns | 115 ns | 238 ns (79.3 ns/transform) | 943 ns (62.9 ns/transform) |
| 64 | 284 ns | 176 ns | 443 ns (148 ns/transform) | 2.10 µs (140 ns/transform) |
| 128 | 510 ns | 290 ns | 768 ns (256 ns/transform) | 3.83 µs (255 ns/transform) |
| 256 | 944 ns | 512 ns | 1.50 µs (499 ns/transform) | 7.29 µs (486 ns/transform) |
| 1024 | 4.22 µs | 2.24 µs | 6.37 µs (2.12 µs/transform) | 30.4 µs (2.02 µs/transform) |

- The Chebyshev transform of a `Float64` vector takes 50–60% of the time of FFTW's DCT-II.
- Per transform, values of several floats are as fast as `Float64` or faster at every N: the
  fixed cost of a call is shared by more transforms.

**Batches.** Fibers with N drawn from 32, 64, 128 and 256 (120 on average): the values of all
fibers in one `Vector{SVector{3, T}}` and their coefficients in one flat `Vector{T}`, fiber
after fiber. CPU times are on 1 and on 16 cores of the workstation. GPU times include waiting
for the result, but not the first call's compilation (see [On GPUs](#on-gpus)); the H100 and
RTX PRO 6000 Blackwell were measured on other machines, with the same GPU code.

| fibers | values | CPU, 1 thread | CPU, 16 threads | RTX A6000 | H100 | RTX PRO 6000 Blackwell |
|---:|:---|---:|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 847 µs | 174 µs | 96.5 µs | 41.5 µs | 61.3 µs |
| 10⁴ | | 12.8 ms | 2.12 ms | 593 µs | 119 µs | 201 µs |
| 10⁵ | | 142 ms | 31.9 ms | 6.94 ms | 1.07 ms | 2.79 ms |
| 10³ | `SVector{3, Float32}` | 702 µs | 137 µs | 36.3 µs | 35.0 µs | 34.8 µs |
| 10⁴ | | 8.68 ms | 999 µs | 205 µs | 86.8 µs | 66.4 µs |
| 10⁵ | | 120 ms | 16.4 ms | 2.81 ms | 705 µs | 1.13 ms |
| 10³ | `SVector{3, Dual{4, Float64}}` | 4.87 ms | 620 µs | 276 µs | 68.2 µs | 102 µs |
| 10⁴ | | 58.9 ms | 15.1 ms | 2.36 ms | 482 µs | 1.09 ms |
| 10⁵ | | 599 ms | 164 ms | 19.9 ms | 4.42 ms | 8.60 ms |

- On 16 cores (two sockets) the workstation is 3.7–8.7× faster than on one, least for the
  largest batches. On a single-socket Xeon 6960P, the previous version was 4.5–14× faster on
  18 cores than on one, most for the largest batches.
- The RTX A6000 is 2–8× faster than the 16 cores, the H100 4–37×.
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
