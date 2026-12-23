# FastDCTs.jl

[![CI](https://github.com/dbstein/FastDCTs.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/dbstein/FastDCTs.jl/actions/workflows/CI.yml)

Fast Chebyshev transforms and discrete cosine transforms for Julia, made for spectral methods
that transform many short vectors.

- **Chebyshev transforms** between values at first-kind Chebyshev points and Chebyshev
  coefficients, with truncation, in either order of the points.
- **Any element type made of floats:** `Float64`, `Float32`, complex numbers, `SVector`s,
  ForwardDiff `Dual`s (so the transforms can be differentiated), or your own structs.
- **Planned once, then applied without allocating,** from any number of threads.
- **Batches:** many segments of different lengths, packed into one long vector, transformed in
  one call. On the CPU the work is shared among tasks; on GPUs it runs through
  [FFTL.jl](https://github.com/JuliaMath/FFTL.jl).

The CPU transforms use [FFTW](https://github.com/JuliaMath/FFTW.jl). The Chebyshev transform of a
`Float64` vector takes 50–65% of the time of FFTW's own DCT-II of it.

## Installation

The package is not yet registered. It needs Julia 1.10 or later.

```julia
using Pkg
Pkg.add(url = "https://github.com/dbstein/FastDCTs.jl")
```

For GPUs, also add FFTL and your GPU's package, for example `Pkg.add(["FFTL", "Metal"])`.
FFTL's current release can't yet run the batches on NVIDIA GPUs. Until the changes they need
are released, use the branch that has them:

```julia
Pkg.add("CUDA")
Pkg.add(url = "https://github.com/dbstein/FFTL.jl", rev = "array-hooks")
```

## Quick start

```julia
using FastDCTs, LinearAlgebra

x = chebyshev_points(16)          # first-kind Chebyshev points, increasing
f = exp.(x)

p = plan_chebyshev_transform(f)   # or plan_chebyshev_transform(Float64, 16)
c = p * f                         # f(x) ≈ Σₖ c[k+1] Tₖ(x)
mul!(c, p, f)                     # in place, without allocating
p \ c ≈ f                         # inv(p) is the inverse transform

# the first 10 coefficients only, from values at the points in decreasing order
q = plan_chebyshev_transform(Float64, 16; n = 10, ordering = :decreasing)
q * reverse(f) ≈ c[1:10]
```

## Transforms

| function | from | to |
|:--|:--|:--|
| `plan_chebyshev_transform` | values at the `N` points | the first `n ≤ N` Chebyshev coefficients |
| `plan_ichebyshev_transform` | `n` coefficients (the rest taken as zero) | values at the `N` points |
| `plan_dct2`, `plan_dct3` | a vector | its orthonormal DCT-II or DCT-III, as `FFTW.dct` and `FFTW.idct` |

- **The points** are `chebyshev_points([T,] N; ordering)`, `xⱼ = cos((2j-1)π/2N)` for
  `j = 1, …, N`. With `ordering = :increasing` (the default) they run from `-cos(π/2N)` up; with
  `:decreasing` they run down, in the order of the formula.
- **Plans** are `AbstractFFTs.Plan`s: apply them with `p * x` or `mul!(y, p, x)`, invert them with
  `p \ y` or `inv(p)`.
- **Cost:** making a plan is cheap once an FFTW plan for the same float type, element width and
  `N` exists, since plans share them. Still, keep plans instead of making them in a hot loop.
- **Repeatable results:** by default (`flags = FFTW.MEASURE`), FFTW times several algorithms the
  first time it sees a float type, element width and `N`, and keeps the fastest. That takes
  tens to hundreds of milliseconds, once per session. The winner can change from run to run,
  and with it the last bits of the results. Pass `flags = FFTW.ESTIMATE` for results that are
  identical in every run; transforms can then take up to 1.5× as long.

## Element types

An element can be any bits type made of one float type: a plan for elements of `m` floats does
`m` transforms at once. A plan depends only on the float type and `m`, so one plan serves
`SVector{5, Float64}` and `Dual`s with 4 partials.

```julia
using StaticArrays, ForwardDiff

x = chebyshev_points(32)
F = [SVector(exp(t), sin(t), t^2) for t in x]   # three functions, sampled together
C = plan_chebyshev_transform(F) * F             # a Vector{SVector{3, Float64}}

# Duals pass through: here, the transform as a matrix
f = exp.(x)
J = ForwardDiff.jacobian(v -> plan_chebyshev_transform(v) * v, f)
```

## Batches

A batch is a set of segments in one long vector, each transformed on its own, in one call:

```julia
using FastDCTs, LinearAlgebra, StaticArrays

N = [64, 128, 64]                                  # values per segment
X = rand(SVector{3, Float64}, sum(N))              # the segments' values, one after another
s = Segments(N, [1, 65, 193], [1, 200, 600]; n = [60, 120, 60])

p = plan_chebyshev_transform(X, s)                 # values → coefficients
u = zeros(1000)                                    # coefficients, 3 floats each, with gaps
mul!(u, p, X)                                      # u[1:180]: the 60 coefficients of segment 1, …
mul!(X, inv(p), u)                                 # back, with the dropped coefficients as zero
```

- **Layout:** segment `f` has `N[f]` values starting at element `value_starts[f]` of the values,
  and `n[f] ≤ N[f]` coefficients starting at element `coefficient_starts[f]` of the
  coefficients. Starts count elements of the vector they index. That vector may hold whole
  values (a `Vector{SVector{3, Float64}}`) or their floats (a `Vector{Float64}`).
- **Order and gaps:** segments may come in any order, with gaps between them. Outputs must not
  overlap, and the source and destination must be contiguous vectors that don't share memory.
  All of this is checked.
- **Tasks:** `ntasks` tasks (default `Threads.nthreads()`) share the work. A batch that would
  take less than about 70 µs runs in the calling task, without allocating.

### On GPUs

Load FFTL and your GPU's package, then make the plan from a GPU array (or pass `backend`, a
KernelAbstractions backend, with a value type):

```julia
using CUDA, FFTL                                   # or Metal
Xd, ud = CuArray(X), CUDA.zeros(1000)
p = plan_chebyshev_transform(Xd, s)
mul!(ud, p, Xd)                                    # queued on the task's stream
```

- **Results** agree with the CPU's to rounding.
- **Tested GPUs:** NVIDIA (CUDA) and Apple (Metal). Other GPUs that FFTL supports may work, but
  are untested.
- **One task at a time:** calls are asynchronous, and a plan can hold scratch memory on the
  device, so don't use one plan from two tasks at once.
- **Compilation:** FFTL compiles kernels the first time it meets a size. On an RTX A6000, the
  first plan in a session for a batch of four sizes took 15–18 s, and its first call 7 s more.
  After that, a new size, or a new number of segments that changes FFTL's workgroups, costs a
  few seconds once.
- **Small batches:** queueing a call costs the CPU 10–35 µs, so batches below about 50
  segments are faster on the CPU.
- **`onepass = true`:** sends the power-of-two sizes through a kernel of this package's own,
  all of them in one launch. It pays for small batches of several sizes, where FFTL's launch
  per size dominates. For 10² segments it was 1.1–2.2× faster on NVIDIA GPUs, and for up to
  10³ segments of `SVector{3, Float32}` values 1.4–3.3× faster on an Apple M3 Max. For large
  batches, FFTL (the default) is about as fast or faster.

## Performance

Values → coefficients for a batch of 10⁵ segments, with `N` from 32, 64, 128 and 256 (120 on
average), median times:

| values | CPU, 1 core | CPU, 16 cores | RTX A6000 | H100 | RTX PRO 6000 Blackwell | Apple M3 Max |
|:--|--:|--:|--:|--:|--:|--:|
| `SVector{3, Float64}` | 144 ms | 27.9 ms | 3.02 ms | 692 µs | 1.24 ms | — |
| `SVector{3, Float32}` | 119 ms | 16.3 ms | 609 µs | 329 µs | 429 µs | 1.41 ms |
| `SVector{3, Dual{4, Float64}}` | 604 ms | 167 ms | 13.4 ms | 1.87 ms | 5.02 ms | — |

The CPU is two Intel Xeon Gold 6244 (16 cores in all), with Julia 1.12.6. The Apple M3 Max
column is its GPU, through Metal, which has no `Float64`. Batches of other sizes (`N` from 48,
96, 160 and 224) took 0.7–1.4× these times.
[benchmark/README.md](benchmark/README.md) has the full results (single vectors, smaller
batches, other sizes, the one-pass kernel) and how to reproduce them.

## Saving plans

With JLD2 loaded, plans can be saved, batched or not, for example as part of a simulation's
state. A plan is stored as its parameters and made again on loading. Loading a GPU plan needs
the GPU's package and FFTL.

## Development

```julia
using Pkg
Pkg.test("FastDCTs")                                      # CPU tests, under a minute
Pkg.test("FastDCTs"; test_args = ["gpu", "aqua"])         # also GPU batches on JLArrays, Aqua.jl
```

CI runs both sets on Julia 1.10 and the latest release. To test on a real GPU, use the
environments in `test/cuda` and `test/metal`; their `runtests.jl` files say how.
Design notes are in [docs/design/api-redesign.md](docs/design/api-redesign.md).

## License

MIT; see [LICENSE](LICENSE).
