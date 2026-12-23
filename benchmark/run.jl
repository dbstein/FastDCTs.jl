# The README's benchmarks: single transforms on one CPU thread, and batches of fibers on the
# CPU (one thread and all of them) and, when CUDA works, on the GPU, where FFTL's DCTs reading
# and writing the segments in place are also compared with FFTL's DCTs of plain arrays, and
# with the one-pass kernel (onepass = true). From the package directory, with one thread per
# core:
#
#     julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'     # once
#     julia --project=benchmark -t <cores> benchmark/run.jl
#
# `benchmark/run.jl gpu` times only the GPU (the same batches), for a GPU on another machine.
#
# Prints markdown tables of median times (Chairmarks). Plans are made with the default flags,
# FFTW.MEASURE, and so is FFTW's own DCT-II they are compared with.

using FastDCTs, LinearAlgebra, StaticArrays, ForwardDiff, FFTW, Chairmarks, Statistics, Printf, Random
using CUDA
import FFTL

const Dual4{T} = ForwardDiff.Dual{Nothing, T, 4}

randvalue(::Type{T}) where {T <: AbstractFloat} = rand(T)
randvalue(::Type{ForwardDiff.Dual{G, T, P}}) where {G, T, P} =
    ForwardDiff.Dual{G, T, P}(rand(T), ForwardDiff.Partials{P, T}(ntuple(_ -> rand(T), P)))
randvalue(::Type{SVector{K, T}}) where {K, T} = SVector{K, T}(ntuple(_ -> randvalue(T), K))
randvalues(::Type{V}, n) where V = [randvalue(V) for _ in 1:n]

seconds(b) = median(b).time

# a time with 3 significant digits, in ns, µs or ms
function timestr(t)
    value, unit = t < 1e-6 ? (1e9t, "ns") : t < 1e-3 ? (1e6t, "µs") : (1e3t, "ms")
    digits = value >= 100 ? 0 : value >= 10 ? 1 : 2
    return Printf.format(Printf.Format("%.$(digits)f"), value) * " " * unit
end

typename(::Type{SVector{3, T}}) where T = "SVector{3, $(typename(T))}"
typename(::Type{ForwardDiff.Dual{Nothing, T, P}}) where {T, P} = "Dual{$P, $T}"
typename(::Type{T}) where T = string(T)

basefloat(::Type{T}) where {T <: AbstractFloat} = T
basefloat(::Type{ForwardDiff.Dual{G, T, P}}) where {G, T, P} = T

# Values → coefficients for one vector, on one thread, against FFTW's own (unnormalized) DCT-II
# of the same Float64 vector. A value of m floats is m transforms: its time is also given per
# transform.
transforms(::Type{V}) where V = sizeof(V) ÷ sizeof(Float64)
header(::Type{V}) where V = transforms(V) == 1 ? typename(V) : "$(typename(V)), $(transforms(V)) transforms"
cell(t, ::Type{V}) where V =
    transforms(V) == 1 ? timestr(t) : "$(timestr(t)) ($(timestr(t / transforms(V)))/transform)"
function single_transforms(Ns = (16, 32, 64, 128, 256, 1024))
    types = (Float64, SVector{3, Float64}, SVector{3, Dual4{Float64}})
    println("| N | FFTW's DCT-II (`REDFT10`), Float64 | ", join(header.(types), " | "), " |")
    println("|---:|---:|", repeat("---:|", length(types)))
    for N in Ns
        x, y = rand(N), zeros(N)
        f = FFTW.plan_r2r(x, FFTW.REDFT10; flags = FFTW.MEASURE)      # planned as our default plans are
        cells = [timestr(seconds(@be mul!($y, $f, $x) seconds = 0.5))]
        for V in types
            p = plan_chebyshev_transform(V, N)
            v, c = randvalues(V, N), zeros(V, N)
            push!(cells, cell(seconds(@be mul!($c, $p, $v) seconds = 0.5), V))
        end
        println("| $N | ", join(cells, " | "), " |")
    end
end

# A batch stored as JellySim stores fibers: the values of all fibers in one vector of
# SVector{3}s, their coefficients in one vector of floats (or Duals), fiber after fiber; each
# fiber has N values, N drawn from `sizes`, and N coefficients: powers of two, and other sizes
# with small prime factors and about the same average. (The same fibers for the same number of
# them, in every run.)
const POWERS_OF_TWO = (32, 64, 128, 256)
const OTHER_SIZES = (48, 96, 160, 224)
function batch(::Type{T}, fibers, sizes) where T
    Random.seed!(fibers)
    N = rand(sizes, fibers)
    s = Segments(N, cumsum([1; N[1:end-1]]), cumsum([1; 3N[1:end-1]]))
    return s, randvalues(SVector{3, T}, sum(N)), zeros(T, 3sum(N))
end

# (cpu = false: the GPU's column only)
function batches(sizes; fibers = (10^3, 10^4, 10^5), cpu = true, gpu = CUDA.functional())
    threads = Threads.nthreads()
    columns = ["fibers", "values"]
    cpu && append!(columns, ["CPU, 1 thread", "CPU, $threads threads"])
    gpu && push!(columns, "GPU")
    cpu && gpu && push!(columns, "GPU speedup over $threads threads")
    println("| ", join(columns, " | "), " |")
    println("|", repeat("---:|", length(columns)))
    for T in (Float64, Float32, Dual4{Float64}), F in fibers
        V = SVector{3, T}
        s, X, C = batch(T, F, sizes)
        row = Any[F, typename(V)]
        if cpu
            plans = [plan_chebyshev_transform(V, s; ntasks) for ntasks in (1, threads)]
            times = [seconds(@be mul!($C, $p, $X) seconds = 1) for p in plans]
            append!(row, timestr.(times))
        else
            mul!(C, plan_chebyshev_transform(V, s; ntasks = threads), X)    # (for the check below)
        end
        if gpu
            Xd, Cd = CuArray(X), CuArray(C)
            q = plan_chebyshev_transform(Xd, s)
            CUDA.@sync mul!(Cd, q, Xd)                        # compiles FFTL's kernels
            t = seconds(@be CUDA.@sync(mul!($Cd, $q, $Xd)) seconds = 1)
            # (C holds the CPU's coefficients: the GPU's agree to rounding)
            check(Cd, CuArray(C), T, "GPU and CPU differ")
            push!(row, timestr(t))
            cpu && push!(row, string(round(Int, times[2] / t), "×"))
            Xd = Cd = q = nothing
        end
        println("| ", join(row, " | "), " |")
        X = C = nothing
        GC.gc(); gpu && CUDA.reclaim()
    end
end

# The largest difference between the floats of a and b (on the GPU), relative to b's largest
function check(a, b, ::Type{T}, message) where T
    fa, fb = reinterpret(basefloat(T), a), reinterpret(basefloat(T), b)
    error = maximum(abs.(fa .- fb)) / maximum(abs, fb)
    error < 1e-4 || @warn message T error
end

# On the GPU: the batches through FFTL in place (FFTL's real DCTs, one per size, reading and
# writing the segments), against FFTL's DCTs of plain arrays of the same sizes, as if the values
# were already in FFTL's layout. The same batches as the tables'.
function inplace_vs_plain(sizes; fibers = 10^5)
    println("| values | in place | FFTL's DCTs alone | in place / alone |")
    println("|:---|---:|---:|---:|")
    for T in (Float64, Float32, Dual4{Float64})
        V = SVector{3, T}
        F = basefloat(T)
        s, X, C = batch(T, fibers, sizes)
        Xd, Cd = CuArray(X), CuArray(C)
        q = plan_chebyshev_transform(Xd, s)
        CUDA.@sync mul!(Cd, q, Xd)                            # (compiles)
        plain = [(CUDA.rand(F, size(c.fft)), CUDA.zeros(F, size(c.fft)), c.fft) for c in q.exec.fftl]
        # (side by side on the plan's streams, as the plan runs them)
        fftl_dcts() = CUDA.@sync FastDCTs._run_classes(i -> mul!(plain[i][2], plain[i][3], plain[i][1]),
                                                       q.exec.streams, length(plain))
        t1 = seconds(@be CUDA.@sync(mul!($Cd, $q, $Xd)) seconds = 1)
        t2 = seconds(@be fftl_dcts() seconds = 1)
        println("| `", typename(V), "` | ", timestr(t1), " | ", timestr(t2), " | ",
                Printf.format(Printf.Format("%.1f"), t1 / t2), "× |")
        Xd = Cd = q = plain = nothing
        GC.gc(); CUDA.reclaim()
    end
end

# On the GPU, for N that are powers of two: the default plans (FFTL) against plans made with
# onepass = true (the one-pass kernel), from small batches to large. The same batches as the
# tables' (and for 10² fibers, made the same way).
function onepass_vs_fftl(sizes; fibers = (10^2, 10^3, 10^4, 10^5))
    println("| fibers | values | FFTL (default) | one pass | FFTL / one pass |")
    println("|---:|:---|---:|---:|---:|")
    for T in (Float64, Float32, Dual4{Float64}), F in fibers
        V = SVector{3, T}
        s, X, C = batch(T, F, sizes)
        Xd, Cd, Co = CuArray(X), CuArray(C), CuArray(C)
        q = plan_chebyshev_transform(Xd, s)
        r = plan_chebyshev_transform(Xd, s; onepass = true)
        CUDA.@sync mul!(Cd, q, Xd)                            # (compiles)
        CUDA.@sync mul!(Co, r, Xd)
        check(Co, Cd, T, "the one-pass kernel and FFTL differ")
        t1 = seconds(@be CUDA.@sync(mul!($Cd, $q, $Xd)) seconds = 1)
        t2 = seconds(@be CUDA.@sync(mul!($Co, $r, $Xd)) seconds = 1)
        println("| ", F, " | `", typename(V), "` | ", timestr(t1), " | ", timestr(t2), " | ",
                Printf.format(Printf.Format("%.1f"), t1 / t2), "× |")
        Xd = Cd = Co = q = r = nothing
        GC.gc(); CUDA.reclaim()
    end
end

# the bandwidth of a plain copy on the GPU (read and write), for comparison
function copy_bandwidth()
    a = CUDA.rand(Float64, 10^8)
    b = similar(a)
    return round(Int, 2sizeof(a) / seconds(@be CUDA.@sync(copyto!($b, $a)) seconds = 1) / 1e9)
end

const GPU_ONLY = "gpu" in ARGS
GPU_ONLY && !CUDA.functional() && error("`gpu`, but CUDA.jl finds no usable GPU")
Random.seed!(1)
println("CPU: ", Sys.cpu_info()[1].model, ", ", Threads.nthreads(), " threads; Julia ", VERSION)
CUDA.functional() && println("GPU: ", CUDA.name(CUDA.device()), "; a plain copy moves ", copy_bandwidth(), " GB/s")
if !GPU_ONLY
    println("\nValues → coefficients, one vector, one thread:\n")
    single_transforms()
end
for sizes in (POWERS_OF_TWO, OTHER_SIZES)
    println("\nValues → coefficients, batches of fibers with N from $(sizes) (N coefficients each):\n")
    batches(sizes; cpu = !GPU_ONLY)
end
if CUDA.functional()
    for sizes in (POWERS_OF_TWO, OTHER_SIZES)
        println("\nOn the GPU, $(10^5) fibers with N from $(sizes): FFTL in place against FFTL's DCTs alone:\n")
        inplace_vs_plain(sizes)
    end
    println("\nOn the GPU, fibers with N from $(POWERS_OF_TWO): FFTL (the default) against the one-pass kernel (`onepass = true`):\n")
    onepass_vs_fftl(POWERS_OF_TWO)
end
