# A GPU plan's classes through FFTL (ext/FastDCTsFFTLExt.jl) on CUDA streams of the plan's own:
# with few segments their kernels are small and short (on an RTX A6000, 5–9 µs for 10³ segments
# in 4 classes), and one after another they left the GPU idle. Side by side, on an RTX A6000,
# batches of SVector{3} values in 4 classes (N = 48, 96, 160, 224) took, for 10², 10³ and 10⁴
# segments: Float32 28.8, 31.5, 91.4 → 24.9, 26.7, 68.9 µs; Float64 63.2, 86.5, 500 → 34.8,
# 64.3, 426 µs; Dual{4, Float64} 83.1, 271, 2008 → 48.9, 222, 1949 µs.
module FastDCTsCUDAExt

using FastDCTs: FastDCTs
using CUDA: CUDA, CUDABackend, CuStream, CuEvent

struct ClassStreams
    streams::Vector{CuStream}
    done::Vector{CuEvent}       # recorded on each class's stream after its work
    start::CuEvent              # recorded on the task's stream before the classes
end

FastDCTs._class_streams(::CUDABackend, n::Int, more::Bool) =
    n + more < 2 ? nothing :
    ClassStreams([CuStream() for _ in 1:n], [CuEvent(CUDA.EVENT_DISABLE_TIMING) for _ in 1:n],
                 CuEvent(CUDA.EVENT_DISABLE_TIMING))

# The classes wait for the work queued before on the task's stream, and the task's stream waits
# for them: to the task, the call is queued on its stream like any other.
function FastDCTs._run_classes(f, g, s::ClassStreams, n::Int)
    task = CUDA.stream()
    CUDA.record(s.start, task)
    for i in 1:n
        CUDA.wait(s.start, s.streams[i])
        CUDA.stream!(() -> f(i), s.streams[i])
        CUDA.record(s.done[i], s.streams[i])
    end
    g()
    for i in 1:n
        CUDA.wait(s.done[i], task)
    end
    return nothing
end

end
