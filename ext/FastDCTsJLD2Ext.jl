# Saving and loading plans with JLD2, for example inside a saved simulation state: a plan is
# stored as its parameters (FastDCTs.SerializedDCTPlan, FastDCTs.SerializedBatchedDCTPlan,
# FastDCTs.SerializedGPUBatchedDCTPlan) and made again on loading.
module FastDCTsJLD2Ext

using FastDCTs: DCTPlan, SerializedDCTPlan, BatchedDCTPlan, SerializedBatchedDCTPlan,
    GPUBatchedDCTPlan, SerializedGPUBatchedDCTPlan
import JLD2

JLD2.writeas(::Type{<:DCTPlan}) = SerializedDCTPlan
JLD2.wconvert(::Type{SerializedDCTPlan}, p::DCTPlan) = SerializedDCTPlan(p)
JLD2.rconvert(::Type{<:DCTPlan}, s::SerializedDCTPlan) = DCTPlan(s)

JLD2.writeas(::Type{<:BatchedDCTPlan}) = SerializedBatchedDCTPlan
JLD2.wconvert(::Type{SerializedBatchedDCTPlan}, p::BatchedDCTPlan) = SerializedBatchedDCTPlan(p)
JLD2.rconvert(::Type{<:BatchedDCTPlan}, s::SerializedBatchedDCTPlan) = BatchedDCTPlan(s)

# (loading a GPU plan needs the GPU's package and FFTL)
JLD2.writeas(::Type{<:GPUBatchedDCTPlan}) = SerializedGPUBatchedDCTPlan
JLD2.wconvert(::Type{SerializedGPUBatchedDCTPlan}, p::GPUBatchedDCTPlan) = SerializedGPUBatchedDCTPlan(p)
JLD2.rconvert(::Type{<:GPUBatchedDCTPlan}, s::SerializedGPUBatchedDCTPlan) = GPUBatchedDCTPlan(s)

end
