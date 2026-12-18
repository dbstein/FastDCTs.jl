# Saving and loading plans with JLD2, for example inside a saved simulation state: a plan is
# stored as its parameters (FastDCTs.SerializedDCTPlan) and made again on loading.
module FastDCTsJLD2Ext

using FastDCTs: DCTPlan, SerializedDCTPlan
import JLD2

JLD2.writeas(::Type{<:DCTPlan}) = SerializedDCTPlan
JLD2.wconvert(::Type{SerializedDCTPlan}, p::DCTPlan) = SerializedDCTPlan(p)
JLD2.rconvert(::Type{<:DCTPlan}, s::SerializedDCTPlan) = DCTPlan(s)

end
