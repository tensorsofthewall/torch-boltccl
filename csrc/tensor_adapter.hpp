#pragma once

// The single narrow conversion point between PyTorch and BoltCCL's
// framework-neutral buffer types. Never copies and never calls
// .contiguous(): the BufferView aliases the tensor's own storage.

#include <ATen/ATen.h>
#include <torch/csrc/distributed/c10d/Types.hpp>

#include <boltccl/communicator.hpp>

namespace torch_boltccl
{

struct BoltcclBuffer
{
    boltccl::BufferView view;
    boltccl::ExecutionContext context;
    std::size_t count = 0;
    boltccl::DataType datatype = boltccl::DataType::Float32;
};

// Validates `t` and maps it. Reductions need a BoltCCL numeric dtype
// (`bytes_only == false`: float16/bfloat16/float32/float64/int8/uint8/int32/int64); send/recv, Broadcast and AllGather move bytes and
// accept any dense contiguous dtype (`bytes_only == true`, `datatype` unset).
// Throws c10::ValueError / c10::NotImplementedError with a clear message.
BoltcclBuffer to_boltccl_buffer(const at::Tensor &t, bool bytes_only = false);

boltccl::DataType to_boltccl_dtype(at::ScalarType type);
boltccl::ReduceOp to_boltccl_reduce_op(const c10d::ReduceOp &op, boltccl::DataType datatype);

} // namespace torch_boltccl
