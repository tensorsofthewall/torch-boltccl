// Out-of-tree c10d dispatcher kernels for the MPS dispatch key.
//
// PyTorch (2.13, 2.14 and 2.16 examined) registers the c10d operators for CPU, CUDA and PrivateUse1 only (Ops.cpp), so a collective on an MPS tensor fails in the dispatcher before any
// Backend is consulted. Each kernel here mirrors what the CPU/CUDA kernel does for the operators the boltccl backend supports:
// unwrap the ProcessGroup, getBackend(DeviceType::MPS), call the Backend method, wrap the Work. Registration is explicit (not a static initializer) so it can be
// gated: it is done only on the torch series the schemas were verified against, refuses an operator whose schema differs from the expected text, and skips one
// that already has an MPS kernel (a future PyTorch that supports MPS natively).

#ifdef TORCH_BOLTCCL_WITH_MPS

#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/library.h>
#include <torch/version.h>

#include "torch_compat.hpp"

#include <ATen/core/dispatch/Dispatcher.h>

#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace torch_boltccl
{
namespace
{

using PG = c10::intrusive_ptr<c10d::ProcessGroup>;
using WorkPtr = c10::intrusive_ptr<c10d::Work>;

// The collectives whose c10d schema gained `config` (see torch_compat.hpp). The kernel signature has to match the schema text, so it changes with the series.
#if TORCH_BOLTCCL_C10D_COLLECTIVE_CONFIG
#define CONFIG_PARAM , c10d::OptionalCollectiveConfig config
#define SET_CONFIG(opts) (opts).config = std::move(config)
#else
#define CONFIG_PARAM
#define SET_CONFIG(opts) ((void)0)
#endif

c10::intrusive_ptr<c10d::Backend> mps_backend(const PG &pg)
{
    return pg->getBackend(c10::DeviceType::MPS);
}

WorkPtr send_mps(at::TensorList tensors, const PG &pg, int64_t dst, int64_t tag)
{
    auto v = tensors.vec();
    return mps_backend(pg)->send(v, static_cast<int>(dst), static_cast<int>(tag));
}

WorkPtr recv_mps(at::TensorList tensors, const PG &pg, int64_t src, int64_t tag)
{
    auto v = tensors.vec();
    return mps_backend(pg)->recv(v, static_cast<int>(src), static_cast<int>(tag));
}

std::tuple<std::vector<at::Tensor>, WorkPtr> broadcast_mps(
    at::TensorList tensors, const PG &pg, int64_t root_rank, int64_t root_tensor, bool async_op, int64_t timeout CONFIG_PARAM)
{
    auto v = tensors.vec();
    c10d::BroadcastOptions opts{root_rank, root_tensor, std::chrono::milliseconds(timeout), async_op};
    SET_CONFIG(opts);
    auto work = mps_backend(pg)->broadcast(v, opts);
    return {std::move(v), work};
}

std::tuple<std::vector<at::Tensor>, WorkPtr> allreduce_mps(
    at::TensorList tensors, const PG &pg, const c10::intrusive_ptr<c10d::ReduceOp> &reduce_op, const std::optional<at::Tensor> &sparse_indices,
    bool async_op, int64_t timeout CONFIG_PARAM)
{
    auto v = tensors.vec();
    c10d::AllreduceOptions opts;
    opts.reduceOp = *reduce_op;
    opts.sparseIndices = sparse_indices;
    opts.timeout = std::chrono::milliseconds(timeout);
    opts.asyncOp = async_op;
    SET_CONFIG(opts);
    auto work = mps_backend(pg)->allreduce(v, opts);
    return {std::move(v), work};
}

std::tuple<std::vector<std::vector<at::Tensor>>, WorkPtr> allgather_mps(
    const std::vector<std::vector<at::Tensor>> &output_tensors, at::TensorList input_tensors, const PG &pg, bool async_op, int64_t timeout CONFIG_PARAM)
{
    auto in = input_tensors.vec();
    auto out = output_tensors;
    c10d::AllgatherOptions opts;
    opts.timeout = std::chrono::milliseconds(timeout);
    opts.asyncOp = async_op;
    SET_CONFIG(opts);
    auto work = mps_backend(pg)->allgather(out, in, opts);
    return {std::move(out), work};
}

// The CPU kernel takes both tensors by non-const reference; the dispatcher compares the C++ signatures of all kernels of an operator, so this one must too.
std::tuple<at::Tensor, WorkPtr> allgather_base_mps(
    at::Tensor &output_tensor, at::Tensor &input_tensor, const PG &pg, bool async_op, int64_t timeout CONFIG_PARAM)
{
    c10d::AllgatherOptions opts;
    opts.timeout = std::chrono::milliseconds(timeout);
    opts.asyncOp = async_op;
    SET_CONFIG(opts);
    auto work = mps_backend(pg)->_allgather_base(output_tensor, input_tensor, opts);
    return {output_tensor, work};
}

WorkPtr gather_mps(
    const std::vector<std::vector<at::Tensor>> &output_tensors, const at::TensorList &input_tensors, const PG &pg, int64_t root_rank, bool async_op,
    int64_t timeout CONFIG_PARAM)
{
    auto in = input_tensors.vec();
    auto out = output_tensors;
    c10d::GatherOptions opts;
    opts.rootRank = root_rank;
    opts.timeout = std::chrono::milliseconds(timeout);
    opts.asyncOp = async_op;
    SET_CONFIG(opts);
    return mps_backend(pg)->gather(out, in, opts);
}

WorkPtr barrier_mps(at::Tensor tensor, const PG &pg, const std::vector<int64_t> &device_ids, bool async_op, int64_t timeout)
{
    c10d::BarrierOptions opts;
    opts.device_ids = device_ids;
    opts.timeout = std::chrono::milliseconds(timeout);
    opts.device = tensor.device();
    opts.asyncOp = async_op;
    return mps_backend(pg)->barrier(opts);
}

struct Expected
{
    const char *name;
    const char *schema;
};

// The schemas of the eight operators. 2.13.0 was taken from what the dispatcher prints (torch._C._dispatch_dump); 2.14.0 and 2.16.0 from the m.def strings of Ops.cpp, whose printed form has
// not been compared (the runtime schema comparison below is what protects a series). The text is identical in 2.13.0 and 2.14.0 (verified against
// torch/csrc/distributed/c10d/Ops.cpp of v2.13.0 and v2.14.0); in 2.16.0 broadcast_, allreduce_, allgather_, _allgather_base_ and gather_ end in `Dict(str, Any)? config=None`
// (Ops.cpp of v2.16.0), send, recv_ and barrier are unchanged. Other series are not listed: see kVerifiedSeries.
#if TORCH_BOLTCCL_C10D_COLLECTIVE_CONFIG
#define SCHEMA_CONFIG ", Dict(str, Any)? config=None"
#else
#define SCHEMA_CONFIG ""
#endif
constexpr Expected kExpected[] = {
    {"c10d::send", "c10d::send(Tensor[] tensors, __torch__.torch.classes.c10d.ProcessGroup process_group, int dst, int tag) -> __torch__.torch.classes.c10d.Work"},
    {"c10d::recv_", "c10d::recv_(Tensor[] tensors, __torch__.torch.classes.c10d.ProcessGroup process_group, int src, int tag) -> __torch__.torch.classes.c10d.Work"},
    {"c10d::broadcast_",
     "c10d::broadcast_(Tensor[] tensors, __torch__.torch.classes.c10d.ProcessGroup process_group, int root_rank, int root_tensor, bool async_op=True, int "
     "timeout=-1" SCHEMA_CONFIG ") -> (Tensor[], __torch__.torch.classes.c10d.Work)"},
    {"c10d::allreduce_",
     "c10d::allreduce_(Tensor[] tensors, __torch__.torch.classes.c10d.ProcessGroup process_group, __torch__.torch.classes.c10d.ReduceOp reduce_op, Tensor? "
     "sparse_indices, bool async_op=True, int timeout=-1" SCHEMA_CONFIG ") -> (Tensor[], __torch__.torch.classes.c10d.Work)"},
    {"c10d::allgather_",
     "c10d::allgather_(Tensor[][] output_tensors, Tensor[] input_tensors, __torch__.torch.classes.c10d.ProcessGroup process_group, bool async_op=True, int "
     "timeout=-1" SCHEMA_CONFIG ") -> (Tensor[][], __torch__.torch.classes.c10d.Work)"},
    {"c10d::_allgather_base_",
     "c10d::_allgather_base_(Tensor output_tensor, Tensor input_tensor, __torch__.torch.classes.c10d.ProcessGroup process_group, bool async_op=True, int "
     "timeout=-1" SCHEMA_CONFIG ") -> (Tensor, __torch__.torch.classes.c10d.Work)"},
    {"c10d::gather_",
     "c10d::gather_(Tensor[][] output_tensors, Tensor[] input_tensors, __torch__.torch.classes.c10d.ProcessGroup process_group, int root_rank, bool "
     "async_op=True, int timeout=-1" SCHEMA_CONFIG ") -> __torch__.torch.classes.c10d.Work"},
    {"c10d::barrier",
     "c10d::barrier(Tensor tensor, __torch__.torch.classes.c10d.ProcessGroup process_group, int[] device_ids, bool async_op=True, int timeout=-1) -> "
     "__torch__.torch.classes.c10d.Work"},
};

// The series whose c10d schemas were read from the torch source (the eight operators above) and for which this file has matching kernels. Listing a series
// says the schemas agree, not that MPS was run on it: only 2.13 has been run (see docs/reference/framework-compatibility.md).
constexpr int kVerifiedSeries[] = {213, 214, 216};

bool series_verified()
{
    for (int s : kVerifiedSeries)
        if (s == TORCH_BOLTCCL_TORCH_SERIES) return true;
    return false;
}

std::unique_ptr<torch::Library> g_library; // kept for the life of the process: destroying it unregisters the kernels

} // namespace

// Returns "" on success, "upstream" when PyTorch already provides MPS kernels (nothing registered), else throws with the reason.
std::string register_mps_dispatch()
{
    if (g_library) return "";
    TORCH_CHECK(
        series_verified(), "torch-boltccl MPS support knows the c10d schemas of PyTorch 2.13, 2.14 and 2.16 only; this extension was built against torch ", TORCH_VERSION_MAJOR, ".",
        TORCH_VERSION_MINOR, ", whose schemas have not been verified. The CPU and CUDA paths are not affected.");
    auto &dispatcher = c10::Dispatcher::singleton();
    std::size_t already = 0;
    for (const auto &e : kExpected)
    {
        const auto op = dispatcher.findSchema(c10::OperatorName(std::string(e.name), ""));
        TORCH_CHECK(
            op.has_value(), "torch-boltccl MPS support was built for the PyTorch ", TORCH_VERSION_MAJOR, ".", TORCH_VERSION_MINOR, " c10d schemas; ", e.name, " is not registered in torch ", TORCH_VERSION_MAJOR, ".",
            TORCH_VERSION_MINOR);
        std::ostringstream actual;
        actual << op->schema();
        TORCH_CHECK(
            actual.str() == e.schema, "torch-boltccl MPS support was built for the PyTorch ", TORCH_VERSION_MAJOR, ".", TORCH_VERSION_MINOR, " c10d schemas; the schema of ", e.name, " differs:\n  expected ", e.schema,
            "\n  found    ", actual.str());
        if (op->hasKernelForDispatchKey(c10::DispatchKey::MPS)) ++already;
    }
    if (already == std::size(kExpected)) return "upstream";
    TORCH_CHECK(already == 0, "torch-boltccl: PyTorch already registers MPS kernels for ", already, " of the ", std::size(kExpected), " c10d operators; refusing to mix");

    auto lib = std::make_unique<torch::Library>(torch::Library::IMPL, "c10d", c10::DispatchKey::MPS, __FILE__, __LINE__);
    lib->impl("send", TORCH_FN(send_mps));
    lib->impl("recv_", TORCH_FN(recv_mps));
    lib->impl("broadcast_", TORCH_FN(broadcast_mps));
    lib->impl("allreduce_", TORCH_FN(allreduce_mps));
    lib->impl("allgather_", TORCH_FN(allgather_mps));
    lib->impl("_allgather_base_", TORCH_FN(allgather_base_mps));
    lib->impl("gather_", TORCH_FN(gather_mps));
    lib->impl("barrier", TORCH_FN(barrier_mps));
    g_library = std::move(lib);
    return "";
}

} // namespace torch_boltccl

#endif // TORCH_BOLTCCL_WITH_MPS
