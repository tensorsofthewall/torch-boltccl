#include "process_group_boltccl.hpp"

#include "bootstrap.hpp"
#include "errors.hpp"
#include "tensor_adapter.hpp"
#include "trace.hpp"
#include "work_boltccl.hpp"

#include <Python.h>

#include <c10/util/Exception.h>

#include <boltccl/cuda_support.hpp>

#include <cstdlib>
#include <exception>
#include <mutex>

namespace torch_boltccl
{

namespace
{
void ensure_cuda_support()
{
#ifdef TORCH_BOLTCCL_WITH_CUDA
    static std::once_flag once;
    std::call_once(once, [] { boltccl::register_cuda_support(); });
#endif
}

// Joining the completion thread must not hold the GIL (the thread may be waiting for it inside a Future callback). The destructor of a process group
// that Python is garbage-collecting at interpreter exit runs with the GIL held, hence the explicit release.
class ReleaseGil
{
public:
    ReleaseGil()
    {
        if (Py_IsInitialized() && PyGILState_Check()) state_ = PyEval_SaveThread();
    }
    ~ReleaseGil()
    {
        if (state_) PyEval_RestoreThread(state_);
    }
    ReleaseGil(const ReleaseGil &) = delete;
    ReleaseGil &operator=(const ReleaseGil &) = delete;

private:
    PyThreadState *state_ = nullptr;
};

std::shared_ptr<TraceRecord> begin_trace(const char *op, const at::Tensor &t, std::uint64_t entry_ns)
{
    auto r = trace_begin(op, static_cast<std::uint64_t>(t.nbytes()), t.device().str());
    if (r) r->entry_ns = entry_ns;
    return r;
}
} // namespace

ProcessGroupBOLTCCL::ProcessGroupBOLTCCL(
    const c10::intrusive_ptr<c10d::Store> &store,
    int rank,
    int world_size,
    std::chrono::milliseconds timeout)
    : c10d::Backend(rank, world_size), store_(store), timeout_(timeout)
{
    // Fail at creation, not at the first collective.
    TORCH_CHECK_NOT_IMPLEMENTED(
        world_size >= 1 && static_cast<std::size_t>(world_size) <= boltccl::kMaxFullMeshWorldSize,
        "torch-boltccl supports world_size 1 to ", boltccl::kMaxFullMeshWorldSize, " (got ", world_size, "); validated at 2, 3 and 4");
    TORCH_CHECK_VALUE(rank >= 0 && rank < world_size, "torch-boltccl: invalid argument: rank ", rank, " outside [0, ", world_size, ")");
    TORCH_CHECK_VALUE(store_ != nullptr, "torch-boltccl: invalid argument: store is null");

    ensure_cuda_support();
    if (const char *v = std::getenv("TORCH_BOLTCCL_FORCE_SYNC_ALLREDUCE")) force_sync_allreduce_ = v[0] != '\0' && v[0] != '0';

    // A one-rank group (e.g. vLLM's TP=1 groups) has no peer and needs no communicator; collectives on it are rejected.
    if (world_size == 1) return;

    // Validate locally before touching the Store or the network.
    const auto local = local_endpoint_from_env();
    auto options = bootstrap_options(store_, rank, world_size, timeout, local);
    try
    {
        comm_ = boltccl::Communicator::create(options);
    }
    catch (const std::exception &e)
    {
        TORCH_CHECK(false, "torch-boltccl: communicator failure: could not create BoltCCL communicator: ", e.what());
    }
    completion_ = std::make_unique<CompletionWorker>();
}

ProcessGroupBOLTCCL::~ProcessGroupBOLTCCL()
{
    shutdown();
}

void ProcessGroupBOLTCCL::shutdown()
{
    // Order: reject new submissions, destroy the communicator (it aborts any
    // still-outstanding operation, so a silent peer cannot block teardown and
    // every pending Work settles), then join the completion worker, which
    // finishes the remaining Futures.
    std::unique_ptr<boltccl::Communicator> doomed;
    std::unique_ptr<CompletionWorker> worker;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        doomed = std::move(comm_);
        worker = std::move(completion_);
    }
    doomed.reset();
    if (worker)
    {
        {
            ReleaseGil nogil;
            worker->stop();
        }
        worker.reset(); // the finished states (and their tensors) are destroyed here, on a thread that may take the GIL
    }
}

void ProcessGroupBOLTCCL::reap()
{
    std::vector<std::shared_ptr<WorkState>> finished;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (completion_) finished = completion_->take_retired();
    }
} // `finished` dies here: no lock held, on the submitting thread

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::allreduce(
    std::vector<at::Tensor> &tensors, const c10d::AllreduceOptions &opts)
{
    reap();
    const auto entry_ns = trace_enabled() ? trace_now_ns() : 0;
    BoltcclBuffer buf;
    boltccl::ReduceOp op = boltccl::ReduceOp::Sum;
    try
    {
        TORCH_CHECK_VALUE(
            tensors.size() == 1,
            "torch-boltccl: invalid argument: allreduce takes exactly one tensor (got ", tensors.size(), ")");
        TORCH_CHECK_NOT_IMPLEMENTED(
            !opts.sparseIndices.has_value(), "torch-boltccl: unsupported operation: sparse allreduce");
        buf = to_boltccl_buffer(tensors[0]);
        op = to_boltccl_reduce_op(opts.reduceOp, buf.datatype);
    }
    catch (const std::exception &e)
    {
        reject_collective("allreduce", e.what());
        throw;
    }

    auto state = std::make_shared<WorkState>();
    state->tensors = tensors;
    state->op_name = "allreduce";
    state->trace = begin_trace("allreduce", tensors[0], entry_ns);
    state->future = c10::make_intrusive<c10::ivalue::Future>(c10::ListType::create(c10::TensorType::get()));

    if (buf.count == 0 && getSize() == 1)
    {
        // Zero elements in a one-rank group: nothing to reduce and nobody to disagree with. In a larger group the call goes to libboltccl even for zero
        // elements, because that is where a rank that passed zero elements while its peers passed some is judged (descriptor check from three ranks up);
        // skipping it here would leave the peers' copies of the call waiting for, or pairing with, this rank's next collective.
        state->future->markCompleted(c10::IValue(state->tensors));
        return c10::make_intrusive<WorkBOLTCCL>(getRank(), c10d::OpType::ALLREDUCE, state);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    require_peers(state->op_name.c_str());
    TORCH_CHECK(comm_ != nullptr, "torch-boltccl: communicator failure: process group has been shut down");
    try
    {
        // In place: same BufferView as send and receive; no intermediate tensor.
        boltccl::BufferView view = buf.view;
        // MPS shared storage is ordinary CPU-visible memory. libboltccl's MetalShared reduction table is narrower than Host's (four element types), so a dtype it
        // lacks is presented as Host: same pointer, same provider, no copy.
        if (view.memory_kind == boltccl::MemoryKind::MetalShared &&
            !comm_->capabilities().supports_collective_all_reduce(boltccl::MemoryKind::MetalShared, buf.datatype, op))
            view.memory_kind = boltccl::MemoryKind::Host;
        if (state->trace) state->trace->before_submit_ns = trace_now_ns();
        state->work = comm_->all_reduce(view, view, buf.count, buf.datatype, op, buf.context);
        if (state->trace) state->trace->return_ns = trace_now_ns();
        if (force_sync_allreduce_) state->work->wait();
    }
    catch (const std::runtime_error &e)
    {
        throw_boltccl_error("allreduce", e.what());
    }
    completion_->enqueue(state);
    return c10::make_intrusive<WorkBOLTCCL>(getRank(), c10d::OpType::ALLREDUCE, state);
}

void ProcessGroupBOLTCCL::abort()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (comm_) comm_->abort("ProcessGroup abort");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::finish(
    std::shared_ptr<WorkState> state, c10d::OpType op)
{
    // Trivially complete (a one-rank group): nothing to exchange.
    state->future->markCompleted(c10::IValue(state->tensors));
    return c10::make_intrusive<WorkBOLTCCL>(getRank(), op, state);
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::broadcast(
    std::vector<at::Tensor> &tensors, const c10d::BroadcastOptions &opts)
{
    reap();
    const auto entry_ns = trace_enabled() ? trace_now_ns() : 0;
    BoltcclBuffer buf;
    try
    {
        TORCH_CHECK_VALUE(
            tensors.size() == 1,
            "torch-boltccl: invalid argument: broadcast takes exactly one tensor (got ", tensors.size(), ")");
        TORCH_CHECK_VALUE(
            opts.rootRank >= 0 && opts.rootRank < getSize(),
            "torch-boltccl: invalid argument: broadcast rootRank ", opts.rootRank, " outside [0, ", getSize(), ")");
        TORCH_CHECK_NOT_IMPLEMENTED(
            opts.rootTensor == 0, "torch-boltccl: unsupported operation: broadcast rootTensor must be 0 (got ", opts.rootTensor, ")");
        buf = to_boltccl_buffer(tensors[0], true);
    }
    catch (const std::exception &e)
    {
        reject_collective("broadcast", e.what());
        throw;
    }

    auto state = std::make_shared<WorkState>();
    state->tensors = tensors;
    state->op_name = "broadcast";
    state->trace = begin_trace("broadcast", tensors[0], entry_ns);
    state->future = c10::make_intrusive<c10::ivalue::Future>(c10::ListType::create(c10::TensorType::get()));
    if (buf.view.bytes == 0 && getSize() == 1) return finish(state, c10d::OpType::BROADCAST);

    std::lock_guard<std::mutex> lock(mutex_);
    require_peers(state->op_name.c_str());
    TORCH_CHECK(comm_ != nullptr, "torch-boltccl: communicator failure: process group has been shut down");
    try
    {
        if (state->trace) state->trace->before_submit_ns = trace_now_ns();
        state->work = comm_->broadcast(buf.view, static_cast<std::size_t>(opts.rootRank), buf.context);
        if (state->trace) state->trace->return_ns = trace_now_ns();
    }
    catch (const std::runtime_error &e)
    {
        throw_boltccl_error("broadcast", e.what());
    }
    completion_->enqueue(state);
    return c10::make_intrusive<WorkBOLTCCL>(getRank(), c10d::OpType::BROADCAST, state);
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::allgather(
    std::vector<std::vector<at::Tensor>> &outputTensors,
    std::vector<at::Tensor> &inputTensors,
    const c10d::AllgatherOptions &)
{
    try
    {
        TORCH_CHECK_VALUE(
            inputTensors.size() == 1 && outputTensors.size() == 1,
            "torch-boltccl: invalid argument: allgather takes one input tensor and one output list (got ",
            inputTensors.size(), " inputs, ", outputTensors.size(), " output lists)");
    }
    catch (const std::exception &e)
    {
        reject_collective("allgather", e.what());
        throw;
    }
    return allgather_impl(outputTensors[0], outputTensors[0], inputTensors[0], "allgather", c10d::OpType::ALLGATHER);
}

// all_gather_into_tensor: one contiguous output of world_size equal blocks, in rank order. The blocks are storage views of the output (no copy, no new transport
// path), so the result is byte for byte what allgather() writes into a list of tensors; the Work keeps the views, hence the output's storage, alive until completion.
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::_allgather_base(at::Tensor &output, at::Tensor &input, const c10d::AllgatherOptions &)
{
    std::vector<at::Tensor> blocks;
    try
    {
        TORCH_CHECK_VALUE(output.defined() && input.defined(), "torch-boltccl: invalid argument: all_gather_into_tensor needs a defined input and output");
        TORCH_CHECK_VALUE(
            output.scalar_type() == input.scalar_type() && output.device() == input.device(),
            "torch-boltccl: invalid argument: all_gather_into_tensor output must match the input's dtype and device");
        TORCH_CHECK_VALUE(
            output.is_contiguous() && input.is_contiguous(),
            "torch-boltccl: invalid argument: all_gather_into_tensor needs contiguous input and output tensors (no implicit copy is made)");
        TORCH_CHECK_VALUE(
            output.numel() == input.numel() * getSize(),
            "torch-boltccl: invalid argument: all_gather_into_tensor output must hold world_size (", getSize(), ") blocks of the input's ", input.numel(),
            " elements (got ", output.numel(), ")");
        const at::Tensor flat = output.view(-1);
        const std::int64_t n = input.numel();
        for (int r = 0; r < getSize(); ++r) blocks.push_back(flat.narrow(0, static_cast<std::int64_t>(r) * n, n));
    }
    catch (const std::exception &e)
    {
        reject_collective("all_gather_into_tensor", e.what());
        throw;
    }
    // Work::result() and the Future yield the output tensor itself (PyTorch's contract for the tensor form), not its blocks.
    return allgather_impl(blocks, std::vector<at::Tensor>{output}, input, "all_gather_into_tensor", c10d::OpType::_ALLGATHER_BASE);
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::allgather_impl(
    std::vector<at::Tensor> &outs, std::vector<at::Tensor> result, const at::Tensor &input, const char *op, c10d::OpType op_type)
{
    reap();
    const auto entry_ns = trace_enabled() ? trace_now_ns() : 0;
    BoltcclBuffer in_buf;
    std::vector<boltccl::BufferView> views;
    try
    {
        TORCH_CHECK_VALUE(
            static_cast<int>(outs.size()) == getSize(),
            "torch-boltccl: invalid argument: ", op, " output list must have world_size (", getSize(), ") tensors (got ", outs.size(), ")");
        in_buf = to_boltccl_buffer(input, true);
        for (const auto &o : outs)
        {
            const auto b = to_boltccl_buffer(o, true);
            TORCH_CHECK_VALUE(
                o.scalar_type() == input.scalar_type() && o.numel() == input.numel() && o.device() == input.device(),
                "torch-boltccl: invalid argument: ", op, " outputs must match the input's dtype, numel and device");
            views.push_back(b.view);
        }
    }
    catch (const std::exception &e)
    {
        reject_collective(op, e.what());
        throw;
    }

    auto state = std::make_shared<WorkState>();
    state->tensors = std::move(result);
    state->retained = {input};
    state->retained.insert(state->retained.end(), outs.begin(), outs.end());   // the blocks (views) stay alive until the completion is reaped
    state->op_name = op;
    state->trace = begin_trace(op, input, entry_ns);
    state->future = c10::make_intrusive<c10::ivalue::Future>(c10::ListType::create(c10::TensorType::get()));
    if (in_buf.view.bytes == 0 && getSize() == 1) return finish(state, op_type);

    std::lock_guard<std::mutex> lock(mutex_);
    require_peers(state->op_name.c_str());
    TORCH_CHECK(comm_ != nullptr, "torch-boltccl: communicator failure: process group has been shut down");
    try
    {
        if (state->trace) state->trace->before_submit_ns = trace_now_ns();
        state->work = comm_->all_gather(in_buf.view, views, in_buf.context);
        if (state->trace) state->trace->return_ns = trace_now_ns();
    }
    catch (const std::runtime_error &e)
    {
        throw_boltccl_error(op, e.what());
    }
    completion_->enqueue(state);
    return c10::make_intrusive<WorkBOLTCCL>(getRank(), op_type, state);
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::gather(
    std::vector<std::vector<at::Tensor>> &outputTensors,
    std::vector<at::Tensor> &inputTensors,
    const c10d::GatherOptions &opts)
{
    // Every rank refuses a group that is not two ranks alike, so that check does not abort; every other refusal is this rank's alone (its own arguments) and
    // does: the peer's half of the gather would otherwise wait for, or pair with, this rank's next point-to-point call.
    TORCH_CHECK_NOT_IMPLEMENTED(
        getSize() == 2, "torch-boltccl: unsupported operation: gather needs a 2-rank group (this group has ", getSize(), " ranks; rank ", getRank(), ")");
    try
    {
        TORCH_CHECK_VALUE(
            inputTensors.size() == 1, "torch-boltccl: invalid argument: gather takes exactly one input tensor per rank");
        TORCH_CHECK_VALUE(
            opts.rootRank >= 0 && opts.rootRank < getSize(), "torch-boltccl: invalid argument: gather rootRank out of range");
        if (getRank() != opts.rootRank) return p2p(inputTensors, opts.rootRank, true);
        TORCH_CHECK_VALUE(
            outputTensors.size() == 1 && static_cast<int>(outputTensors[0].size()) == getSize(),
            "torch-boltccl: invalid argument: gather on the root needs one output list of world_size tensors");
        auto &outs = outputTensors[0];
        const int peer = 1 - getRank();
        TORCH_CHECK_VALUE(
            outs[peer].scalar_type() == inputTensors[0].scalar_type() && outs[peer].numel() == inputTensors[0].numel() &&
                outs[getRank()].numel() == inputTensors[0].numel(),
            "torch-boltccl: invalid argument: gather outputs must match the input's dtype and numel");
        outs[getRank()].copy_(inputTensors[0]);
        std::vector<at::Tensor> slot{outs[peer]};
        return p2p(slot, peer, false);
    }
    catch (const std::exception &e)
    {
        reject_collective("gather", e.what());
        throw;
    }
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::barrier(const c10d::BarrierOptions &)
{
    reap();
    std::vector<at::Tensor> token{at::zeros({1}, at::kFloat)};
    if (getSize() == 1)
    {
        auto state = std::make_shared<WorkState>();
        state->tensors = token;
        state->op_name = "barrier";
        state->future = c10::make_intrusive<c10::ivalue::Future>(c10::ListType::create(c10::TensorType::get()));
        return finish(state, c10d::OpType::BARRIER);
    }
    if (getSize() == 2) return allreduce(token);

    // More than two ranks: the communicator's own barrier (a descriptor exchange, no payload).
    auto state = std::make_shared<WorkState>();
    state->tensors = token;
    state->op_name = "barrier";
    state->future = c10::make_intrusive<c10::ivalue::Future>(c10::ListType::create(c10::TensorType::get()));
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(comm_ != nullptr, "torch-boltccl: communicator failure: process group has been shut down");
    try
    {
        state->work = comm_->barrier();
    }
    catch (const std::runtime_error &e)
    {
        throw_boltccl_error("barrier", e.what());
    }
    completion_->enqueue(state);
    return c10::make_intrusive<WorkBOLTCCL>(getRank(), c10d::OpType::BARRIER, state);
}

#define BOLTCCL_UNSUPPORTED(name)                                                                                                     \
    TORCH_CHECK_NOT_IMPLEMENTED(                                                                                                    \
        false, "torch-boltccl: unsupported operation: ", name, " is not implemented by the boltccl backend (rank ", getRank(),          \
        "); supported: all_reduce (SUM), broadcast, all_gather, all_gather_into_tensor, gather (2 ranks), barrier, send/recv")

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::allreduce_sparse(std::vector<at::Tensor> &, const c10d::AllreduceOptions &)
{
    BOLTCCL_UNSUPPORTED("allreduce_sparse");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::allreduce_coalesced(std::vector<at::Tensor> &, const c10d::AllreduceCoalescedOptions &)
{
    BOLTCCL_UNSUPPORTED("allreduce_coalesced");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::reduce(std::vector<at::Tensor> &, const c10d::ReduceOptions &)
{
    BOLTCCL_UNSUPPORTED("reduce");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::allgather_coalesced(
    std::vector<std::vector<at::Tensor>> &, std::vector<at::Tensor> &, const c10d::AllgatherOptions &)
{
    BOLTCCL_UNSUPPORTED("all_gather_coalesced");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::allgather_into_tensor_coalesced(
    std::vector<at::Tensor> &, std::vector<at::Tensor> &, const c10d::AllgatherOptions &)
{
    BOLTCCL_UNSUPPORTED("all_gather_into_tensor_coalesced");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::scatter(
    std::vector<at::Tensor> &, std::vector<std::vector<at::Tensor>> &, const c10d::ScatterOptions &)
{
    BOLTCCL_UNSUPPORTED("scatter");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::reduce_scatter(
    std::vector<at::Tensor> &, std::vector<std::vector<at::Tensor>> &, const c10d::ReduceScatterOptions &)
{
    BOLTCCL_UNSUPPORTED("reduce_scatter");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::_reduce_scatter_base(at::Tensor &, at::Tensor &, const c10d::ReduceScatterOptions &)
{
    BOLTCCL_UNSUPPORTED("reduce_scatter_tensor");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::reduce_scatter_tensor_coalesced(
    std::vector<at::Tensor> &, std::vector<at::Tensor> &, const c10d::ReduceScatterOptions &)
{
    BOLTCCL_UNSUPPORTED("reduce_scatter_tensor_coalesced");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::alltoall_base(
    at::Tensor &, at::Tensor &, std::vector<int64_t> &, std::vector<int64_t> &, const c10d::AllToAllOptions &)
{
    BOLTCCL_UNSUPPORTED("all_to_all_single");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::alltoall(std::vector<at::Tensor> &, std::vector<at::Tensor> &, const c10d::AllToAllOptions &)
{
    BOLTCCL_UNSUPPORTED("all_to_all");
}
c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::recvAnysource(std::vector<at::Tensor> &, int)
{
    BOLTCCL_UNSUPPORTED("recv from any source");
}
#undef BOLTCCL_UNSUPPORTED

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::send(std::vector<at::Tensor> &tensors, int dstRank, int)
{
    return p2p(tensors, dstRank, true);
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::recv(std::vector<at::Tensor> &tensors, int srcRank, int)
{
    return p2p(tensors, srcRank, false);
}

c10::intrusive_ptr<c10d::Work> ProcessGroupBOLTCCL::p2p(std::vector<at::Tensor> &tensors, int peer, bool is_send)
{
    reap();
    const char *name = is_send ? "send" : "recv";
    const auto entry_ns = trace_enabled() ? trace_now_ns() : 0;
    TORCH_CHECK_VALUE(
        tensors.size() == 1, "torch-boltccl: invalid argument: ", name, " takes exactly one tensor (got ", tensors.size(), ")");
    TORCH_CHECK_VALUE(
        peer >= 0 && peer < getSize() && peer != getRank(),
        "torch-boltccl: invalid argument: ", name, " peer rank ", peer, " must be another rank of this group");
    const auto buf = to_boltccl_buffer(tensors[0], true);

    auto state = std::make_shared<WorkState>();
    state->tensors = tensors;
    state->op_name = name;
    state->trace = begin_trace(name, tensors[0], entry_ns);
    state->future = c10::make_intrusive<c10::ivalue::Future>(c10::ListType::create(c10::TensorType::get()));
    const auto op = is_send ? c10d::OpType::SEND : c10d::OpType::RECV;
    if (buf.view.bytes == 0) return finish(state, op);

    // The payload is opaque bytes: describe it to BoltCCL as UInt8 elements, one per byte (the datatype and count are only a
    // size check; the transfer itself moves buffer.bytes), so no dtype - FP8, packed 4-bit, anything dense - is ever interpreted.
    const std::size_t count = buf.view.bytes;
    std::lock_guard<std::mutex> lock(mutex_);
    require_peers(state->op_name.c_str());
    TORCH_CHECK(comm_ != nullptr, "torch-boltccl: communicator failure: process group has been shut down");
    try
    {
        if (state->trace) state->trace->before_submit_ns = trace_now_ns();
        state->work = is_send ? comm_->send(buf.view, count, boltccl::DataType::UInt8, static_cast<std::size_t>(peer), buf.context)
                              : comm_->recv(buf.view, count, boltccl::DataType::UInt8, static_cast<std::size_t>(peer), buf.context);
        if (state->trace) state->trace->return_ns = trace_now_ns();
    }
    catch (const std::runtime_error &e)
    {
        throw_boltccl_error(name, e.what());
    }
    completion_->enqueue(state);
    return c10::make_intrusive<WorkBOLTCCL>(getRank(), op, state);
}

// Collectives need at least two ranks; a one-rank group rejects them. Called under mutex_.
void ProcessGroupBOLTCCL::reject_collective(const char *op, const char *why) noexcept
{
    if (getSize() < 2) return;
    try
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (comm_) comm_->abort(std::string("torch-boltccl: ") + op + " rejected on rank " + std::to_string(getRank()) + ": " + why);
    }
    catch (...)
    {
    }
}

void ProcessGroupBOLTCCL::require_peers(const char *op) const
{
    TORCH_CHECK_NOT_IMPLEMENTED(
        getSize() >= 2, "torch-boltccl: unsupported operation: ", op, " needs a group of at least 2 ranks (rank ", getRank(),
        " is alone in a one-rank group)");
}

bool ProcessGroupBOLTCCL::is_shutdown() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return comm_ == nullptr;
}

} // namespace torch_boltccl
