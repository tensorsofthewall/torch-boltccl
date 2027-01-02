#include "work_boltccl.hpp"

#include "errors.hpp"

#include <thread>

namespace torch_boltccl
{

WorkBOLTCCL::WorkBOLTCCL(int rank, c10d::OpType op, std::shared_ptr<WorkState> state)
    : c10d::Work(rank, op, nullptr, state->tensors), state_(std::move(state))
{
}

bool WorkBOLTCCL::isCompleted()
{
    return state_->is_completed();
}

bool WorkBOLTCCL::isSuccess() const
{
    return state_->is_completed() && !state_->has_error();
}

std::exception_ptr WorkBOLTCCL::exception() const
{
    if (!state_->is_completed() || !state_->has_error()) return nullptr;
    return std::make_exception_ptr(std::runtime_error(state_->error()));
}

bool WorkBOLTCCL::wait(std::chrono::milliseconds timeout)
{
    if (state_->trace)
    {
        std::uint64_t zero = 0;
        state_->trace->wait_entry_ns.compare_exchange_strong(zero, trace_now_ns());
    }
    if (timeout.count() == 0)
    {
        state_->wait();
    }
    else
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        auto nap = std::chrono::microseconds(20);
        while (!state_->is_completed())
        {
            if (std::chrono::steady_clock::now() >= deadline)
                TORCH_CHECK(
                    false, "torch-boltccl: timeout: ", state_->op_name, " did not complete within ", timeout.count(),
                    " ms (the underlying BoltCCL operation is not cancelled and may still complete)");
            std::this_thread::sleep_for(nap);
            if (nap < std::chrono::microseconds(1000)) nap *= 2;
        }
    }
    if (state_->trace)
    {
        state_->trace->stamp_complete();
        state_->trace->wait_exit_ns.store(trace_now_ns());
    }
    if (state_->has_error()) throw_boltccl_error(state_->op_name, state_->error());
    return true;
}

} // namespace torch_boltccl
