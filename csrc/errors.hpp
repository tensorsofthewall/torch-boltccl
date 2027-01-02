#pragma once

// Maps BoltCCL's tagged error messages ("<error_code_name>: detail") onto
// PyTorch exception types, keeping the original message as context.
// BoltCCL currently reports errors only as tagged strings (see audit doc).

#include <c10/util/Exception.h>

#include <string>

namespace torch_boltccl
{

[[noreturn]] inline void throw_boltccl_error(const std::string &what, const std::string &message)
{
    const auto colon = message.find(':');
    const std::string tag = colon == std::string::npos ? "" : message.substr(0, colon);
    const std::string full = "torch-boltccl: " + what + ": " + message;
    if (tag == "invalid_argument") TORCH_CHECK_VALUE(false, "torch-boltccl: invalid argument: ", what, ": ", message);
    if (tag == "unsupported") TORCH_CHECK_NOT_IMPLEMENTED(false, "torch-boltccl: unsupported operation: ", what, ": ", message);
    const char *category = "communicator failure";
    if (tag == "transport_error") category = "transport error";
    else if (tag == "timeout") category = "timeout";
    else if (tag == "device_error") category = "device error";
    else if (tag == "internal_error") category = "internal error";
    TORCH_CHECK(false, "torch-boltccl: ", category, ": ", what, ": ", message);
}

} // namespace torch_boltccl
