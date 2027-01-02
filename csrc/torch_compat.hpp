// The one place where this extension's source differs between PyTorch series. Every other translation unit compiles unchanged against every supported
// series (checked per series with -fsyntax-only, see docs/reference/framework-compatibility.md). Add a macro here only where a header really differs,
// and state the first series that has the difference and the evidence.
#pragma once

#include <torch/version.h>

// (major * 100 + minor) of the headers this extension is being compiled against.
#define TORCH_BOLTCCL_TORCH_SERIES (TORCH_VERSION_MAJOR * 100 + TORCH_VERSION_MINOR)

// 1 when the c10d collective options carry an optional `config` (c10d::OptionalCollectiveConfig) and the c10d dispatcher schemas of broadcast_, allreduce_,
// allgather_ and gather_ end in `Dict(str, Any)? config=None`. Absent in 2.13.0 and 2.14.0, present in 2.16.0 (torch/csrc/distributed/c10d/Types.hpp, Ops.cpp).
// The first series with it is not established (2.15 was not examined), so it is keyed to "2.16 or newer"; an unexamined series is refused by the
// schema check in c10d_mps_dispatch.cpp regardless.
#if TORCH_BOLTCCL_TORCH_SERIES >= 216
#define TORCH_BOLTCCL_C10D_COLLECTIVE_CONFIG 1
#else
#define TORCH_BOLTCCL_C10D_COLLECTIVE_CONFIG 0
#endif
