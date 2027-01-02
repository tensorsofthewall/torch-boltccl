# torch-boltccl

:::{container} tb-lead
torch-boltccl is a PyTorch `torch.distributed` backend named `"boltccl"`. It lets one PyTorch program communicate between machines that differ in operating system and accelerator, for example a Linux host with an NVIDIA GPU and a Mac with Apple silicon, over TCP including a direct Thunderbolt 4 link. PyTorch is not modified: `import torch_boltccl` and use the normal distributed API.
:::

:::{container} tb-actions
[Get started](getting-started/quickstart.md) [What is supported](reference/supported-operations.md)
:::

```{note}
**Release.** The current release is 0.4.0 (validated with PyTorch 2.13.0; 2.14 and 2.16 source-compatible, CPython 3.13, BoltCCL C ABI 2 / wire protocol 4), whose wheels bundle BoltCCL 0.9.0. It is experimental.
```

<nav class="tb-eco" aria-label="BoltCCL ecosystem: the five documentation sites">
<ul>
<li class="tb-boltccl"><a href="https://boltccl.tensorsofthewall.com/en/latest/"><span class="tb-eco-name">boltccl</span><span class="tb-eco-role">native runtime</span></a></li>
<li class="tb-torch" aria-current="page"><span><span class="tb-eco-name">torch-boltccl</span><span class="tb-eco-role">PyTorch backend</span><span class="tb-eco-here">This site</span></span></li>
<li class="tb-vllm"><a href="https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/"><span class="tb-eco-name">vllm-boltccl</span><span class="tb-eco-role">vLLM integration</span></a></li>
<li class="tb-exo"><a href="https://boltccl.tensorsofthewall.com/projects/exo/en/latest/"><span class="tb-eco-name">exo-boltccl</span><span class="tb-eco-role">exo integration</span></a></li>
<li class="tb-rdma"><a href="https://boltccl.tensorsofthewall.com/projects/rdma/en/latest/"><span class="tb-eco-name">thunderbolt-rdma</span><span class="tb-eco-role">Linux driver</span></a></li>
</ul>
</nav>

## What you get

::::{container} tb-cards
:::{container} tb-card tb-torch

<h3>The normal distributed API</h3>

`dist.init_process_group("boltccl")` with `torchrun`, process groups and `DistributedDataParallel`. Your program keeps using `torch.distributed`.

[Overview](getting-started/overview.md)
:::

:::{container} tb-card tb-torch

<h3>Collectives and devices</h3>

Point-to-point, `broadcast`, `all_gather`, `all_reduce` (`SUM` only) and `barrier` on CPU, CUDA (Linux) and MPS (macOS) tensors.

[Supported operations](reference/supported-operations.md)
:::

:::{container} tb-card tb-torch

<h3>DDP across unlike machines</h3>

Train with `DistributedDataParallel` on CPU, CUDA and, next to a CPU or CUDA rank, MPS ranks.

[DDP guide](guides/ddp.md) · [MPS guide](guides/mps.md)
:::

:::{container} tb-card tb-torch

<h3>Built on BoltCCL</h3>

The wheel contains a statically linked libboltccl, so you do not install BoltCCL separately.

[BoltCCL documentation](https://boltccl.tensorsofthewall.com/en/latest/) · [GitHub](https://github.com/tensorsofthewall/torch-boltccl)
:::
::::

## Get started

::::{container} tb-cards
:::{container} tb-card 

<h3>Install</h3>

A platform wheel; install the matching PyTorch first.

[Installing torch-boltccl](getting-started/install.md)
:::

:::{container} tb-card 

<h3>Run a two-host all-reduce</h3>

The shortest path to a working group across two machines.

[Quickstart](getting-started/quickstart.md)
:::

:::{container} tb-card 

<h3>Train with DDP</h3>

Gradient reduction across CUDA, CPU and MPS ranks.

[DDP guide](guides/ddp.md)
:::

:::{container} tb-card 

<h3>Use a Mac GPU</h3>

What works with MPS tensors and what does not.

[MPS guide](guides/mps.md)
:::

:::{container} tb-card 

<h3>Check it is active</h3>

Confirm the job really runs on the `boltccl` backend.

[Verify the backend](guides/verify-active.md)
:::
::::

## What is supported

Only configurations that were actually exercised are listed as validated. Everything else is not supported or not claimed.

::::{container} tb-cols
:::{container}
**Validated**

- PyTorch 2.13.0 (validated; see [framework compatibility](reference/framework-compatibility.md)) and CPython 3.13 on Linux x86-64 (CPU, and CUDA with the CUDA 13 build of PyTorch) and macOS arm64 (CPU and MPS).
- A Linux CUDA host and a Mac with MPS over a direct Thunderbolt 4 link: point-to-point, `all_reduce`, `broadcast`, `all_gather` and `barrier`, in both rank orientations.
- World sizes 1 to 4, and DDP, on loopback and (on the development tree) between a CUDA and an MPS rank.
:::
:::{container}
**Not supported or not claimed**

- `SUM` is the only reduction; there is no `reduce`, `scatter`, `reduce_scatter` or `all_to_all`, and `gather` works for two-rank groups only.
- No recovery after an abort or a peer failure; recreate the process group.
- FSDP and world sizes 5 to 8 are not validated; two Linux hosts over a physical network are not part of the recorded validation.
- Other PyTorch and CPython versions are not claimed.
:::
::::

Authoritative pages: [compatibility](reference/compatibility.md), [validated configurations](project/validated-configurations.md) and [known limitations](project/limitations.md).

## Where it fits

torch-boltccl is one of three independent adapters over the [BoltCCL](https://boltccl.tensorsofthewall.com/en/latest/) runtime; the others are vllm-boltccl (vLLM) and exo-boltccl (exo). It does not depend on them and they do not depend on it. See the [ecosystem overview](project/ecosystem.md).

```{toctree}
:hidden:
:maxdepth: 2
:caption: Getting started

getting-started/overview
getting-started/install
getting-started/quickstart
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: User guide

reference/supported-operations
guides/ddp
guides/mps
reference/configuration
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Benchmarks

benchmarks/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Architecture

concepts/index
adr/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference

reference/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Troubleshooting

guides/troubleshooting
guides/verify-active
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Development

development/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Project

project/index
validation/index
```
