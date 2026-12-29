<div align="center" id="sglangtop">
<img src="https://raw.githubusercontent.com/MooreThreads/torchada/main/assets/logo.png" alt="logo" width="250" margin="10px"></img>
</div>

--------------------------------------------------------------------------------

# torchada

English | [中文](README_CN.md)

**Run your CUDA code on Moore Threads GPUs — zero code changes required**

torchada is an adapter that makes [torch_musa](https://github.com/MooreThreads/torch_musa) (Moore Threads GPU support for PyTorch) compatible with standard PyTorch CUDA APIs. Import it once, and your existing `torch.cuda.*` code works on MUSA hardware.

## Why torchada?

Many PyTorch projects are written for NVIDIA GPUs using `torch.cuda.*` APIs. To run these on Moore Threads GPUs, you would normally need to change every `cuda` reference to `musa`. torchada eliminates this by automatically translating CUDA API calls to MUSA equivalents at runtime.

On torch_musa releases before `2.11.0.post2`, the `log` / `log_` overrides use the input tensor's device and its current stream, even when another GPU is current; the caller's current device is restored after dispatch. From `2.11.0.post2` on, the vendor kernels provide those operators and torchada installs no override.

## Prerequisites

- **torch_musa**: You must have [torch_musa](https://github.com/MooreThreads/torch_musa) installed (this provides MUSA support for PyTorch)
- **Moore Threads GPU**: A Moore Threads GPU with proper driver installed

The reference stack is the MUSA 5.2.0 stack the vLLM-MUSA v0.32.0-dev line pins:

| Component | Version |
|-----------|---------|
| PyTorch and torch_musa | `2.13.0.post1+musa5.2.0` |
| Python | 3.12 — the torch 2.13 MUSA wheels are `cp312` only |
| MUSA SDK | 5.2.0 |
| GPU | MTT S5000 (`mp_31`) |

Older torch_musa 2.9 and 2.11 releases are covered by the version gates below;
each shim installs only on the releases that still need it.

## Installation

```bash
pip install torchada

# Or install from source
git clone https://github.com/MooreThreads/torchada.git
cd torchada
pip install -e .
```

## Quick Start

```python
import torchada  # ← Add this one line at the top
import torch

# Your existing CUDA code works unchanged:
x = torch.randn(10, 10).cuda()
print(torch.cuda.device_count())
torch.cuda.synchronize()
```

That's it! Supported `torch.cuda.*` APIs are automatically redirected to `torch.musa.*`.

## What Works

| Feature | Example |
|---------|---------|
| Device operations | `tensor.cuda()`, `model.cuda()`, `torch.device("cuda")` |
| Tensor factories | `torch.zeros(..., device="cuda")`, `torch.asarray(..., device="cuda")`, the `*_like` family |
| Memory management | `torch.cuda.memory_allocated()`, `empty_cache()`, `torch.cuda.memory.*`, CUDA memory-pool APIs |
| Synchronization | `torch.cuda.synchronize()`, `Stream`, `Event`, `torch.cuda.streams` |
| Mixed precision | `torch.amp.autocast()`, legacy `torch.autocast()`, `torch.cuda.amp.autocast()`, `GradScaler()` |
| CUDA Graphs | `torch.cuda.CUDAGraph`, `torch.cuda.graph()`, executable rotation for deep models |
| CUDA Runtime | `torch.cuda.cudart()` → uses MUSA runtime, `torch._C._cuda_getCurrentRawStream` and inductor `_C` shims, `torch.cuda.current_blas_handle()`, pooled-workspace clearing |
| Profiler | `ProfilerActivity.CUDA` → uses PrivateUse1 |
| Custom Ops | `Library.impl(..., "CUDA")` → PrivateUse1; `torch.library.infer_schema` / `custom_op` accept `torch.device` annotations |
| Distributed | `dist.init_process_group(backend='nccl')` → uses MCCL |
| torch.compile | Inductor, AOT-cacheable factory wrappers, FX `device` builtin, `torch.cuda._get_device_index` |
| C++ Extensions | `CUDAExtension`, `BuildExtension`, in-place source porting, stable-ABI shims |
| FlexAttention | `torch.nn.attention.flex_attention` works on MUSA |
| C++ nvJPEG porting | nvJPEG source and build settings → MTJPEG |
| ctypes Libraries | `ctypes.CDLL` with CUDA function names → MUSA equivalents |
| Unified Accelerator API | `torch.accelerator.empty_cache()`, `memory_stats()`, `get_memory_info()`, `Stream`, `Event`, ... |
| FlashAttention providers | `flash_attn_interface` redirection, plus `only_qv` and `_flash_attn_forward` shims |
| Rotary embedding | `torchada.apply_rope_inplace()` joint in-place RoPE, patched into SGLang-Omni's fused-RoPE provider |
| Triton CUDA Extra | `tl.extra.cuda` → `tl.extra.musa` compatibility on MUSA |
| Triton Fused MoE | Triton 3.2.0 MTT S5000 tuning configs for vLLM and SGLang |
| MUSA operator fixes | Asynchronous `isfinite` (always); float64 `log_` and `mm`/`bmm` `out_dtype=` where the vendor release still needs them — see [torch_musa compatibility](#torch_musa-compatibility) |

## torch_musa Compatibility

Some patches exist only because a particular torch_musa release was missing a kernel
or had a broken one. Each of those is version-gated: it installs itself only on the
releases that need it and steps aside on the release that fixes the problem, so
nothing has to be configured when the underlying stack moves.

On the reference stack every release-gated shim is skipped: the four legacy
`< 2.11.0.post2` overrides, the `out_dtype` wrapper, and the stable-ABI backport that
torch 2.11 and newer make unnecessary. The installed releases carry the kernel fixes
(`2.11.0.post2` and `2.13.0`), and the box header's always-on declarations still apply
to every stable translation unit. The rows marked `Yes` still apply, the
`torch.cuda.streams` one only when `torch_musa.core.stream` is importable. The legacy
shims stay in the wheel for stacks pinned to an older torch_musa.

| Shim | Installed when | On 2.13 | What it does |
|------|----------------|----------|--------------|
| float64 in-place `Tensor.log_` | torch_musa < `2.11.0.post2` | No | Reuses the supported out-of-place `log` and writes the result back, preserving the in-place contract |
| Compiled `multinomial` / `log` / `log_` | torch_musa < `2.11.0.post2` | No | MUSA `PrivateUse1` operator overrides in torchada's JIT-built C++ extension, replay-safe under CUDA graph capture |
| Inductor MUSA template heuristics | torch_musa < `2.11.0.post2` | No | Fills the `musa` keys of Inductor's template-heuristic registry from the CUDA entries |
| `torch.accelerator` memory APIs | torch_musa < `2.11.0.post2` | No | Routes `empty_cache()` / `memory_stats()` / ... to `torch.musa`, because the pre-release dispatch was broken |
| `torch.mm` / `torch.bmm` `out_dtype=` | torch_musa < `2.13.0` | No | Reuses the plain overloads and accumulates in fp32; a runtime probe decides per process whether the native overload is healthy |
| Asynchronous `torch.isfinite` | Always, on MUSA float tensors | Yes | Evaluates `abs() < inf` on float16/bfloat16/float32/float64 tensors, because ATen's composite runs a boolean `mul` that blocks the host until the device queue drains. Other dtypes keep the original operator |
| libtorch stable-ABI headers | torch < 2.11 on MUSA | No | Backports the `torch::stable` accessors that torch_musa's 2.9 snapshot omits, so vLLM and SGLang stable kernels build |
| `torch.cuda.streams` module path | MUSA, whenever `torch_musa.core.stream` is importable | Yes, if importable | Exposes it as `torch.cuda.streams`, which the PyTorch 2.11 Dynamo guards resolve |

The `out_dtype` wrapper is installed **below `torch_musa 2.13.0`** and nothing is
installed from `2.13.0` on, so a `2.13.0.post1+musa5.2.0` call reaches the native
overloads without torchada's runtime probe. The native path was measured on MTT
S5000 during the vLLM-MUSA v0.32.0-dev upgrade: `torch.mm` and `torch.bmm` with
`out_dtype=torch.float32` on bf16 and fp16 inputs return non-zero results with a
maximum relative error of about `1e-7` against the fp32 product. That measurement
covers those builds and cases. The shim stays for pre-2.13 stacks, where the overload
was measured broken on `2.11.0.post1+musa5.2.0` (`mm` wrote zeros, `bmm` wrote wrong
values).

On those older stacks the gate only decides whether a Python wrapper sits in front of
`torch.mm`/`torch.bmm`; correctness is decided per process by the runtime probe, which
forwards to a healthy overload and emulates a broken one - so a fix backported into
`2.12.x` is picked up automatically. An unknown or unparsable `__version__` ranks
lowest and therefore stays armed.

**Not covered:** builds whose binding has no `*_Dtype` overload keep raising on `out_dtype=`. That is
the binding's contract, not a defect torchada repairs, so CUDA parity for that case is out of scope.

## Examples

### Mixed Precision Training

```python
import torchada
import torch

model = MyModel().cuda()
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    output = model(data.cuda())
    loss = criterion(output, target.cuda())

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### Distributed Training

```python
import torchada
import torch.distributed as dist

# 'nccl' is automatically mapped to 'mccl' on MUSA
dist.init_process_group(backend='nccl')
```

### CUDA Graphs

```python
import torchada
import torch

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(cuda_graph=g):  # cuda_graph= keyword works on MUSA
    y = model(x)
```

To dump MUSA graph dot files for debugging, set
`TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH` before running your program. torchada will
call `enable_debug_mode()` before each graph capture and `debug_dump(path)` after
the capture completes:

```bash
TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH=./graph_dumps \
python serve.py
```

The value is a dump directory. torchada creates it if needed and writes
timestamped files such as `graph_1783512345678900000.dot` inside it, so
repeated captures do not overwrite one another.

Deep models get a second transparent fix. The MUSA driver caps the number of live
graph *executables* per process (~2048), and piecewise CUDA graphs instantiate
`capture_sizes * num_layers` of them, so models deeper than roughly 40 layers used to
exceed the cap and could not use piecewise graphs at all. torchada keeps every
captured *template* alive, LRU-caps the live executables (1900 by default), and
re-instantiates an evicted graph's executable from its template on the next replay,
which costs about 0.3 ms and needs no forward re-run. It is zero-cost until the cap
is exceeded, and can be tuned or disabled through the
[environment variables](#environment-variables) below.

### torch.compile

```python
import torchada
import torch

compiled_model = torch.compile(model.cuda(), backend='inductor')
```

Tensor factory calls such as `torch.zeros(..., device="cuda")`,
`torch.asarray(..., device="cuda")`, and the `*_like` family also translate
explicit CUDA devices to MUSA. The factory wrappers remain compatible with
CUDA Graph capture and `torch.compile` AOT caching. The patched
`torch.device(...)` also remains usable from TorchScript.

Device metadata saved after importing torchada can also be restored with
`torch.load(..., weights_only=True)`: torchada registers its device constructor
with PyTorch's safe-global allowlist when that API is available. Unrelated custom
checkpoint classes still require their own explicit allowlisting.

Three automatic patches plus one opt-in patch keep compiled code working end to end:

- `torch.cuda._get_device_index` is mapped to its MUSA counterpart, which is what
  TorchDynamo calls to model `torch.cuda.device(...)`. Without it, compiling a
  function that opens a device context raises `AttributeError: module 'torch_musa'
  has no attribute '_get_device_index'`.
- The patched `torch.device` is registered as the FX `device` builtin, so a
  `GraphModule` holding a device constant still binds the name `device` and runs with
  the `eager` and `aot_eager` backends. (Inductor executes its own generated code, so
  it is unaffected either way.)
- `MUSA_VISIBLE_DEVICES` is authoritative and mirrored to `CUDA_VISIBLE_DEVICES`; when
  only the CUDA variable is set, it is copied to the MUSA variable. Inductor's autotune
  subprocess reads the MUSA variable.
- TorchDynamo specializes `Tensor.is_cuda` to `device.type == "cuda"`, which bypassed
  torchada's eager patch and made compiled code see `False` on MUSA. torchada reports
  `True` inside compiled code too, matching eager; without it, CUDA code that asserts
  `tensor.is_cuda` (e.g. Transformer Engine's `prepare_forward`) fails while tracing.
  This is opt-in via `TORCHADA_DYNAMO_TENSOR_IS_CUDA=1` (default off), because it
  changes what every compiled graph sees.

On torch_musa releases before `2.11.0.post2`, missing `musa` entries in Inductor's
matmul template-heuristic registry are filled in from the CUDA entries; newer releases
register their own and torchada leaves them alone.

### Triton Fused MoE Tuning

torchada bundles Triton 3.2.0 fused-MoE configurations tuned on MTT S5000 for
vLLM and SGLang. The bundled set includes BF16, FP8 W8A8, and shared-expert
shapes, plus a consistent up/down-projection layout for JoyAI-LLM-Flash. Tuning
results are environment-specific; use custom configurations for other Triton,
hardware, or workload combinations.

On import, torchada points SGLang and vLLM to the bundled configurations through
`SGLANG_MOE_CONFIG_DIR` and `VLLM_TUNED_CONFIG_FOLDER`. Existing environment
values are never overwritten, so set either variable before importing torchada
to use custom configurations.

The tables are generated rather than typed. `ci/shapes.json` and `ci/models.json`
next to `tune_moe.py` record the kernel shape, the bucket, and the configuration each
bucket is pinned to; `tune_moe.py --config .../ci/shapes.json --materialize
--merge-configs` re-derives the rows without a GPU, and
`tests/test_tune_moe_recipe.py` asserts the result matches the shipped table row for
row and key for key. `--merge-configs` keeps every row a run did not measure, so a
change shows up as a reviewable diff. See [docs/tune_triton_moe.md](docs/tune_triton_moe.md)
for the tuning and benchmarking tool itself.

### FlashAttention Providers (SGLang, vLLM-Omni)

When the MUSA `flash_attn_interface` package is available, torchada redirects
`sgl_kernel.flash_attn` imports to it. For legacy MUSA FA3 entry points whose
signature cannot accept the newer SGLang `only_qv` keyword, the wrapper drops
only that keyword; implementations that natively accept it are left unchanged.

torchada also provides `flash_attn_interface._flash_attn_forward` when the provider
exposes the public output+softmax-LSE API but not that private symbol. vLLM-Omni's
Ring Attention imports the private name because it needs the LSE for partial-attention
accumulation, and its FA3 availability probe evaluates false without it. The shim is a
thin adapter over `flash_attn_func(..., return_softmax_lse=True)`, returns `None` for
the dropout-only auxiliary values the public inference API cannot supply, and fails
closed if the provider does not return both output and LSE. A provider that ships its
own `_flash_attn_forward` is left untouched.

### SGLang-Omni Joint RoPE

`torchada.apply_rope_inplace()` applies rotary position embedding to query and key
tensors in place on MUSA:

```python
torchada.apply_rope_inplace(query, key, cos_sin_cache, positions, *, is_neox, rope_dim=0)
```

It reuses each token's cosine and sine values across all query and key heads,
supports FP16/BF16/FP32 activations and caches, INT32/INT64 positions, NeoX and
interleaved layouts, partial-rotary views, and MUSA graph replay. Every position must
be in `[0, cos_sin_cache.size(0))`; `rope_dim` defaults to `cos_sin_cache.size(-1)`.

When SGLang-Omni's fused-RoPE module (`sglang.kernels.ops.attention.rope`) is loaded,
torchada installs the provider as that module's `apply_rope_inplace`, which is what
`CUDAOmniPlatform.get_joint_rope_inplace_kernel()` imports. Importing torchada does not
import SGLang; the hook covers both an already-imported and a later-imported module.
SGLang core's own `RotaryEmbedding` dispatch is unchanged.

### Transformer Engine

Transformer Engine gates FlashAttention-2 on the NVIDIA SM level: a compute capability
below `(8, 0)` turns it off, and `head_dim > 192` needs `(8, 0)`, `(9, 0)`, `(10, 0)` or
`(12, 0)`. A MUSA device reports `(3, 1)`, so FA2 is never selected - including the MUSA
flash-attn kernels that handle head_dim up to 256.

torchada keeps `torch.cuda.get_device_capability()` truthful and overrides the level only
inside Transformer Engine's attention-backend module, through a small table scoped to
that consumer (`(3, 1)` -> `(8, 0)`):

```python
import torchada            # before transformer_engine
import transformer_engine.pytorch
```

`TORCHADA_TRANSFORMER_ENGINE_FA2=0` opts out. Nothing else in Transformer Engine changes:
quantization and FlashAttention-3 read the real `(3, 1)`, and FusedAttention stays off
because the MUSA build returns `No_Backend` from `nvte_get_fused_attn_backend()`.

### Building C++ Extensions

```python
import torchada  # Must import before torch.utils.cpp_extension
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

# Standard CUDAExtension works — torchada handles CUDA→MUSA translation.
ext = CUDAExtension("my_ext", sources=["kernel.cu"])
```

If an extension uses nvJPEG, keep its existing CUDA build settings:

```python
jpeg_ext = CUDAExtension(
    "jpeg_ext",
    sources=["decode.cu"],
    libraries=["nvjpeg"],
    define_macros=[("NVJPEG_FOUND", "1")],
)
```

On MUSA, `BuildExtension` ports project-local C/C++/CUDA source and header
contents **in place**. Original `.cu`/`.cuh` names and paths are preserved and
no `<dir>_musa` mirror is created; native `.mu`/`.muh` files and non-source
files are left unchanged. Because eligible source files are rewritten during
the build, use a clean or disposable checkout when the original CUDA contents
must be preserved. A symlinked portable source or header is refused only when
it resolves outside every directory this build ports, since porting rewrites
the link's target and must not reach a file the build does not own. A link into
another include root of the same project - a header tree shared between a JIT
and an AOT root, as in SGLang's `kernels/jit/include` - is ported through its
target exactly once and the link is kept.

The porter translates CUDA architecture guards together with their thresholds
and preserves already-correct CUDA-to-MUSA mapping defines that would otherwise
collapse into self-references. It also maps canonical `nvjpeg*`/`NVJPEG*`
symbols and exact `nvjpeg.h` includes to MTJPEG, plus `libraries=["nvjpeg"]` to
`mtjpeg` and `NVJPEG_FOUND` to `MTJPEG_FOUND` on MUSA. CUDA builds keep their
original settings.

torchada also provides compatibility headers and source porting for the
libtorch stable-ABI kernels used by recent vLLM and SGLang releases on
torch_musa 2.9. The patched `torch.utils.cpp_extension.include_paths()` exposes
the compatibility include directory on MUSA. Custom stable-ABI builds should
add `stable_compat_include_dir()` explicitly, and kernels that use `TORCH_BOX`
must force-include the path returned by `stable_compat_box_header()`. Both
helpers are available from `torchada.utils.cpp_extension`. Every header in that
directory that newer torch_musa also ships (`torch/csrc/stable/macros.h`,
`torch/csrc/stable/device.h`, `torch/headeronly/core/Dispatch.h`) defers to
torch_musa's own copy on torch 2.11 and newer, so the directory may come before
or after torch_musa's include directories. The torch_musa 2.9
header backport runs lazily and best-effort at MUSA extension
build time on torch 2.9; read-only headers are left unchanged. Torch 2.11 and
newer provide the stable ABI directly, so the backport is skipped. A plain
`import torchada` does not modify PyTorch or torch_musa headers.

A ported stable-ABI kernel that calls ATen's `TORCH_CHECK`, or streams a
`ScalarType` into the message, keeps compiling on torch 2.13, whose stable surface
exposes neither: the always-on part of `torchada_stable_box.h` declares both, and
every stable translation unit force-includes it.

In-place CUDA-to-MUSA porting protects system include roots by default. Set
`TORCHADA_EXCLUDE_DIRS` to add excluded roots for your environment. Entries may
be directory paths or directory names and are separated by the platform path
separator; commas are also accepted. A name matches a complete path component,
so `TORCHADA_EXCLUDE_DIRS=torch_musa` excludes `/home/torch_musa` without the
full path. Explicit source directories remain eligible for porting even when
they are below an excluded root.

### Direct-JIT compatibility headers

JIT kernels that compile CUDA-spelled source directly and bypass Torchada's
source-porting pass can add the compatibility include directory explicitly.

The loader determines whether source porting happens:

| Loader | CUDA source porting | Needs `cuda_compat_include_dir()` |
|---|---|---|
| `torchada.utils.cpp_extension.load_inline` | Yes | No |
| `torch.utils.cpp_extension.load_inline` | No | Yes |
| `tvm_ffi.cpp.load_inline` | No | Yes |

Existing code that imports the Torchada wrapper stays unchanged:

```python
from torchada.utils.cpp_extension import load_inline

load_inline(
    name="my_kernel",
    cpp_sources=existing_cpp_sources,
    cuda_sources=existing_cuda_sources,
    functions=existing_functions,
)
```

For a direct JIT, keep the existing source and functions and add one include
path. The only required change to the `tvm_ffi` path used by SGLang is:

```python
import tvm_ffi.cpp
from torchada.cuda_compat import cuda_compat_include_dir

tvm_ffi.cpp.load_inline(
    name="my_kernel",
    cuda_sources=existing_cuda_sources,
    functions=existing_functions,
    extra_include_paths=[cuda_compat_include_dir(), *existing_include_paths],
)
```

Use a stable, project-unique extension name in production code. No other
`tvm_ffi.cpp.load_inline` changes are required.

If code uses upstream `torch.utils.cpp_extension.load_inline` directly, it also
needs the same extra include path because it does not pass through the Torchada
wrapper. Keep `cuda_compat_include_dir()` before any CUDA toolkit include
directory.
It is not added to `include_paths()` automatically because that would let
CUDA-named compatibility headers shadow normal CUDA extension builds.

The directory contains CUDA-named forwarding headers for runtime, driver,
profiler, typedef, BF16, FP16, FP8, FP4, and cuBLAS code. For example, a direct
`mcc` compile can use:

```bash
CUDA_COMPAT_INCLUDE="$(python -c 'from torchada.cuda_compat import cuda_compat_include_dir; print(cuda_compat_include_dir())')"
mcc -x musa -std=c++20 -I"$CUDA_COMPAT_INCLUDE" -c kernel.mu -o kernel.o
```

TensorMap and TMA are not part of this compatibility surface because MUSA does
not provide the corresponding types or entry points. Keep those kernels behind
their CUDA architecture guards.

Porting reaches nested PyTorch headers as well: both `<torch/cuda.h>` and
`"torch/cuda.h"` become `torch/musa.h`, while project-local names such as
`decode_jpegs_cuda.h` are left alone.

For stable-ABI kernels, porting also rekeys `STABLE_TORCH_LIBRARY_IMPL(<namespace>,
CUDA, ...)` to the `PrivateUse1` dispatch key for any namespace and any whitespace
layout, including multiline macro invocations, and maps the stable-ABI CUDA stream
helpers (`aoti_torch_get_current_cuda_stream`, `torch_set_current_cuda_stream`,
`torch_get_cuda_stream_from_pool`, `torch_cuda_stream_synchronize`) plus the BLAS
handle accessors to their MUSA equivalents.

`include_paths()` and `library_paths()` follow PyTorch's 2.6+ signature, positionally
and by keyword. This matters whenever `TORCHINDUCTOR_CACHE_DIR` is cold: Inductor's
C++ builder calls both helpers for CPU kernels too, and the older MUSA-aware
signatures raise there, which made a plain CPU `torch.compile` fail after
`import torchada`.

The C++ operator-override extension is JIT-built on first use. torchada builds it
under its own `flock`, so a `lock` file left behind by a process killed mid-build no
longer makes every later `import torchada` block forever in the JIT loader's
`FileBaton`, and concurrent imports compile once instead of racing. If `flock` is
unavailable (some NFS mounts), torchada warns and falls back to torch's original
behaviour.

### MUSA Architectures

`torchada.arch` holds the MUSA architecture table and resolves the archs a build
compiles for. Build scripts that already use `arch` for the CPU architecture import it
under another name:

```python
from torchada import arch as musa_arch

archs = musa_arch.target_archs(env=("MTGPU_TARGET", "TORCH_MUSA_ARCH_LIST"))
musa_arch.arch_flags(archs)       # ["--offload-arch=mp_31"]: mcc flags for JIT builds
musa_arch.torch_arch_list(archs)  # "31": the TORCH_MUSA_ARCH_LIST value for MUSAExtension
musa_arch.cache_tag(archs)        # "mp31_mu50200" with torch.version.musa "50200" (MUSA 5.2.0)
archs[0].fp8                      # True: read from the table row
```

`musa_arch.ARCHS` is the table: the archs torchada's consumers build for and validate
against. It lists `mp_31` (MTT S5000, with FP8 conversion and FP8 MMA and without FP4
conversion or FP4 MMA) and `mp_32` (MTT S6000, with both FP8 and FP4 conversion and
MMA). A `MusaArch` is identified by its compute capability alone, so
`MusaArch(3, 1) in ARCHS` and `MusaArch(3, 2) in ARCHS`; an arch without a row is still
a valid compile target, with every feature `False`.

`target_archs(env, *, default="mp_31", check_device=False)` returns the archs,
de-duplicated and sorted:

1. The first variable in `env` with a non-empty value decides, and later ones are not
   read. Its value is split on `;` and whitespace; each token is `mp_XY`, `mpXY`, `X.Y`
   or `XY`. A malformed token, or a value with no token, raises `ValueError`.
2. Otherwise the arch of every visible device: read in process when MUSA is already
   initialized, else from `musaInfo` (on `PATH`, else in `bin/` of torchada's
   `CUDA_HOME`: `$MUSA_HOME`, else `/usr/local/musa` or `/opt/musa`), once per process.
3. Otherwise `default`.

With `check_device=True`, meant for JIT builds, every visible device's arch must be in
the result, else `RuntimeError`, because a kernel built for another arch does not launch
there (`musaErrorInvalidDeviceFunction`). The check runs only when MUSA is already
initialized in the process: it never initializes MUSA and never starts a subprocess.

Each variable keeps its owner's form: `MTGPU_TARGET=mp_31` (one arch),
`TORCH_MUSA_ARCH_LIST="31;32"` (torch_musa), `MATE_MUSA_ARCH_LIST="3.1 3.2"` (MATE).
torchada's own operator-override extension resolves with `env=("MTGPU_TARGET",)` and no
device check, and builds in `torchada_cpp_ops/<cache_tag>/` under torch_musa's
extension root, so builds for different archs or MUSA toolkits never share a directory.
The stale-`lock` recovery above runs inside that sub-directory.

### Custom Ops

```python
import torchada
import torch

my_lib = torch.library.Library("my_lib", "DEF")
my_lib.define("my_op(Tensor x) -> Tensor")
my_lib.impl("my_op", my_func, "CUDA")  # Works on MUSA!
```

For the `bitsandbytes` library, native `CUDA` kernels remain registered on CUDA:
its CUDA shared-library entry points cannot consume MUSA tensors. PyTorch selects
bitsandbytes' own PrivateUse1 implementation if provided, or its ATen composite
implementation otherwise. This does not provide kernels missing from both backends.

To override ATen operators at the C++ level on the `PrivateUse1` dispatch key
instead, see [docs/custom_musa_ops.md](docs/custom_musa_ops.md).

### Profiler

```python
import torchada
import torch

# ProfilerActivity.CUDA works on MUSA
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
) as prof:
    model(x)
```

### ctypes Library Loading

```python
import torchada
import ctypes

# Load MUSA runtime library with CUDA function names
lib = ctypes.CDLL("libmusart.so")
func = lib.cudaMalloc  # Automatically translates to musaMalloc

# Works with MCCL too
nccl_lib = ctypes.CDLL("libmccl.so")
func = nccl_lib.ncclAllReduce  # Automatically translates to mcclAllReduce
```

### Unified Accelerator API (`torch.accelerator`)

`torch.accelerator` is PyTorch's unified backend-agnostic entry point. Its API
surface is expanding across PyTorch releases, so APIs such as `empty_cache()`,
`memory_stats()`, `Stream`, and `Event` are not yet present in torch 2.7 even
though they exist on `torch.musa`. torchada wraps `torch.accelerator` so code
written against the newer unified API works today:

```python
import torchada
import torch

# APIs that exist in torch 2.7 keep their official implementation
torch.accelerator.is_available()
torch.accelerator.device_count()

# APIs missing from torch 2.7 transparently fall back to torch.musa
torch.accelerator.empty_cache()
torch.accelerator.memory_allocated()
torch.accelerator.memory_stats()
torch.accelerator.get_memory_info()
torch.accelerator.manual_seed(42)
s = torch.accelerator.Stream()
e = torch.accelerator.Event()

# Patched to delegate to torch.musa.synchronize() (the default MUSA
# implementation does not support synchronizing all streams on a device)
torch.accelerator.synchronize()

# Context managers for forward compatibility with PyTorch 2.9+
with torch.accelerator.device_index(0):
    ...
with torch.accelerator.stream(torch.musa.Stream()):
    ...
```

**Forward compatibility:** The wrapper prefers the real `torch.accelerator`
implementation and only falls back to `torch.musa` when an attribute is
missing. The exception is torch_musa releases before `2.11.0.post2`, where
known-broken accelerator memory APIs are forced through `torch.musa`. Starting
with `2.11.0.post2`, the fixed official implementations are used automatically.

## Environment Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `TORCHADA_PLATFORM` | auto-detect | Force platform detection: `cuda`, `musa`, or `cpu` |
| `TORCHADA_FORCE_CUDA_AVAILABLE` | unset | `1` makes `torch.cuda.is_available()` report `torch.musa.is_available()` |
| `TORCHADA_TRANSFORMER_ENGINE_FA2` | `1` | `0` keeps Transformer Engine's FlashAttention-2 selection on the real MUSA capability. See [Transformer Engine](#transformer-engine) |
| `TORCHADA_DYNAMO_TENSOR_IS_CUDA` | unset | `1` (set before `import torchada`) makes compiled code see `Tensor.is_cuda == True` on MUSA, matching eager; opt-in because it changes every compiled graph. See [torch.compile](#torchcompile) |
| `TORCHADA_EXCLUDE_DIRS` | unset | Extra include roots excluded from in-place source porting |
| `TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH` | unset | Directory for MUSA graph `.dot` dumps |
| `TORCHADA_GRAPH_ROTATION` | `1` | `0` disables CUDA-graph executable rotation |
| `TORCHADA_GRAPH_EXEC_CAP` | `1900` | Live graph-executable cap per process |
| `TORCHADA_GRAPH_AUTOPROBE` | `0` | `1` probes the driver's real executable cap at startup |
| `TORCHADA_GRAPH_EXEC_MARGIN` | `128` | Margin kept below the probed cap |
| `TORCHADA_CPP_OPS_VERBOSE` | `0` | `1` prints the C++ operator-override build log |
| `TORCHADA_DEBUG_CPP_OPS` | `0` | `1` logs operator-override calls |
| `TORCHADA_DISABLE_OP_OVERRIDE_<OP_NAME>` | unset | `1` disables one operator override, e.g. `TORCHADA_DISABLE_OP_OVERRIDE_log=1` |
| `MTGPU_TARGET` | visible devices, else `mp_31` | One arch, e.g. `mp_31`, for torchada's operator-override build |
| `TORCH_MUSA_ARCH_LIST` | unset | torch_musa's `MUSAExtension` arch list, e.g. `31;32`; not read by torchada, rendered by `torchada.arch.torch_arch_list()` |

## Platform Detection

```python
import torchada
from torchada import detect_platform, Platform

platform = detect_platform()
if platform == Platform.MUSA:
    print("Running on Moore Threads GPU")
elif platform == Platform.CUDA:
    print("Running on NVIDIA GPU")

# Or use torch.version-based detection
def is_musa():
    import torch
    return hasattr(torch.version, 'musa') and torch.version.musa is not None
```

## Performance

torchada uses aggressive caching to minimize runtime overhead. The numbers below are
the checked-in `benchmarks/benchmark_history.json` measurement for torchada 0.1.122
(2026-10-09, MTT S5000, PyTorch and torch_musa `2.11.0.post2+musa5.2.0`), as median
per-call overhead:

| Operation | Overhead |
|-----------|----------|
| `torch.cuda.Stream` (attribute access) | ~170ns |
| `torch.cuda.Event` (attribute access) | ~170ns |
| `_translate_device('cuda')` | ~180ns |
| `torch.cuda.device_count()` | ~200ns |
| `torch.backends.cuda.is_built()` | ~260ns |

For comparison, a typical GPU kernel launch takes 5,000-20,000ns, so the patching
overhead is negligible for real-world applications.

These are the newest checked-in numbers and were measured on the previous
`2.11.0.post2+musa5.2.0` stack; the `2.13.0.post1` stack reuses the same hot-path
wrappers and has no checked-in row yet.

Operations with inherent costs (runtime calls, object creation) take 400-600ns and
cannot be optimized further without changing behavior.

The 0.1.94 entry in the same file, measured on torch_musa 2.7.1, reports ~120-160ns
for the same fast paths.

## Known Limitation

**Device type string comparisons fail on MUSA:**

```python
device = torch.device("cuda:0")  # On MUSA, this becomes musa:0
device.type == "cuda"  # Returns False!
```

**Solution:** Use `torchada.is_gpu_device()`:

```python
import torchada

if torchada.is_gpu_device(device):  # Works on both CUDA and MUSA
    ...
# Or: device.type in ("cuda", "musa")
```

**`torch.cuda.is_available()` returns `False` on MUSA:**

```python
device = "cuda" if torch.cuda.is_available() else "cpu"  # silently picks the CPU on MUSA
```

This is intentional: it lets a project tell the two platforms apart. Use
`torchada.is_musa_platform()`, or the `has_gpu()` pattern in
[examples/migrate_existing_project.md](examples/migrate_existing_project.md#important-note-on-gpu-detection),
when you need to know whether a GPU is present.

For a project that is written for CUDA only and cannot be modified for MUSA, set
`TORCHADA_FORCE_CUDA_AVAILABLE=1` **before importing torchada**.
`torch.cuda.is_available()` then reports `torch.musa.is_available()`:

```bash
TORCHADA_FORCE_CUDA_AVAILABLE=1 python serve.py
```

```python
import torchada
import torch

torch.cuda.is_available()  # True on a MUSA GPU
device = torch.device("cuda")  # translated to musa
```

Only that single attribute changes. `torch.cuda.device_count()`,
`torch.cuda.get_device_name()`, `torch.cuda.memory_*()`, and the rest are
already redirected to `torch.musa` in both modes, and
`torchada.detect_platform()` still reports `Platform.MUSA`. The variable is read
once, when the patches are applied, so set it in the environment (or in
`os.environ`) before torchada is imported.

## Selected API Reference

| Function | Description |
|----------|-------------|
| `detect_platform()` | Returns `Platform.CUDA`, `Platform.MUSA`, or `Platform.CPU` |
| `is_musa_platform()` | Returns True if running on MUSA |
| `is_cuda_platform()` | Returns True if running on CUDA |
| `is_gpu_device(device)` | Returns True if device is CUDA or MUSA |
| `apply_rope_inplace(query, key, cos_sin_cache, positions, *, is_neox, rope_dim=0)` | Joint in-place RoPE on MUSA, used by SGLang-Omni's fused-RoPE provider |
| `CUDA_HOME` | Path to CUDA/MUSA installation |
| `cuda_to_musa_name(name)` | Convert `cudaXxx` → `musaXxx` |
| `nccl_to_mccl_name(name)` | Convert `ncclXxx` → `mcclXxx` |
| `cublas_to_mublas_name(name)` | Convert `cublasXxx` → `mublasXxx` |
| `curand_to_murand_name(name)` | Convert `curandXxx` → `murandXxx` |
| `arch.target_archs(env)` | MUSA archs to compile for: first set variable in `env`, else visible devices, else `mp_31` |
| `arch.arch_flags(archs)` | mcc `--offload-arch=mp_XY` flags |
| `arch.torch_arch_list(archs)` | `TORCH_MUSA_ARCH_LIST` value, e.g. `31;32` |
| `arch.cache_tag(archs)` | Build-directory component for the archs and MUSA toolkit |
| `arch.ARCHS` / `arch.MusaArch` | The MUSA arch table and its entries (`name`, `capability`, `fp8`, `fp4`) |

**Note**: `torch.cuda.is_available()` is intentionally NOT redirected by default — it returns `False` on MUSA. This allows proper platform detection. Set `TORCHADA_FORCE_CUDA_AVAILABLE=1` before importing torchada to have it report `torch.musa.is_available()` instead (see [Known Limitation](#known-limitation)). For GPU availability checks, see the `has_gpu()` pattern in [examples/migrate_existing_project.md](examples/migrate_existing_project.md#important-note-on-gpu-detection).

**Note**: The name conversion utilities are exported for manual use, but `ctypes.CDLL` is automatically patched to translate function names when loading MUSA libraries.

## C++ Extension Symbol Mapping

When building C++ extensions, torchada automatically translates CUDA symbols to MUSA:

| CUDA | MUSA |
|------|------|
| `cudaMalloc` | `musaMalloc` |
| `cudaStream_t` | `musaStream_t` |
| `cublasHandle_t` | `mublasHandle_t` |
| `at::cuda` | `at::musa` |
| `c10::cuda` | `c10::musa` |
| `#include <cuda/*>` | `#include <musa/*>` |
| `#include <torch/cuda.h>` | `#include <torch/musa.h>` |
| `__CUDA_ARCH__ < 800` | `__MUSA_ARCH__ < 220` |
| `nvjpeg.h`, `nvjpeg*`, `NVJPEG*` | `mtjpeg.h`, `mtjpeg*`, `MTJPEG*` |
| `libraries=["nvjpeg"]` | `libraries=["mtjpeg"]` |
| `NVJPEG_FOUND` | `MTJPEG_FOUND` |
| `aoti_torch_get_current_cuda_stream`, `torch_cuda_stream_synchronize`, ... | MUSA stream helpers |
| `STABLE_TORCH_LIBRARY_IMPL(<namespace>, CUDA, ...)` | `STABLE_TORCH_LIBRARY_IMPL(<namespace>, PrivateUse1, ...)` |
| `cudaGridDependencySynchronize()`, `cudaTriggerProgrammaticLaunchCompletion()` | `((void)0)` — no-ops, since MUSA has no equivalent |

Programmatic dependent launch is the one CUDA feature torchada deliberately maps to a
no-op rather than an equivalent: the two calls become `((void)0)` so kernels that use
them still build and run.

See `src/torchada/_mappings/` for 400+ mapping rules grouped by API domain (ATen,
c10, cuBLAS, CUDA runtime and driver, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NCCL,
nvJPEG, libtorch-stable, FlashInfer, cutlass, thrust, ...).
`src/torchada/_mapping.py` remains the compatibility aggregation entry point.

## Integrating torchada into Your Project

### Step 1: Add Dependency

```
# pyproject.toml or requirements.txt
torchada>=0.1.122
```

### Step 2: Conditional Import

```python
# At your application entry point
def is_musa():
    import torch
    return hasattr(torch.version, "musa") and torch.version.musa is not None

if is_musa():
    import torchada  # noqa: F401

# Rest of your code uses torch.cuda.* as normal
```

### Step 3: Extend Feature Flags (if applicable)

```python
# Include MUSA in GPU capability checks
if is_nvidia() or is_musa():
    ENABLE_FLASH_ATTENTION = True
```

### Step 4: Fix Device Type Checks (if applicable)

```python
# Instead of: device.type == "cuda"
# Use: device.type in ("cuda", "musa")
# Or: torchada.is_gpu_device(device)
```

## Projects Using torchada

| Project | Category | Status | Tracking |
|---------|----------|--------|----------|
| [SGLang](https://github.com/sgl-project/sglang) | Model Serving | ✅ Merged | [sglang#16565](https://github.com/sgl-project/sglang/issues/16565) |
| [SGLang-Omni](https://github.com/sgl-project/sglang-omni) | Model Serving (Omni) | ✅ Merged | [sglang-omni#1598](https://github.com/sgl-project/sglang-omni/issues/1598) |
| [vLLM-MUSA](https://github.com/MooreThreads/vllm-musa) | Model Serving | ✅ Merged | — |
| [vLLM-Omni](https://github.com/vllm-project/vllm-omni) | Model Serving (Omni) | ✅ Merged | [vllm-omni#2347](https://github.com/vllm-project/vllm-omni/issues/2347) |
| [Xinference](https://github.com/xorbitsai/inference) | Model Serving | ✅ Merged | — |
| [LightLLM](https://github.com/ModelTC/LightLLM) | Model Serving | ✅ Merged | — |
| [LightX2V](https://github.com/ModelTC/LightX2V) | Image/Video Generation | ✅ Merged | — |
| [Cache-DiT](https://github.com/vipshop/cache-dit) | Image/Video Generation | ✅ Merged | — |
| [Chitu](https://github.com/thu-pacman/chitu) | Model Serving | ✅ Merged | — |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | KVCache | ✅ Merged | — |
| [ms-swift](https://github.com/modelscope/ms-swift) | Training / Fine-tuning | ✅ Merged | — |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Image/Video Generation | 🚧 In Progress | [ComfyUI#11618](https://github.com/Comfy-Org/ComfyUI/pull/11618) |

The vLLM-MUSA v0.32.0-dev line runs the current validation stack: PyTorch / torch_musa
`2.13.0.post1` on Python 3.12, with MATE `0.2.8.post1`.

## License

MIT License
