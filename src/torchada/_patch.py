"""
Automatic patching module for torchada.

This module patches PyTorch to automatically translate 'cuda' device strings
to 'musa' when running on Moore Threads hardware.

Usage:
    import torchada  # This applies all patches automatically
    import torch

    # Then use torch.cuda as normal - it will work on MUSA
    torch.cuda.is_available()
    x = torch.randn(3, 3).cuda()
    from torch.cuda.amp import autocast, GradScaler

    # Distributed training with NCCL also works transparently
    import torch.distributed as dist
    dist.init_process_group(backend="nccl")  # Uses MCCL on MUSA

    # CUDA Graphs work transparently
    g = torch.cuda.CUDAGraph()  # Uses MUSAGraph on MUSA
"""

import functools
import inspect
import logging
import os
import sys
import threading
import time
import typing
import warnings
import weakref
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch

from ._cpp_ops import get_module
from ._platform import is_musa_platform
from ._version import version_of
from ._visible_devices import _sync_visible_devices_env

logger = logging.getLogger(__name__)

_patched = False
_original_init_process_group = None
_original_tensor_log_ = None
_original_torch_mm = None
_original_torch_bmm = None
_original_torch_isfinite = None

# Registry for patch functions
_patch_registry: List[Callable[[], None]] = []


def patch_function(func: Callable[[], None]) -> Callable[[], None]:
    """
    Decorator to register a function to be called during patching.

    This follows the registration pattern used in frameworks like Flask (@app.route),
    pytest (@pytest.fixture), and Django (@receiver). It allows patch functions
    to be defined anywhere in the module and automatically collected for application.

    Usage:
        @patch_function
        def _patch_something():
            # patching logic
            pass

    The decorated function will be called by apply_patches() in registration order.
    """
    _patch_registry.append(func)
    return func


@patch_function
def _patch_visible_devices_env():
    _sync_visible_devices_env()


def requires_import(*module_names: str) -> Callable[[Callable], Callable]:
    """
    Decorator to guard a patch function with import checks.

    If any of the specified modules cannot be imported, the decorated function
    returns early without executing. This replaces repetitive try/except patterns.

    Usage:
        @patch_function
        @requires_import('torch_musa')
        def _patch_something():
            # This only runs if torch_musa is importable
            import torch_musa
            # ... patching logic

        @patch_function
        @requires_import('torch._inductor.autotune_process')
        def _patch_autotune():
            import torch._inductor.autotune_process as ap
            # ... patching logic

    Args:
        *module_names: Variable number of module names to check for importability

    Returns:
        A decorator that wraps the function with import guards
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for module_name in module_names:
                try:
                    __import__(module_name)
                except ImportError:
                    return None
            return func(*args, **kwargs)

        return wrapper

    return decorator


@patch_function
@requires_import("torch._inductor.template_heuristics.registry")
def _patch_inductor_template_heuristics():
    """Reuse CUDA Inductor template heuristics for CUDA-compatible MUSA templates."""
    if not is_musa_platform():
        return

    musa_module = getattr(torch, "musa", None)
    # 2.11.0.post2 is the release where four legacy shims are no longer needed, so
    # every one of them is installed only *below* it, and each gate below carries
    # its own reason:
    #   * inductor MUSA template heuristics - the release registers its own, so the
    #     missing registry keys no longer have to be filled in from CUDA;
    #   * MUSA float64 in-place ``Tensor.log_`` - the release implements it;
    #   * the ``torch.accelerator`` memory overrides - the release dispatches those
    #     APIs to the MUSA allocator itself, so the official ones must be kept;
    #   * the compiled ``multinomial`` / ``log`` / ``log_`` op overrides - the
    #     release provides those kernels.
    # Evidence: the 2.11.0.post2 work the shims were written against (upstream
    # torch_musa PR #113) and this repository's compatibility table, which lists
    # each shim with its ``< 2.11.0.post2`` condition.
    if version_of(musa_module) >= "2.11.0.post2":
        return

    from torch._inductor.codegen.common import init_backend_registration

    # torch_musa registers its native MUSA heuristics lazily from this entry
    # point. Run it before inspecting the registry so TorchAda only fills keys
    # that remain absent after native backend registration.
    init_backend_registration()

    import torch._inductor.template_heuristics.registry as registry

    heuristic_registry = getattr(registry, "_TEMPLATE_HEURISTIC_REGISTRY", None)
    if not isinstance(heuristic_registry, dict):
        return

    changed = False
    for key, heuristic_class in list(heuristic_registry.items()):
        if not isinstance(key, tuple) or len(key) != 3:
            continue
        template_name, device_type, op_name = key
        if device_type != "cuda":
            continue
        if not isinstance(template_name, str) or not template_name.startswith("triton::"):
            continue
        musa_key = (template_name, "musa", op_name)
        if musa_key not in heuristic_registry:
            heuristic_registry[musa_key] = heuristic_class
            changed = True

    if changed:
        heuristic_cache = getattr(registry, "_HEURISTIC_CACHE", None)
        if isinstance(heuristic_cache, dict):
            heuristic_cache.clear()


@patch_function
@requires_import("torch_musa")
def _patch_tensor_log_():
    """Backport MUSA float64 ``Tensor.log_`` for torch_musa < 2.11.0.post2."""
    global _original_tensor_log_

    if not is_musa_platform() or _original_tensor_log_ is not None:
        return
    # Legacy shim (installed below 2.11.0.post2): from that release on, MUSA has a
    # working float64 in-place ``log_``, so the out-of-place reuse is not needed.
    if version_of(torch.musa) >= "2.11.0.post2":
        return

    _original_tensor_log_ = torch.Tensor.log_

    @functools.wraps(_original_tensor_log_)
    def patched_log_(self):
        if self.device.type == "musa" and self.dtype == torch.float64:
            return self.copy_(torch.log(self))
        return _original_tensor_log_(self)

    torch.Tensor.log_ = patched_log_


# ---------------------------------------------------------------------------
# Asynchronous torch.isfinite for MUSA floating tensors
# ---------------------------------------------------------------------------
#
# ATen computes ``isfinite`` of a floating tensor as ``(x == x) * (x.abs() != inf)``.
# On torch_musa 2.11.0.post2+musa5.2.0 every boolean ``mul`` (tensor or scalar
# operand, in place or not) blocks the host until the device queue drains, while
# ``&``, ``logical_and`` and integer ``mul`` do not. Each ``isfinite`` call therefore
# holds back later kernel launches until the work already queued has finished.
# ``x.abs() < inf`` is the same predicate for real floating tensors (False for NaN
# and for both infinities) and stays asynchronous. It is used for float16, bfloat16,
# float32 and float64 only: integer and bool tensors are always finite, complex
# magnitudes can overflow for finite parts, and fp8 types do not reliably implement
# ``abs`` and ``lt``, so those keep the original op.
#
# Lifecycle: delete this shim once torch_musa's boolean ``mul`` stops synchronizing.

_ASYNC_ISFINITE_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})
_ISFINITE_AOT_CACHE_SALT = "torchada-musa-isfinite-v1"


def _uses_async_isfinite(value: Any) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.device.type == "musa"
        and value.dtype in _ASYNC_ISFINITE_DTYPES
    )


def _finite_mask(value: torch.Tensor) -> torch.Tensor:
    return value.detach().abs() < float("inf")


@patch_function
@requires_import("torch_musa")
def _patch_isfinite():
    """Keep ``torch.isfinite`` on MUSA floating tensors free of a host sync."""
    global _original_torch_isfinite

    if not is_musa_platform() or _original_torch_isfinite is not None:
        return

    original = torch.isfinite
    original_method = torch.Tensor.isfinite
    _original_torch_isfinite = original

    @functools.wraps(original)
    def isfinite(input):
        if _uses_async_isfinite(input):
            return _finite_mask(input)
        return original(input)

    @functools.wraps(original_method)
    def tensor_isfinite(self):
        if _uses_async_isfinite(self):
            return _finite_mask(self)
        return original_method(self)

    _register_jit_builtin_alias(original, isfinite)
    torch.isfinite = isfinite
    torch.Tensor.isfinite = tensor_isfinite
    # Keep compiled graphs that call the wrapper eligible for the AOT autograd cache.
    try:
        import torch._inductor.config as inductor_config

        inductor_config.unsafe_marked_cacheable_functions.setdefault(
            "torch.isfinite", _ISFINITE_AOT_CACHE_SALT
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# MUSA out_dtype backport for torch.mm / torch.bmm
# ---------------------------------------------------------------------------
#
# On the tested stack (torch_musa 2.11.0.post1+musa5.2.0) the
# ``aten::mm.dtype`` / ``aten::bmm.dtype`` overloads are registered, but their
# MUSA implementations do not write their result: the returned tensor is
# correctly shaped and typed and holds all zeros (``mm``) or garbage (``bmm``),
# while the plain overloads and the argument validation are correct.
# The backport therefore reuses the plain overloads, which makes it free of any
# vendor-kernel assumption, and it is only installed while the probe below
# observes the defect, so it removes itself once the vendor fixes the ops.
#
# Measured on one stack only: torch_musa 2.11.0.post1+musa5.2.0 (``mm`` all
# zeros, ``bmm`` non-zero wrong values). torch_musa committed to fix the overloads
# in **2.13.0** - a vendor release commitment, *not* verified here - so the
# wrappers are armed on stacks below 2.13.0 and nothing is installed from 2.13.0 on.
# The gate only decides whether a Python wrapper sits in front of
# ``torch.mm``/``torch.bmm``; correctness is decided per process by the probe
# below, which forwards to a healthy overload and emulates a broken one.
#
# Accepted risk of trusting that commitment: if 2.13.0 does not actually fix the
# overloads, a >= 2.13.0 stack installs nothing and the silent all-zero result can
# come back. Mitigation is the compatibility table plus a post-release measurement.
#
# Lifecycle: once 2.13.0 is released and *verified* fixed here, delete this shim
# entirely (do not keep the bound); if the fix slips, raise the bound to the newly
# committed release.
#
_MM_OUT_DTYPE_PROBE_LOCK = threading.Lock()
#: Only a *deterministic* ``{"mm": bool, "bmm": bool}`` verdict is ever stored
#: here. ``None`` means "not probed (yet)" or "the probe could not decide".
_mm_out_dtype_probe_cache: Optional[dict] = None
#: The probe failure warning is emitted at most once per process.
_mm_out_dtype_probe_warned = False


def _musa_devices_available() -> Optional[bool]:
    """Return whether a usable MUSA device exists: ``None`` when unknowable.

    Explicit answers only: a platform without ``torch.musa`` or with zero devices
    is "nothing to patch", while a question that cannot be answered at all is
    reported as unknown so the caller stays conservative.
    """
    musa_module = getattr(torch, "musa", None)
    if musa_module is None:
        return False
    counter = getattr(musa_module, "device_count", None)
    if not callable(counter):
        return None
    try:
        return int(counter()) > 0
    except Exception:  # pragma: no cover - depends on the torch build
        return None


def _out_dtype_overload_is_missing(exc: BaseException) -> bool:
    """Return whether ``exc`` says the kwarg/overload itself does not exist.

    Only an explicit "no such keyword" / "no matching overload" answer counts.
    That is a torch_musa build without the ``*_Dtype`` family, where forwarding
    the keyword is harmless because there is nothing to patch. Every other
    failure - a device error, a muDNN kernel failure, a dtype validation error -
    says nothing about the overload's correctness and must never be read as
    health: on this stack the broken overload is exactly the one that raises
    inside the device code.
    """
    text = str(exc).lower()
    if isinstance(exc, TypeError):
        return "out_dtype" in text or "unexpected keyword" in text
    if isinstance(exc, RuntimeError):
        return "out_dtype" in text and any(
            marker in text
            for marker in (
                "unexpected keyword",
                "unknown keyword",
                "invalid keyword",
                "no matching function",
                "no matching overload",
                "overload not found",
                "does not accept",
            )
        )
    return False


def _warn_probe_failure(exc: BaseException) -> None:
    """Warn (once per process) that the probe could not decide, and why."""
    global _mm_out_dtype_probe_warned

    if _mm_out_dtype_probe_warned:
        return
    _mm_out_dtype_probe_warned = True
    logger.warning(
        "MUSA mm/bmm out_dtype probe could not decide (%s: %s); keeping the fp32 "
        "backport, not caching a verdict, and retrying on the next out_dtype call",
        type(exc).__name__,
        exc,
    )


def _probe_op_out_dtype_broken(op: Callable, batched: bool) -> Optional[bool]:
    """Return whether ``op`` writes a wrong result for ``out_dtype=float32``.

    Exact-integer operands make the expected matrix exactly representable, so a
    conforming implementation (fp32 accumulation of the input-dtype values)
    reproduces the plain overload bitwise whatever the summation order, and no
    tolerance can hide a broken result.

    The result is deliberately three-valued:

    * ``True``  - the overload exists and writes a wrong result: patch it;
    * ``False`` - the overload is *shown* to be correct, or an explicit
      precondition says there is nothing to patch (no MUSA platform, no usable
      device, a build whose binding does not accept ``out_dtype`` at all);
    * ``None``  - the probe could not decide, because a device call failed for
      any other reason. That case keeps the backport and is never cached: a
      failure inside the device code is what the broken overload does, so
      treating it as "healthy" would silently restore the all-zero result.
    """
    if not is_musa_platform():
        return False
    available = _musa_devices_available()
    if available is False:
        return False
    if available is None:
        _warn_probe_failure(RuntimeError("torch.musa.device_count() is not answerable"))
        return None

    try:
        a = torch.arange(1, 33, dtype=torch.float32, device="musa").reshape(4, 8)
        b = torch.arange(1, 41, dtype=torch.float32, device="musa").reshape(8, 5)
        if batched:
            a, b = a.unsqueeze(0), b.unsqueeze(0)
        reference = op(a, b)
        # The explicit overload-existence question, in the one pair every build
        # with the ``*_Dtype`` family accepts: only this call may answer "the
        # keyword does not exist", and every other failure is unknown.
        op(a, b, out_dtype=torch.float32)
    except Exception as exc:
        if _out_dtype_overload_is_missing(exc):
            logger.debug("MUSA %s has no out_dtype overload: %s", op, exc)
            return False
        _warn_probe_failure(exc)
        return None

    try:
        for dtype in (torch.float32, torch.bfloat16):
            requested = op(a.to(dtype), b.to(dtype), out_dtype=torch.float32)
            if not torch.equal(requested, reference):
                return True
    except Exception as exc:
        _warn_probe_failure(exc)
        return None
    return False


def _probe_out_dtype_broken_ops() -> dict:
    """Return ``{"mm": Optional[bool], "bmm": Optional[bool]}`` for the overloads.

    Thread-safe, and it caches **only** a pair of deterministic verdicts. When a
    probe could not decide, this call reports ``None`` for that op and stores
    nothing, so the next promoted call probes again instead of inheriting a
    verdict nobody reached. Only calls that really pass ``out_dtype`` reach this
    function, so a retry costs one probe per such call until it decides.
    """
    global _mm_out_dtype_probe_cache

    cached = _mm_out_dtype_probe_cache
    if cached is not None:
        return cached

    with _MM_OUT_DTYPE_PROBE_LOCK:
        cached = _mm_out_dtype_probe_cache
        if cached is not None:
            return cached
        verdicts = {
            "mm": _probe_op_out_dtype_broken(
                _original_torch_mm if _original_torch_mm is not None else torch.mm,
                batched=False,
            ),
            "bmm": _probe_op_out_dtype_broken(
                _original_torch_bmm if _original_torch_bmm is not None else torch.bmm,
                batched=True,
            ),
        }
        if None in verdicts.values():
            return verdicts
        _mm_out_dtype_probe_cache = verdicts
        return _mm_out_dtype_probe_cache


def _call_musa_op(op: Callable, input, mat2, args, out, out_dtype, kwargs) -> Any:
    """Call the vendor op, forwarding only what the caller actually passed."""
    if out_dtype is not None:
        kwargs["out_dtype"] = out_dtype
    if out is not None:
        kwargs["out"] = out
    return op(input, mat2, *args, **kwargs)


def _in_device_capture() -> bool:
    """Return whether the active device stream is being captured into a graph.

    An exception, or a torch build with no capture API to ask, is reported as
    "capturing". The wrapper must not run a synchronizing probe without a
    trustworthy negative answer, and an unresolved verdict is already treated as
    broken inside a capture; answering ``False`` here instead would do the
    opposite and run the probe inside a capture - the failure mode that makes a
    capture die *and* latch a wrong verdict (see the ticket's D2 evidence).
    """
    for owner in (getattr(torch, "musa", None), getattr(torch, "cuda", None)):
        checker = getattr(owner, "is_current_stream_capturing", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception as exc:  # pragma: no cover - depends on the build
                logger.debug(
                    "MUSA capture check failed (%s: %s); assuming a capture",
                    type(exc).__name__,
                    exc,
                )
                return True
    return True


def _wrap_mm_out_dtype(original: Callable, op_name: str) -> Callable:
    """Wrap ``torch.mm`` / ``torch.bmm`` so ``out_dtype`` matches CUDA.

    Both the keyword and the documented positional form of ``out_dtype`` are
    backported, and the call is touched as little as possible:

    * no ``out_dtype`` at all is forwarded verbatim, without inspecting the
      operands - the plain call is the hot path;
    * ``out_dtype`` equal to both input dtypes (which includes fp32 in / fp32
      out) is the plain overload, so the keyword is *dropped* and the vendor's
      dtype overload, which discards the result on this stack, is bypassed
      entirely;
    * ``out_dtype=torch.float32`` with fp16/bf16 inputs is the only pair that
      needs emulation: the operands are promoted and multiplied in fp32, giving
      an fp32 *accumulation* of the input-dtype values rather than a
      compute-in-input-dtype-then-cast;
    * every other combination - over-long argument lists, non-tensor operands,
      mismatched input dtypes, invalid dtype pairs - goes to the vendor entry
      point with the keyword intact, so its argument validation and error
      messages stay authoritative.

    ``op_name`` is the probe key (``"mm"`` or ``"bmm"``). Only the fp16/bf16
    with ``out_dtype=torch.float32`` pair consults it, the verdict is cached,
    and a vendor overload that honours ``out_dtype`` is delegated to forever.
    """
    checked = False
    broken = False

    def vendor_honours_out_dtype() -> bool:
        """Resolve (once) whether the vendor overload can be trusted.

        The probe runs the op on the device and therefore synchronizes, so it is
        never resolved inside a graph capture. There an unresolved verdict counts
        as *untrusted* instead, which means the capture bakes the fp32 emulation
        path into that graph: a graph is static, so it keeps using the emulation
        for its whole lifetime. The verdict is resolved by the next *eager* call.

        Consequence on a stack whose vendor overload already honours
        ``out_dtype``: if the first ``out_dtype`` call happens inside a capture,
        every graph captured before the first eager call has to be **captured
        again** to get the vendor path back. The values stay correct within
        tolerance either way; only the fast path needs the re-capture.

        Only a deterministic verdict is remembered. A probe that could not decide
        (``None``) leaves the wrapper unresolved: the backport stays in use for
        this call and the next promoted call probes again, because "the device
        raised while probing" is exactly what the broken overload does and must
        never be remembered as "the vendor is healthy".
        """
        nonlocal checked, broken
        if not checked:
            if _in_device_capture():
                return False
            verdict = _probe_out_dtype_broken_ops().get(op_name)
            if verdict is None:
                return False
            checked = True
            broken = bool(verdict)
            if broken:
                logger.info(
                    "MUSA %s ignores out_dtype: backport emulation in use",
                    f"torch.{op_name}",
                )
            else:
                logger.info(
                    "MUSA %s honours out_dtype: vendor implementation kept",
                    f"torch.{op_name}",
                )
        return not broken

    @functools.wraps(original)
    def wrapped(input, mat2, *args, out=None, out_dtype=None, **kwargs):
        if out_dtype is None and out is None and not args:
            return original(input, mat2, **kwargs)

        if args:
            # ``mm(input, mat2, out_dtype, *, out=None)`` is the documented
            # positional form of the same keyword. Anything else stays with the
            # vendor binding, which raises its own TypeError.
            if len(args) > 1 or out_dtype is not None:
                return _call_musa_op(original, input, mat2, args, out, out_dtype, kwargs)
            out_dtype, args = args[0], ()

        if out_dtype is None:
            # Only ``out=`` (or extra positional arguments) is in play: forward
            # the call unchanged.
            return _call_musa_op(original, input, mat2, args, out, out_dtype, kwargs)

        if (
            not isinstance(input, torch.Tensor)
            or not isinstance(mat2, torch.Tensor)
            or input.dtype != mat2.dtype
        ):
            # Not a pair this API defines: the vendor binding decides.
            return _call_musa_op(original, input, mat2, args, out, out_dtype, kwargs)

        if out_dtype == input.dtype:
            # ``out_dtype`` equal to both input dtypes (fp32 in / fp32 out
            # included) is the plain overload: bitwise identical, and no probe
            # is needed to know that.
            result = original(input, mat2)
        elif out_dtype == torch.float32 and input.dtype in (torch.float16, torch.bfloat16):
            # The only combination that depends on the installed vendor: use a
            # vendor overload that honours ``out_dtype``, otherwise promote the
            # operands and multiply in fp32.
            if vendor_honours_out_dtype():
                return _call_musa_op(original, input, mat2, args, out, out_dtype, kwargs)
            result = original(input.to(torch.float32), mat2.to(torch.float32))
        else:
            # Invalid dtype pair: keep the vendor's own argument validation.
            return _call_musa_op(original, input, mat2, args, out, out_dtype, kwargs)

        if out is None:
            return result
        if out.dtype != result.dtype:
            return _call_musa_op(original, input, mat2, args, out, out_dtype, kwargs)
        return out.copy_(result)

    return wrapped


@patch_function
@requires_import("torch_musa")
def _patch_mm_out_dtype():
    """Backport CUDA ``out_dtype=`` semantics for MUSA ``torch.mm``/``torch.bmm``.

    The wrappers are armed on MUSA stacks below the committed fix release, but the
    defect probe
    itself is deferred to the first call that actually passes ``out_dtype``.
    Probing means running ``mm``/``bmm`` on the device, and that is observable
    from the outside: it initialises the vendor libraries before the host
    process gets to its own warm-up, which moves the memory-profiling peak of a
    downstream vLLM server, changes the KV cache budget it derives from it
    (746,446 vs 731,482 tokens on the Nemotron-3.5 MTP6 config) and shifted
    measured decode TPOT by 7-9% even though every device kernel was identical.
    Installing a compatibility backport must not perturb a process that never
    asks for a promoted ``out_dtype``, so nothing touches the device until the
    first promoted call needs the verdict. Plain calls, and calls whose dtype
    pair is invalid or mismatched, still go straight to the vendor op.
    """
    global _original_torch_mm, _original_torch_bmm

    if not is_musa_platform() or _original_torch_mm is not None:
        return
    musa_module = getattr(torch, "musa", None)
    # Armed only below the release torch_musa committed to fix these overloads in
    # (2.13.0 - a vendor commitment, not a measurement of ours; see the section note
    # above and the README). Nothing at all is installed from 2.13.0 on.
    # An unknown or unparsable version ranks lowest in ``version_of``, so it
    # compares below 2.13.0 and keeps the wrappers armed - a version we cannot read
    # is never assumed to be fixed.
    if version_of(getattr(musa_module, "__version__", None)) >= "2.13.0":
        return

    original_mm, original_bmm = torch.mm, torch.bmm
    _original_torch_mm, _original_torch_bmm = original_mm, original_bmm

    wrapped_mm = _wrap_mm_out_dtype(original_mm, "mm")
    _register_jit_builtin_alias(original_mm, wrapped_mm)
    torch.mm = wrapped_mm
    wrapped_bmm = _wrap_mm_out_dtype(original_bmm, "bmm")
    _register_jit_builtin_alias(original_bmm, wrapped_bmm)
    torch.bmm = wrapped_bmm
    logger.info(
        "MUSA out_dtype backport armed for %s (probe deferred to the first out_dtype call)",
        ", ".join(f"torch.{name}" for name in ("mm", "bmm")),
    )


# Cache for translated device strings - avoids repeated string operations
_device_str_cache = {}

# Cache for is_musa_platform result - computed once on first call
_is_musa_platform_cached = None


def _has_param(func: Callable, param_name: str) -> bool:
    """
    Check if a function has a specific parameter in its signature.

    Args:
        func: The function to check
        param_name: The parameter name to look for

    Returns:
        True if the function has the parameter, False otherwise
    """
    try:
        sig = inspect.signature(func)
        return param_name in sig.parameters
    except (ValueError, TypeError):
        return False


def _translate_device(device: Any) -> Any:
    """
    Translate 'cuda' device references to 'musa' on MUSA platform.

    Args:
        device: Device specification (string, torch.device, int, or None)

    Returns:
        Translated device specification

    Performance: Platform check and string translations are cached.
    """
    global _is_musa_platform_cached

    # Cache the platform check result (computed once)
    if _is_musa_platform_cached is None:
        _is_musa_platform_cached = is_musa_platform()

    if not _is_musa_platform_cached:
        return device

    if device is None:
        return device

    if isinstance(device, str):
        # Check cache first for common strings
        if device in _device_str_cache:
            return _device_str_cache[device]

        # Handle 'cuda', 'cuda:0', 'cuda:1', etc.
        if device == "cuda" or device.startswith("cuda:"):
            result = device.replace("cuda", "musa")
            _device_str_cache[device] = result
            return result
        # Cache non-cuda strings too to avoid repeated startswith checks
        _device_str_cache[device] = device
        return device

    if isinstance(device, torch.device):
        if device.type == "cuda":
            return torch.device("musa", device.index)
        return device

    # For integer device IDs, keep as-is (context determines device type)
    return device


def _translate_process_group_backend(backend: Optional[str]) -> Optional[str]:
    """Translate NCCL backend specifications, including composite backends."""
    if not is_musa_platform() or not isinstance(backend, str):
        return backend
    if backend.strip().lower() == "nccl":
        return "mccl"

    translated = []
    changed = False
    for component in backend.split(","):
        device, separator, name = component.partition(":")
        if separator and name.strip().lower() == "nccl":
            device = "musa" if device.strip().lower() == "cuda" else device.strip()
            translated.append(f"{device}:mccl")
            changed = True
        else:
            translated.append(component)
    return ",".join(translated) if changed else backend


def _wrap_to_method(original_to: Callable) -> Callable:
    """Wrap tensor.to() to translate device strings."""

    @functools.wraps(original_to)
    def wrapped_to(self, *args, **kwargs):
        # Translate device in positional args
        if args and len(args) >= 1:
            first_arg = args[0]
            # Check if first arg looks like a device
            if isinstance(first_arg, (str, torch.device)):
                args = (_translate_device(first_arg),) + args[1:]
            elif isinstance(first_arg, torch.dtype):
                # .to(dtype) case, check for device in kwargs or second arg
                if len(args) >= 2:
                    args = (first_arg, _translate_device(args[1])) + args[2:]

        # Translate device in keyword args
        if "device" in kwargs:
            kwargs["device"] = _translate_device(kwargs["device"])

        return original_to(self, *args, **kwargs)

    return wrapped_to


def _cuda_method_target_device(device: Any) -> Any:
    """Translate a ``.cuda()`` device argument into the MUSA equivalent.

    ``Tensor.cuda()``/``Module.cuda()`` accept ``None`` (the current device),
    an integer index, a device string, or a ``torch.device``. Integers become an
    explicitly indexed MUSA device; the other forms go through the regular
    ``cuda`` -> ``musa`` translation.
    """
    if device is None:
        return "musa"
    if isinstance(device, int):
        return f"musa:{device}"
    return _translate_device(device)


def _wrap_tensor_cuda(original_cuda: Callable) -> Callable:
    """Wrap tensor.cuda() to use musa on MUSA platform."""
    # Cache platform check at wrapper creation time
    _is_musa = is_musa_platform()

    @functools.wraps(original_cuda)
    def wrapped_cuda(self, device=None, non_blocking=False):
        if _is_musa:
            # Move with .to() rather than .musa(). torch_musa's Tensor.musa()
            # re-enters its own C binding, which mis-dispatches while a
            # __torch_function__ mode is active (for example inside
            # ``with torch.device("cuda"):``) and raises a TypeError; .to() is a
            # regular aten op and works in that context.
            return self.to(_cuda_method_target_device(device), non_blocking=non_blocking)
        return original_cuda(self, device=device, non_blocking=non_blocking)

    return wrapped_cuda


def _wrap_module_cuda(original_cuda: Callable) -> Callable:
    """Wrap nn.Module.cuda() to use musa on MUSA platform."""
    # Cache platform check at wrapper creation time
    _is_musa = is_musa_platform()

    @functools.wraps(original_cuda)
    def wrapped_cuda(self, device=None):
        if _is_musa:
            # Same hazard as _wrap_tensor_cuda: Module.musa() applies
            # Tensor.musa() to every parameter and buffer.
            return self.to(_cuda_method_target_device(device))
        return original_cuda(self, device=device)

    return wrapped_cuda


_original_torch_device = None


class _DeviceFactoryMeta(type):
    """Metaclass to make isinstance(x, torch.device) work with our factory."""

    def __instancecheck__(cls, instance):
        if _original_torch_device is not None:
            return isinstance(instance, _original_torch_device)
        return False

    def __subclasscheck__(cls, subclass):
        if _original_torch_device is not None:
            return issubclass(subclass, _original_torch_device)
        return False


class DeviceFactoryWrapper(metaclass=_DeviceFactoryMeta):
    """
    A wrapper class that acts as torch.device but translates cuda to musa.

    Uses a metaclass to properly handle isinstance() checks.

    Supports all calling conventions of torch.device:
        torch.device("cuda:0")
        torch.device("cuda", 0)
        torch.device(type="cuda", index=0)
        torch.device(device="cuda:0")
    """

    _original = None

    def __new__(cls, device=None, index=None, *, type=None):
        original = cls._original
        if original is None:
            raise RuntimeError("DeviceFactoryWrapper not initialized")

        # Handle 'type' keyword argument (alias for device in original torch.device)
        if type is not None:
            device = type

        # Handle the case where device is already a torch.device
        if isinstance(device, original):
            if device.type == "cuda":
                index = device.index if index is None else index
                device = "musa"
            else:
                return device

        # Handle string device
        if isinstance(device, str):
            device = _translate_device(device)

        # Create the actual device
        if index is not None:
            return original(device, index)
        elif device is not None:
            return original(device)
        else:
            return original()


def _register_device_schema_type(wrapper: type) -> None:
    """
    Teach ``torch.library.infer_schema`` about the patched ``torch.device``.

    ``infer_schema`` looks annotations up in a table keyed by the original
    ``torch.device`` class.  Once ``torch.device`` is replaced, functions
    annotated with ``torch.device`` (e.g. SGLang custom ops) carry the wrapper
    instead, so register the wrapper under the same schema types to keep
    ``torch.library.infer_schema`` and ``torch.library.custom_op`` working.
    """
    from torch._library import infer_schema as infer_schema_module

    supported_types = infer_schema_module.SUPPORTED_PARAM_TYPES
    original = _original_torch_device
    for annotation, schema_type in list(supported_types.items()):
        if annotation is original:
            supported_types[wrapper] = schema_type
        elif any(arg is original for arg in typing.get_args(annotation)):
            # e.g. typing.Optional[torch.device] -> typing.Optional[wrapper]
            supported_types[typing.Optional[wrapper]] = schema_type


@patch_function
def _patch_torch_device():
    """
    Patch torch.device to translate 'cuda' to 'musa' on MUSA platform.

    This ensures that torch.device("cuda:0") creates a musa device when on MUSA.
    """
    global _original_torch_device

    if _original_torch_device is not None:
        return  # Already patched

    _original_torch_device = torch.device
    DeviceFactoryWrapper._original = _original_torch_device

    # Replace torch.device with our wrapper
    torch.device = DeviceFactoryWrapper

    # Device.__reduce__ resolves the patched torch.device constructor.
    # Allow its device metadata to load without disabling weights_only.
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([DeviceFactoryWrapper])

    # TorchScript recognizes the original torch.device as an aten builtin.
    # Register the wrapper under the same builtin so importing torchada does
    # not make otherwise scriptable functions fail during compilation.
    try:
        from torch.jit._builtins import _register_builtin

        _register_builtin(DeviceFactoryWrapper, "aten::device")
    except (AttributeError, ImportError, RuntimeError, TypeError):
        logger.debug("Unable to register torch.device as a TorchScript builtin", exc_info=True)

    # FX code generation prints device constants as ``device(...)`` and binds
    # that name only to the object registered as its ``device`` builtin, which
    # must be the current torch.device. Registering the wrapper updates both
    # the builtin table and the reserved-name table FX uses to assign names.
    try:
        from torch.fx.graph import _register_custom_builtin

        _register_custom_builtin("device", "from torch import device", DeviceFactoryWrapper)
    except (AttributeError, ImportError, TypeError):
        logger.debug("Unable to register torch.device as an FX builtin", exc_info=True)

    # torch.library.infer_schema keys its supported parameter types by the
    # original torch.device class; register the wrapper so annotations that now
    # resolve to it are still accepted.
    try:
        _register_device_schema_type(DeviceFactoryWrapper)
    except (AttributeError, ImportError, TypeError):
        logger.debug("Unable to register torch.device with infer_schema", exc_info=True)


# Store original torch.Generator for patching
_original_torch_generator = None
# Store the underlying C Generator class for isinstance checks
_original_c_generator = None


class _GeneratorMeta(type):
    """Metaclass that properly implements __instancecheck__ for isinstance() to work."""

    def __instancecheck__(cls, instance):
        if _original_c_generator is not None:
            return isinstance(instance, _original_c_generator)
        return False

    def __subclasscheck__(cls, subclass):
        if _original_c_generator is not None:
            if subclass is _original_c_generator:
                return True
        return super().__subclasscheck__(subclass)


class GeneratorWrapper(metaclass=_GeneratorMeta):
    """Wrapper for torch.Generator that translates cuda -> musa."""

    _original = None

    def __new__(cls, device=None):
        original = cls._original
        if original is None:
            raise RuntimeError("GeneratorWrapper not initialized")
        # Translate device if needed
        if device is not None:
            device = _translate_device(device)
        return original(device=device)


@patch_function
def _patch_torch_generator():
    """
    Patch torch.Generator to translate 'cuda' device to 'musa' on MUSA platform.

    This ensures that torch.Generator(device="cuda") creates a MUSA generator
    instead of failing with "Cannot get CUDA generator without ATen_cuda library".

    Uses a metaclass to properly implement __instancecheck__ so that
    isinstance(gen, torch.Generator) works correctly.
    """
    global _original_torch_generator, _original_c_generator

    if _original_torch_generator is not None:
        return  # Already patched

    _original_torch_generator = torch.Generator
    # Get the underlying C Generator class for isinstance checks
    # torch_musa may have already wrapped torch.Generator, but instances are still
    # of type torch._C.Generator
    _original_c_generator = torch._C.Generator

    GeneratorWrapper._original = _original_torch_generator

    # Copy over doc but keep __module__ as torchada._patch so pickle can find the class
    GeneratorWrapper.__doc__ = _original_torch_generator.__doc__

    torch.Generator = GeneratorWrapper


# Store original graph class for patching
_original_graph_class = None
_cuda_graph_debug_dump_dir: Optional[str] = None


def _configure_cuda_graph_debug_dump_dir() -> Optional[str]:
    """Cache the optional graph debug dump directory from the environment."""
    global _cuda_graph_debug_dump_dir

    path_setting = os.environ.get("TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH")
    if not path_setting:
        _cuda_graph_debug_dump_dir = None
        return None

    dump_dir = os.path.abspath(os.path.expanduser(path_setting))
    try:
        os.makedirs(dump_dir, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH={path_setting!r} is unusable: {exc!r}")
        _cuda_graph_debug_dump_dir = None
        return None

    _cuda_graph_debug_dump_dir = dump_dir
    return dump_dir


def _resolve_cuda_graph_debug_dump_path(dump_dir: str) -> str:
    """Resolve the configured graph debug directory to a timestamped dot path."""
    timestamp = str(time.time_ns())
    return os.path.join(dump_dir, f"graph_{timestamp}.dot")


def _enable_cuda_graph_debug_mode(graph_obj: Any) -> bool:
    enable_debug_mode = getattr(graph_obj, "enable_debug_mode", None)
    if enable_debug_mode is None:
        warnings.warn(
            "TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH is set but "
            "graph.enable_debug_mode() is unavailable"
        )
        return False

    try:
        enable_debug_mode()
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"graph.enable_debug_mode() failed: {exc!r}")
        return False
    return True


def _dump_cuda_graph_debug_dot(graph_obj: Any, dump_dir: str) -> None:
    debug_dump = getattr(graph_obj, "debug_dump", None)
    if debug_dump is None:
        warnings.warn(
            "TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH is set but graph.debug_dump(path) is unavailable"
        )
        return

    try:
        debug_dump(_resolve_cuda_graph_debug_dump_path(dump_dir))
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"graph.debug_dump() failed: {exc!r}")


def _patch_graph_context_manager():
    """
    Patch torch.cuda.graph context manager to accept cuda_graph= keyword argument.

    MUSA's graph class uses musa_graph= as the first parameter, but CUDA code
    uses cuda_graph=. This wrapper translates cuda_graph= to musa_graph= so that
    existing CUDA code works transparently on MUSA.
    """
    global _original_graph_class

    if _original_graph_class is not None:
        return  # Already patched

    # Get the graph class from torch.cuda (which is torch.musa after patching)
    if not hasattr(torch.cuda, "graph"):
        return

    _configure_cuda_graph_debug_dump_dir()
    _original_graph_class = torch.cuda.graph

    class GraphWrapper:
        """Wrapper for torch.cuda.graph that accepts cuda_graph= keyword argument."""

        # Preserve class attributes
        default_capture_stream = None

        def __init__(
            self,
            cuda_graph=None,
            pool=None,
            stream=None,
            capture_error_mode: str = "global",
            *,
            musa_graph=None,  # Also accept musa_graph for compatibility
        ):
            # Allow either cuda_graph= or musa_graph= or positional argument
            graph_obj = cuda_graph if cuda_graph is not None else musa_graph
            if graph_obj is None:
                raise TypeError("graph() missing required argument: 'cuda_graph'")

            self._graph_obj = graph_obj
            self._debug_dump_dir = None
            self._debug_enabled = False

            # Create the original graph instance
            self._wrapped = _original_graph_class(
                graph_obj,
                pool=pool,
                stream=stream,
                capture_error_mode=capture_error_mode,
            )

        def __enter__(self):
            if _cuda_graph_debug_dump_dir:
                self._debug_dump_dir = _cuda_graph_debug_dump_dir
                self._debug_enabled = _enable_cuda_graph_debug_mode(self._graph_obj)
            else:
                self._debug_dump_dir = None
                self._debug_enabled = False
            return self._wrapped.__enter__()

        def __exit__(self, exc_type, exc_value, traceback):
            result = self._wrapped.__exit__(exc_type, exc_value, traceback)
            if exc_type is None and self._debug_enabled and self._debug_dump_dir:
                _dump_cuda_graph_debug_dot(self._graph_obj, self._debug_dump_dir)
            return result

    # Copy over class attributes and docstring
    GraphWrapper.__doc__ = _original_graph_class.__doc__
    GraphWrapper.__module__ = _original_graph_class.__module__

    # Replace torch.cuda.graph with our wrapper
    torch.cuda.graph = GraphWrapper

    # Also update torch.musa.graph if it exists
    if hasattr(torch, "musa") and hasattr(torch.musa, "graph"):
        torch.musa.graph = GraphWrapper


def _wrap_factory_function(original_fn: Callable) -> Callable:
    """Wrap a tensor factory (``empty``, ``zeros``, ...) so an explicit
    ``device="cuda"`` argument is translated to ``"musa"`` on the MUSA platform.

    Wrapping the factory in the ``torch`` namespace adds no per-op cost to
    non-factory ops and is safe under CUDA-graph capture. ``torch.compile``'s
    AOT autograd cache is keyed on the original ``torch.*`` builtins, so a
    wrapper reached from a compiled graph would otherwise be rejected as not
    serializable; ``_mark_factory_wrappers_cacheable`` re-registers the wrapped
    names to keep compiled graphs cacheable.
    """

    @functools.wraps(original_fn)
    def wrapped_fn(*args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _translate_device(kwargs["device"])
        return original_fn(*args, **kwargs)

    return wrapped_fn


def _register_jit_builtin_alias(original_fn: Callable, wrapped_fn: Callable) -> None:
    """Keep a wrapped torch factory function scriptable as its original op."""
    try:
        from torch.jit._builtins import _find_builtin, _register_builtin

        builtin = _find_builtin(original_fn)
        if builtin is not None:
            _register_builtin(wrapped_fn, builtin)
    except (ImportError, AttributeError):
        pass


def _rewrite_jit_cuda_device_constants(block: Any) -> None:
    """Translate typed CUDA device constants in a JIT graph block to MUSA."""
    for node in block.nodes():
        if (
            node.kind() == "prim::Constant"
            and node.hasAttribute("value")
            and node.kindOf("value") == "s"
            and str(node.output().type()) == "Device"
        ):
            device = node.s("value")
            translated = _translate_device(device)
            if translated != device:
                node.s_("value", translated)

        for nested_block in node.blocks():
            _rewrite_jit_cuda_device_constants(nested_block)


def _rewrite_scripted_object_device_constants(scripted: Any) -> Any:
    """Translate CUDA device constants in a scripted function or module."""
    graph = getattr(scripted, "graph", None)
    if graph is not None:
        _rewrite_jit_cuda_device_constants(graph)

    modules = getattr(scripted, "modules", None)
    if modules is not None:
        for module in modules():
            script_module = getattr(module, "_c", None)
            if script_module is None:
                continue
            for method_name in script_module._method_names():
                method = script_module._get_method(method_name)
                _rewrite_jit_cuda_device_constants(method.graph)
    return scripted


def _wrap_jit_script(original_script: Callable) -> Callable:
    """Rewrite CUDA device constants immediately after scripting."""

    @functools.wraps(original_script)
    def wrapped_script(*args, **kwargs):
        return _rewrite_scripted_object_device_constants(original_script(*args, **kwargs))

    return wrapped_script


# Minimal fallback used only if torch's private device-constructor registry is
# unavailable; the live set is normally discovered at runtime (see below).
_FALLBACK_FACTORY_FUNCTIONS = (
    "tensor",
    "as_tensor",
    "asarray",
    "empty",
    "zeros",
    "ones",
    "full",
    "rand",
    "randn",
    "randint",
    "arange",
    "linspace",
    "eye",
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
)

# Factories that accept an explicit ``device=`` but that torch does NOT device-
# inject into (so they are absent from ``_device_constructors()``); still wrapped
# so e.g. ``torch.zeros_like(x, device="cuda")`` / ``torch.normal(..., device=)``
# translate. The ``*_like`` family is derived by rule from the discovered base.
_EXTRA_FACTORY_FUNCTIONS = ("from_file", "normal")


def _discover_factory_functions() -> Tuple[List[str], List[str]]:
    """Resolve, at runtime, the torch tensor-factory names whose ``device=``
    kwarg we translate — instead of hand-maintaining a static list.

    The base set comes from torch's own ``torch.utils._device._device_constructors()``
    (exactly the functions ``torch.set_default_device`` injects ``device=`` into),
    so it tracks the installed torch version automatically. That registry omits
    the ``*_like`` family, ``from_file`` and ``normal`` (torch does not device-
    inject into them) even though they take an explicit ``device=``; we add the
    ``*_like`` variants by rule and the others from ``_EXTRA_FACTORY_FUNCTIONS``.
    Entries not reachable as ``torch.<name>`` by identity (e.g. ``torch.fft.*``,
    ``torch.nested.*``) are skipped — we only rebind top-level ``torch`` names.
    Falls back to ``_FALLBACK_FACTORY_FUNCTIONS`` if the private registry is gone.
    """
    names = set()
    # Subset of ``names`` that torch itself device-injects into, i.e. the
    # original members of ``_device_constructors()``.  Only those may be added
    # back to that registry: ``*_like`` factories derive their device from the
    # input tensor, and registering them there makes ``torch.zeros_like(x)``
    # return a *cpu* tensor as soon as any device context is active
    # (``torch.set_default_device`` pushes one even for ``cpu``), which then
    # feeds host pointers into device kernels.
    device_injectable = set()
    try:
        from torch.utils._device import _device_constructors

        for fn in _device_constructors():
            name = getattr(fn, "__name__", None)
            if name and getattr(torch, name, None) is fn:
                names.add(name)
                device_injectable.add(name)
    except Exception:
        pass
    if not names:
        names.update(_FALLBACK_FACTORY_FUNCTIONS)
        # torch does not device-inject into the ``*_like`` family.
        device_injectable.update(n for n in _FALLBACK_FACTORY_FUNCTIONS if not n.endswith("_like"))
    # ``*_like`` variants accept device= but are not device-injected by torch.
    names |= {n + "_like" for n in tuple(names) if callable(getattr(torch, n + "_like", None))}
    for extra in _EXTRA_FACTORY_FUNCTIONS:
        if callable(getattr(torch, extra, None)):
            names.add(extra)
    return sorted(names), sorted(device_injectable)


# Salt mixed into the AOT-autograd cache key for the wrapped factories; bump to
# invalidate cached artifacts if the wrapping behavior changes.
_AOT_CACHE_SALT = "torchada-factory-device-wrappers-v1"


def _mark_factory_wrappers_cacheable(names: List[str]) -> None:
    """Keep ``torch.compile`` AOT caching working with the factory wrappers.

    The AOT autograd cache safelist is keyed on the original ``torch.*``
    builtins, so a wrapper reached from a compiled graph bypasses the cache and
    fullgraph compiles raise "The compiled artifact is not serializable". torch
    exposes ``unsafe_marked_cacheable_functions`` for exactly this; the dict
    value is a salt mixed into the cache key. Each wrapped factory is registered
    under its ``torch.<name>`` access path (the key the cache resolves, not the
    wrapper ``__qualname__``). No-op on torch builds without the config (newer
    torch safelists these natively, where ``setdefault`` keeps this harmless).
    """
    try:
        safelist = torch._inductor.config.unsafe_marked_cacheable_functions
    except Exception:
        return
    for name in names:
        safelist.setdefault(f"torch.{name}", _AOT_CACHE_SALT)


class _CudartWrapper:
    """
    Wrapper for CUDA runtime that translates calls to MUSA runtime.

    This allows code like `torch.cuda.cudart().cudaHostRegister(...)` to work
    on MUSA by translating to `torch_musa.musart().musaHostRegister(...)`.

    Performance optimization: Resolved attributes are cached in __dict__ to avoid
    repeated __getattr__ calls.
    """

    # Mapping from CUDA runtime function names to MUSA equivalents
    _CUDA_TO_MUSA = {
        "cudaHostRegister": "musaHostRegister",
        "cudaHostUnregister": "musaHostUnregister",
        "cudaMemGetInfo": "musaMemGetInfo",
        "cudaGetErrorString": "musaGetErrorString",
        "cudaStreamCreate": "musaStreamCreate",
        "cudaStreamDestroy": "musaStreamDestroy",
    }

    def __init__(self, musart_module):
        self._musart = musart_module

    def __getattr__(self, name):
        # Translate CUDA runtime function names to MUSA equivalents
        if name in self._CUDA_TO_MUSA:
            musa_name = self._CUDA_TO_MUSA[name]
            value = getattr(self._musart, musa_name)
            # Cache in __dict__ for faster subsequent access
            object.__setattr__(self, name, value)
            return value

        # Try direct access (for any functions with same name)
        if hasattr(self._musart, name):
            value = getattr(self._musart, name)
            # Cache in __dict__ for faster subsequent access
            object.__setattr__(self, name, value)
            return value

        raise AttributeError(f"CUDA runtime has no attribute '{name}'")


# Opt-in CUDA-compatible availability reporting.
#
# torch.cuda.is_available() deliberately keeps its original torch.cuda behavior
# (False on MUSA) so downstream projects can tell the two platforms apart. Some
# projects are written for CUDA only and gate every GPU path on that one check
# (``device = "cuda" if torch.cuda.is_available() else "cpu"``); for them,
# setting TORCHADA_FORCE_CUDA_AVAILABLE=1 before importing torchada makes the
# check report torch.musa.is_available() instead. The value is read once, when
# the patches are applied, like the other TORCHADA_* switches. Every other
# torch.cuda attribute (device_count, get_device_name, memory_*, ...) is already
# redirected to torch.musa in both modes, so is_available is the only attribute
# whose default this switch changes. Platform detection is unaffected:
# detect_platform() checks the MUSA markers before torch.cuda.is_available().
_FORCE_CUDA_AVAILABLE_ENV = "TORCHADA_FORCE_CUDA_AVAILABLE"

# Values accepted as "on" for the boolean environment switches, compared
# case-insensitively after stripping surrounding whitespace. Anything else,
# including an empty or unset variable, keeps the default behavior.
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def _force_cuda_available_enabled() -> bool:
    """Return True when TORCHADA_FORCE_CUDA_AVAILABLE is set to an accepted value."""
    value = os.environ.get(_FORCE_CUDA_AVAILABLE_ENV, "")
    return value.strip().lower() in _TRUTHY_ENV_VALUES


def _bind_musa_module_sync(musa_module: Any, cuda_wrapper: "_CudaModuleWrapper") -> None:
    """Keep ``cuda_wrapper`` synchronized when attributes change on ``torch.musa``."""
    if not isinstance(musa_module, ModuleType):
        return

    wrappers = getattr(musa_module, "_torchada_cuda_wrappers", None)
    if wrappers is None:
        wrappers = weakref.WeakSet()
        object.__setattr__(musa_module, "_torchada_cuda_wrappers", wrappers)
    wrappers.add(cuda_wrapper)

    base_cls = type(musa_module)
    if getattr(base_cls, "_torchada_synced_musa_cls", False):
        return

    class _SyncedMusaModule(base_cls):
        _torchada_synced_musa_cls = True

        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, value)
            if name.startswith("_torchada_"):
                return
            for wrapper in tuple(getattr(self, "_torchada_cuda_wrappers", ())):
                wrapper._on_musa_attr_set(name, value)

        def __delattr__(self, name: str) -> None:
            super().__delattr__(name)
            if name.startswith("_torchada_"):
                return
            for wrapper in tuple(getattr(self, "_torchada_cuda_wrappers", ())):
                wrapper._on_musa_attr_del(name)

    musa_module.__class__ = _SyncedMusaModule


def _migrate_pre_import_cuda_overrides(
    original_cuda: Any, musa_module: Any, cuda_wrapper: "_CudaModuleWrapper"
) -> None:
    """Carry over external monkey-patches applied to ``torch.cuda`` before ``import torchada``.

    Downstream frameworks (e.g. spawned worker processes in vLLM) can import
    ``torch`` and wrap ``torch.cuda.set_stream`` before platform discovery
    imports ``torchada``. Redirect ``original_cuda._set_stream_by_id`` so an
    earlier captured ``torch.cuda.set_stream`` delegates to MUSA, and propagate
    any external callable override onto both ``cuda_wrapper`` and ``musa_module``.
    """
    if hasattr(original_cuda, "_set_stream_by_id") and hasattr(musa_module, "_set_stream_by_id"):
        setattr(original_cuda, "_set_stream_by_id", musa_module._set_stream_by_id)

    if not isinstance(original_cuda, ModuleType) or getattr(
        original_cuda, "_torchada_migrated_overrides", False
    ):
        return

    cuda_file = getattr(original_cuda, "__file__", None)
    cuda_dir = (os.path.dirname(os.path.abspath(cuda_file)) + os.sep) if cuda_file else None
    has_torch_natives = cuda_dir is not None or any(
        (getattr(v, "__module__", None) or "").startswith("torch.cuda")
        for v in original_cuda.__dict__.values()
    )
    if not has_torch_natives:
        return

    for name, value in list(original_cuda.__dict__.items()):
        if (
            name.startswith("_")
            or name in cuda_wrapper._INTERNAL_ATTRS
            or name in cuda_wrapper._WRAPPER_ONLY_ATTRS
            or name in cuda_wrapper._NO_REDIRECT
            or isinstance(value, ModuleType)
            or not callable(value)
            or not hasattr(musa_module, name)
            or value is getattr(musa_module, name)
            or (getattr(value, "__module__", None) or "").startswith("torch")
        ):
            continue
        code = getattr(value, "__code__", None)
        if cuda_dir is not None and code is not None:
            is_external = not os.path.abspath(code.co_filename).startswith(cuda_dir)
        else:
            mod = (
                getattr(value, "__module__", None) or getattr(type(value), "__module__", None) or ""
            )
            is_external = not mod.startswith(("torch.cuda", "torch._C", "builtins"))
        if is_external:
            setattr(cuda_wrapper, name, value)

    object.__setattr__(original_cuda, "_torchada_migrated_overrides", True)


class _CudaModuleWrapper(ModuleType):
    """
    A wrapper module that redirects torch.cuda to torch.musa,
    but keeps certain attributes (like is_available) pointing to the original.

    This allows downstream projects to detect MUSA platform using:
        torch.cuda.is_available()  # Returns False on MUSA (original behavior)
    While still using torch.cuda.* APIs that redirect to torch.musa.

    Resolved attributes are cached in __dict__ (~50ns lookup), and attribute
    writes/deletions synchronize bidirectionally between torch.cuda and
    torch.musa (except non-redirected attributes such as is_available, and the
    read-only device-capability queries, whose writes stay on the wrapper).
    """

    _INTERNAL_ATTRS = frozenset(
        {
            "_original_cuda",
            "_musa_module",
            "_force_cuda_available",
            "_cudart_wrapper",
            "_cuda_created_attrs",
            "_cuda_shadowed_originals",
        }
    )

    _WRAPPER_ONLY_ATTRS = frozenset({"cudart"})

    # Attributes that should NOT be redirected to torch.musa
    _NO_REDIRECT = {"is_available"}

    # Names whose writes stay on the wrapper.  They are read-only queries, and a
    # write-through would replace the torch.musa function the new value itself
    # calls: Transformer Engine's MUSA init assigns both names, and its device
    # properties wrapper reads torch.musa.get_device_properties, which recursed
    # into itself (RecursionError) once writes started syncing to torch.musa.
    _NO_WRITE_THROUGH = frozenset(
        {"get_device_capability", "get_device_properties", "_get_device_properties"}
    )

    # Special attribute mappings for attributes not at top level of torch_musa
    # Maps attribute name -> dot-separated path within torch_musa
    _SPECIAL_ATTRS = {
        "StreamContext": "core.stream.StreamContext",
        "streams": "core.stream",
        "_get_device_index": "core._utils._get_musa_device_index",
    }

    # Attribute name remappings (CUDA name -> MUSA name)
    # For CUDA-specific APIs that have different names in MUSA
    _REMAP_ATTRS = {
        "_device_count_nvml": "device_count",  # NVML is NVIDIA-specific
    }

    _REVERSE_REMAP_ATTRS = {
        "device_count": ("_device_count_nvml",),
    }

    # Resolve nested submodule aliases on read so submodule mutations stay live.
    _NO_CACHE = frozenset(_SPECIAL_ATTRS)

    def __init__(self, original_cuda, musa_module, force_cuda_available=False):
        super().__init__("torch.cuda")
        self._original_cuda = original_cuda
        self._musa_module = musa_module
        self._force_cuda_available = force_cuda_available
        self._cudart_wrapper = None
        self._cuda_created_attrs: Set[str] = set()
        self._cuda_shadowed_originals: Dict[str, Any] = {}
        _bind_musa_module_sync(musa_module, self)
        self._seed_initial_cache()
        _migrate_pre_import_cuda_overrides(original_cuda, musa_module, self)

    def _seed_initial_cache(self) -> None:
        if isinstance(self._musa_module, ModuleType):
            for name, value in list(self._musa_module.__dict__.items()):
                if (
                    name in self._INTERNAL_ATTRS
                    or name in self._WRAPPER_ONLY_ATTRS
                    or name in self._NO_REDIRECT
                    or name in self._NO_CACHE
                    or name.startswith("_torchada_")
                    or (name.startswith("__") and name.endswith("__"))
                ):
                    continue
                object.__setattr__(self, name, value)

        for name in self._NO_REDIRECT:
            if name in self._NO_CACHE:
                continue
            try:
                if name == "is_available" and self._force_cuda_available:
                    value = self._musa_module.is_available
                else:
                    value = getattr(self._original_cuda, name)
            except AttributeError:
                continue
            object.__setattr__(self, name, value)

        for name, dotted in self._SPECIAL_ATTRS.items():
            if name in self._NO_CACHE:
                continue
            try:
                obj = self._musa_module
                for part in dotted.split("."):
                    obj = getattr(obj, part)
            except AttributeError:
                continue
            object.__setattr__(self, name, obj)

        for name, target_name in self._REMAP_ATTRS.items():
            if name in self._NO_CACHE:
                continue
            try:
                value = getattr(self._musa_module, target_name)
            except AttributeError:
                continue
            object.__setattr__(self, name, value)

    def _set_musa_direct(self, name: str, value: Any) -> None:
        if isinstance(self._musa_module, ModuleType):
            object.__setattr__(self._musa_module, name, value)
        else:
            setattr(self._musa_module, name, value)

    def _del_musa_direct(self, name: str) -> None:
        if isinstance(self._musa_module, ModuleType):
            object.__delattr__(self._musa_module, name)
        else:
            delattr(self._musa_module, name)

    def _on_musa_attr_set(self, name: str, value: Any) -> None:
        if (
            name in self._INTERNAL_ATTRS
            or name in self._WRAPPER_ONLY_ATTRS
            or (name.startswith("__") and name.endswith("__"))
        ):
            return
        if name in self._NO_REDIRECT:
            if name == "is_available" and self._force_cuda_available and name not in self._NO_CACHE:
                object.__setattr__(self, name, value)
            return
        if name not in self._NO_CACHE:
            object.__setattr__(self, name, value)
        if name in self._REVERSE_REMAP_ATTRS:
            for cuda_alias in self._REVERSE_REMAP_ATTRS[name]:
                if cuda_alias in self.__dict__:
                    object.__setattr__(self, cuda_alias, value)

    def _on_musa_attr_del(self, name: str) -> None:
        if (
            name in self._INTERNAL_ATTRS
            or name in self._WRAPPER_ONLY_ATTRS
            or (name.startswith("__") and name.endswith("__"))
        ):
            return
        if name in self._NO_REDIRECT and not (
            name == "is_available" and self._force_cuda_available
        ):
            return
        if name in self.__dict__:
            object.__delattr__(self, name)
        if name in self._REVERSE_REMAP_ATTRS:
            for cuda_alias in self._REVERSE_REMAP_ATTRS[name]:
                if cuda_alias in self.__dict__:
                    object.__delattr__(self, cuda_alias)

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in self._INTERNAL_ATTRS
            or name in self._WRAPPER_ONLY_ATTRS
            or (name.startswith("__") and name.endswith("__"))
        ):
            object.__setattr__(self, name, value)
            return

        if name in self._NO_REDIRECT:
            if name == "is_available" and self._force_cuda_available:
                self._set_musa_direct(name, value)
            else:
                setattr(self._original_cuda, name, value)
            if name not in self._NO_CACHE:
                object.__setattr__(self, name, value)
            return

        if name in self._NO_WRITE_THROUGH:
            object.__setattr__(self, name, value)
            return

        if name in self._SPECIAL_ATTRS:
            parts = self._SPECIAL_ATTRS[name].split(".")
            parent = self._musa_module
            for part in parts[:-1]:
                parent = getattr(parent, part)
            leaf = parts[-1]
            if hasattr(parent, leaf):
                if name not in self._cuda_created_attrs:
                    self._cuda_shadowed_originals.setdefault(name, getattr(parent, leaf))
            else:
                self._cuda_created_attrs.add(name)
            setattr(parent, leaf, value)
            if hasattr(self._musa_module, "__dict__") and name in self._musa_module.__dict__:
                self._set_musa_direct(name, value)
            if name not in self._NO_CACHE:
                object.__setattr__(self, name, value)
            return

        if name in self._REMAP_ATTRS:
            if name not in self._NO_CACHE:
                object.__setattr__(self, name, value)
            return

        if hasattr(self._musa_module, name):
            if name not in self._cuda_created_attrs:
                self._cuda_shadowed_originals.setdefault(name, getattr(self._musa_module, name))
        else:
            self._cuda_created_attrs.add(name)
        self._set_musa_direct(name, value)
        if name not in self._NO_CACHE:
            object.__setattr__(self, name, value)
        if name in self._REVERSE_REMAP_ATTRS:
            for cuda_alias in self._REVERSE_REMAP_ATTRS[name]:
                if cuda_alias in self.__dict__:
                    object.__setattr__(self, cuda_alias, value)

    def __delattr__(self, name: str) -> None:
        if (
            name in self._INTERNAL_ATTRS
            or name in self._WRAPPER_ONLY_ATTRS
            or (name.startswith("__") and name.endswith("__"))
        ):
            object.__delattr__(self, name)
            return

        if name in self._NO_REDIRECT:
            had_local = name in self.__dict__
            if had_local:
                object.__delattr__(self, name)
            target = (
                self._musa_module
                if (name == "is_available" and self._force_cuda_available)
                else self._original_cuda
            )
            if name in self._cuda_created_attrs and hasattr(target, name):
                self._cuda_created_attrs.discard(name)
                if target is self._musa_module:
                    self._del_musa_direct(name)
                else:
                    delattr(target, name)
            elif not had_local:
                raise AttributeError(name)
            return

        if name in self._NO_WRITE_THROUGH:
            if name in self.__dict__:
                object.__delattr__(self, name)
                return
            raise AttributeError(name)

        if name in self._SPECIAL_ATTRS:
            had_any = False
            if name in self.__dict__:
                object.__delattr__(self, name)
                had_any = True
            parts = self._SPECIAL_ATTRS[name].split(".")
            parent = self._musa_module
            for part in parts[:-1]:
                parent = getattr(parent, part)
            leaf = parts[-1]
            if name in self._cuda_created_attrs:
                self._cuda_created_attrs.discard(name)
                if hasattr(parent, leaf):
                    delattr(parent, leaf)
                    had_any = True
            elif name in self._cuda_shadowed_originals:
                orig_val = self._cuda_shadowed_originals.pop(name)
                setattr(parent, leaf, orig_val)
                if hasattr(self._musa_module, "__dict__") and name in self._musa_module.__dict__:
                    self._set_musa_direct(name, orig_val)
                had_any = True
            if not had_any:
                raise AttributeError(name)
            return

        if name in self._REMAP_ATTRS:
            if name in self.__dict__:
                object.__delattr__(self, name)
                return
            raise AttributeError(name)

        had_local = name in self.__dict__
        if had_local:
            object.__delattr__(self, name)
        if name in self._cuda_created_attrs:
            self._cuda_created_attrs.discard(name)
            if hasattr(self._musa_module, name):
                self._del_musa_direct(name)
        elif name in self._cuda_shadowed_originals:
            orig_val = self._cuda_shadowed_originals.pop(name)
            self._set_musa_direct(name, orig_val)
            had_local = True
        elif not had_local:
            raise AttributeError(name)
        if name in self._REVERSE_REMAP_ATTRS:
            for cuda_alias in self._REVERSE_REMAP_ATTRS[name]:
                if cuda_alias in self.__dict__:
                    object.__delattr__(self, cuda_alias)

    def cudart(self):
        """
        Return a CUDA runtime wrapper that translates to MUSA runtime.

        This allows code like `torch.cuda.cudart().cudaHostRegister(...)` to work
        on MUSA by translating to the equivalent MUSA runtime calls.
        """
        if self._cudart_wrapper is None:
            if hasattr(self._musa_module, "musart"):
                musart_module = self._musa_module.musart()
                self._cudart_wrapper = _CudartWrapper(musart_module)
            else:
                # Fallback to original if musart not available
                return self._original_cuda.cudart()
        return self._cudart_wrapper

    def __getattr__(self, name):
        # Keep original is_available behavior
        if name in self._NO_REDIRECT:
            if name == "is_available" and self._force_cuda_available:
                value = self._musa_module.is_available
            else:
                value = getattr(self._original_cuda, name)
            # Cache in __dict__ for faster subsequent access
            if name not in self._NO_CACHE:
                object.__setattr__(self, name, value)
            return value

        # Handle special attributes that need nested lookup
        if name in self._SPECIAL_ATTRS:
            obj = self._musa_module
            for part in self._SPECIAL_ATTRS[name].split("."):
                obj = getattr(obj, part)
            # Cache the resolved value
            if name not in self._NO_CACHE:
                object.__setattr__(self, name, obj)
            return obj

        # Handle attribute name remapping (CUDA-specific names -> MUSA equivalents)
        if name in self._REMAP_ATTRS:
            value = getattr(self._musa_module, self._REMAP_ATTRS[name])
            # Cache the resolved value
            if name not in self._NO_CACHE:
                object.__setattr__(self, name, value)
            return value

        # Redirect everything else to torch.musa
        value = getattr(self._musa_module, name)
        # Cache the resolved value for faster subsequent access
        # This is safe because module attributes don't change at runtime
        if name not in self._NO_CACHE:
            object.__setattr__(self, name, value)
        return value

    def __dir__(self):
        # Combine attributes from both modules
        attrs = set(dir(self._musa_module))
        attrs.update(self._NO_REDIRECT)
        attrs.add("cudart")
        return list(attrs)


# Store original torch.cuda module before patching
_original_torch_cuda = None


@patch_function
@requires_import("torch_musa")
def _patch_torch_cuda_module():
    """
    Patch torch.cuda to redirect to torch.musa on MUSA platform.

    This allows developers to use torch.cuda.* APIs transparently.

    Note: torch.cuda.is_available() is NOT redirected - it keeps the original
    behavior to allow downstream projects to detect the platform properly.
    """
    global _original_torch_cuda

    # torch_musa registers itself as torch.musa when imported
    # Now patch torch.cuda to point to torch.musa (which is torch_musa)
    if hasattr(torch, "musa"):
        # Save original torch.cuda before patching
        if _original_torch_cuda is None:
            _original_torch_cuda = torch.cuda

        # Create wrapper module that redirects most things to torch.musa
        # but keeps is_available pointing to the original
        force_cuda_available = _force_cuda_available_enabled()
        if force_cuda_available:
            logger.info(
                "%s is set: torch.cuda.is_available() reports torch.musa.is_available()",
                _FORCE_CUDA_AVAILABLE_ENV,
            )
        cuda_wrapper = _CudaModuleWrapper(
            _original_torch_cuda,
            torch.musa,
            force_cuda_available=force_cuda_available,
        )

        # Replace torch.cuda with our wrapper in sys.modules
        # This makes 'from torch.cuda import ...' work
        sys.modules["torch.cuda"] = cuda_wrapper

        # Also patch torch.cuda attribute directly
        torch.cuda = cuda_wrapper

        # Patch torch.cuda.amp
        if hasattr(torch.musa, "amp"):
            sys.modules["torch.cuda.amp"] = torch.musa.amp

        # PyTorch 2.11 Dynamo guards access torch.cuda.streams.Stream.  The
        # torch_musa stream module lives at torch_musa.core.stream and is not
        # exported as torch_musa.streams, so expose the CUDA-compatible module
        # path without replacing any stream implementation.
        try:
            import torch_musa.core.stream as musa_streams

            if not hasattr(torch.musa, "streams"):
                torch.musa.streams = musa_streams
            sys.modules["torch.cuda.streams"] = musa_streams
        except ImportError:
            pass

        # Patch torch.cuda.graphs - MUSAGraph should be accessible as CUDAGraph
        if hasattr(torch.musa, "graphs"):
            sys.modules["torch.cuda.graphs"] = torch.musa.graphs

        # Add CUDAGraph alias pointing to MUSAGraph
        if hasattr(torch.musa, "MUSAGraph") and not hasattr(torch.musa, "CUDAGraph"):
            torch.musa.CUDAGraph = torch.musa.MUSAGraph

        # Patch torch.cuda.memory
        if hasattr(torch.musa, "memory"):
            musa_memory_module = torch.musa.memory
            if musa_memory_module is not None:
                sys.modules["torch.cuda.memory"] = musa_memory_module
                # Add CUDAPluggableAllocator alias pointing to MUSAPluggableAllocator
                if hasattr(musa_memory_module, "MUSAPluggableAllocator"):
                    musa_memory_module.CUDAPluggableAllocator = (
                        musa_memory_module.MUSAPluggableAllocator
                    )

                # Inject CUDA-compatible memory pool functions from C++ extension
                # These functions (_cuda_beginAllocateCurrentThreadToPool, etc.) are
                # implemented in torchada's C++ extension to provide CUDA API compatibility
                # for torch_musa's memory pool allocator.
                cpp_ops_module = get_module()
                if cpp_ops_module is not None:
                    for func_name in [
                        "_cuda_beginAllocateCurrentThreadToPool",
                        "_cuda_endAllocateToPool",
                        "_cuda_releasePool",
                    ]:
                        func = getattr(cpp_ops_module, func_name, None)
                        if func is not None:
                            setattr(musa_memory_module, func_name, func)

        # Patch torch.cuda.graph context manager to accept cuda_graph= keyword
        # MUSA's graph class uses musa_graph= but CUDA code uses cuda_graph=
        _patch_graph_context_manager()

        # Install transparent CUDA-graph executable rotation so deep models can
        # use piecewise CUDA graphs despite the MUSA driver's ~2048 live-executable
        # per-process cap. Zero-cost until the cap is exceeded; disable with
        # TORCHADA_GRAPH_ROTATION=0.
        try:
            from ._graph_rotation import install as _install_graph_rotation

            _install_graph_rotation()
        except Exception as _rot_exc:  # noqa: BLE001
            warnings.warn(f"torchada graph-exec rotation install failed: {_rot_exc!r}")

        # Patch torch.cuda.nccl -> torch.musa.mccl
        if hasattr(torch.musa, "mccl"):
            sys.modules["torch.cuda.nccl"] = torch.musa.mccl

        # Patch torch.cuda.profiler
        if hasattr(torch.musa, "profiler"):
            sys.modules["torch.cuda.profiler"] = torch.musa.profiler

        # Patch torch.cuda.nvtx - use our stub since MUSA doesn't have nvtx
        try:
            from .cuda import nvtx as nvtx_stub

            sys.modules["torch.cuda.nvtx"] = nvtx_stub
            torch.musa.nvtx = nvtx_stub
        except ImportError:
            pass

        # Patch torch.cuda.random - use torchada.cuda.random module
        if not hasattr(torch.musa, "random"):
            try:
                from .cuda import random as random_stub

                sys.modules["torch.cuda.random"] = random_stub
                torch.musa.random = random_stub
            except ImportError:
                pass

        # Patch missing _lazy_call from torch_musa.core._lazy_init
        # torch_musa only maps _lazy_init but not _lazy_call
        # This is needed for code that does: from torch.cuda import _lazy_call
        # We add it to torch.musa so _CudaModuleWrapper can redirect it
        try:
            from torch_musa.core._lazy_init import _lazy_call

            # Only add if not already present (forward compatible with torch_musa fix)
            if not hasattr(torch.musa, "_lazy_call"):
                torch.musa._lazy_call = _lazy_call
        except ImportError:
            pass

        # Add _is_compiled to torch_musa if not present
        # This is needed for code that checks torch.cuda._is_compiled()
        # (e.g., vLLM's CUDA kernel availability checks)
        if not hasattr(torch.musa, "_is_compiled"):
            torch.musa._is_compiled = lambda: True


@patch_function
@requires_import("torch.distributed")
def _patch_distributed_backend():
    """
    Patch torch.distributed to automatically use MCCL when NCCL is requested.

    This allows code using 'nccl' backend to work transparently on MUSA.
    """
    global _original_init_process_group

    import torch.distributed as dist

    if _original_init_process_group is not None:
        # Already patched
        return

    _original_init_process_group = dist.init_process_group

    @functools.wraps(_original_init_process_group)
    def patched_init_process_group(
        backend: Optional[str] = None,
        init_method: Optional[str] = None,
        timeout=None,
        world_size: int = -1,
        rank: int = -1,
        store=None,
        group_name: str = "",
        pg_options=None,
        device_id=None,
    ):
        backend = _translate_process_group_backend(backend)

        # Translate device_id if it's a cuda device
        if device_id is not None:
            device_id = _translate_device(device_id)

        # Build kwargs for the original function
        kwargs = {
            "backend": backend,
            "init_method": init_method,
            "world_size": world_size,
            "rank": rank,
            "store": store,
            "group_name": group_name,
            "pg_options": pg_options,
            "device_id": device_id,
        }
        if timeout is not None:
            kwargs["timeout"] = timeout

        return _original_init_process_group(**kwargs)

    dist.init_process_group = patched_init_process_group

    # Also patch new_group to translate 'nccl' to 'mccl'
    original_new_group = dist.new_group

    # Cache the check for device_id support (added in torch 2.6)
    _new_group_has_device_id = _has_param(original_new_group, "device_id")

    @functools.wraps(original_new_group)
    def patched_new_group(
        ranks=None,
        timeout=None,
        backend=None,
        pg_options=None,
        use_local_synchronization=False,
        group_desc=None,
        device_id=None,
    ):
        backend = _translate_process_group_backend(backend)

        # Build kwargs for the original function
        kwargs = {
            "ranks": ranks,
            "backend": backend,
            "pg_options": pg_options,
            "use_local_synchronization": use_local_synchronization,
            "group_desc": group_desc,
        }

        # Translate device_id if it's a cuda device (only if supported by torch version)
        if device_id is not None and _new_group_has_device_id:
            kwargs["device_id"] = _translate_device(device_id)

        if timeout is not None:
            kwargs["timeout"] = timeout

        return original_new_group(**kwargs)

    dist.new_group = patched_new_group


@patch_function
def _patch_tensor_is_cuda():
    """
    Patch torch.Tensor.is_cuda property to return True for MUSA tensors.

    This allows code that checks tensor.is_cuda to work on MUSA.
    We patch the is_cuda property to also return True for MUSA tensors.

    Performance: Uses try/except with direct attribute access for speed.
    Benchmarks show getattr(self, 'is_musa', False) is faster than self.device.type.
    """
    # Store the original is_cuda property (it's a getset_descriptor)
    original_is_cuda = torch.Tensor.is_cuda

    @property
    def patched_is_cuda(self):
        """Return True if tensor is on CUDA or MUSA device."""
        # Check original is_cuda first (fast path for actual CUDA tensors)
        # Use direct property access - original_is_cuda is a getset_descriptor
        result = original_is_cuda.__get__(self)
        if result:
            return True
        # Check if tensor is on MUSA device
        # Use try/except with direct attribute access - faster than getattr with default
        try:
            return self.is_musa
        except AttributeError:
            return False

    # Replace is_cuda with our patched version
    torch.Tensor.is_cuda = patched_is_cuda


@patch_function
@requires_import("torch_musa.core.stream")
def _patch_stream_cuda_stream():
    """
    Patch MUSA Stream class to add cuda_stream property.

    This allows code that accesses stream.cuda_stream to work on MUSA.
    The cuda_stream property returns the same value as musa_stream.
    """
    from torch_musa.core.stream import Stream as MUSAStream

    # Add cuda_stream property that returns musa_stream
    if not hasattr(MUSAStream, "cuda_stream"):

        @property
        def cuda_stream(self):
            """Return the underlying stream pointer (same as musa_stream)."""
            return self.musa_stream

        MUSAStream.cuda_stream = cuda_stream


def _install_event_cuda_event(event_cls):
    """Add ``cuda_event`` read-only property alias returning ``musa_event``."""
    if not hasattr(event_cls, "cuda_event"):

        @property
        def cuda_event(self):
            """Return the underlying event pointer (same as musa_event)."""
            return self.musa_event

        event_cls.cuda_event = cuda_event


@patch_function
@requires_import("torch_musa.core.stream")
def _patch_event_cuda_event():
    """Patch MUSA Event class to add ``cuda_event`` property (matching ``Stream.cuda_stream``)."""
    from torch_musa.core.stream import Event as MUSAEvent

    _install_event_cuda_event(MUSAEvent)


_MUSART_SONAMES = tuple(
    dict.fromkeys(
        (
            "libmusart.so.2",
            "libmusart.so",
            "libmusart.so.1",
            *(
                (
                    os.path.join(os.environ["MUSA_HOME"], "lib", "libmusart.so"),
                    os.path.join(os.environ["MUSA_HOME"], "lib64", "libmusart.so"),
                )
                if os.environ.get("MUSA_HOME")
                else ()
            ),
            "/usr/local/musa/lib/libmusart.so",
            "/usr/local/musa/lib64/libmusart.so",
            "/opt/musa/lib/libmusart.so",
            "/opt/musa/lib64/libmusart.so",
        )
    )
)


def _load_musart_device_sync():
    """Bind ``musaDeviceSynchronize`` from the loaded MUSA runtime via ``ctypes.CDLL``."""
    import ctypes

    cdll_cls = _original_ctypes_CDLL or ctypes.CDLL
    rtld_noload = getattr(os, "RTLD_NOLOAD", 0)
    modes = (os.RTLD_NOW | rtld_noload, os.RTLD_NOW) if rtld_noload else (os.RTLD_NOW,)
    for mode in modes:
        for soname in _MUSART_SONAMES:
            try:
                lib = cdll_cls(soname, mode=mode)
                fn = lib.musaDeviceSynchronize
                fn.argtypes = []
                fn.restype = ctypes.c_int
                return fn
            except (OSError, AttributeError, TypeError):
                continue
    return None


def _install_gil_free_musa_synchronize(
    musac_module, musa_version, sync_fn, *, profiler_enabled_fn=None
):
    """Wrap ``musac_module._musa_synchronize`` on known ``torch_musa < 2.13.0.post2``."""
    parsed_version = version_of(musa_version)
    if not parsed_version.is_known or parsed_version >= "2.13.0.post2":
        return False
    original_sync = getattr(musac_module, "_musa_synchronize", None)
    if (
        original_sync is None
        or sync_fn is None
        or getattr(original_sync, "_torchada_gil_free", False) is True
    ):
        return False
    if profiler_enabled_fn is None:
        profiler_enabled_fn = getattr(getattr(torch, "autograd", None), "_profiler_enabled", None)

    def _musa_synchronize():
        """Synchronize the active MUSA device while releasing the Python GIL."""
        if profiler_enabled_fn is not None and profiler_enabled_fn():
            return original_sync()
        rc = sync_fn()
        if rc != 0:
            original_sync()
            raise RuntimeError(f"musaDeviceSynchronize failed with error {rc}")

    _musa_synchronize._torchada_gil_free = True
    _musa_synchronize.__wrapped__ = original_sync
    musac_module._musa_synchronize = _musa_synchronize
    return True


@patch_function
@requires_import("torch_musa")
def _patch_musa_synchronize_gil():
    """Release the GIL during ``_musa_synchronize`` on known ``torch_musa < 2.13.0.post2``.

    ``torch.musa.synchronize()``, ``torch.cuda.synchronize()``, and
    ``torch.accelerator.synchronize()`` all converge on
    ``torch_musa._MUSAC._musa_synchronize()`` after device selection. Releases
    prior to ``torch_musa 2.13.0.post2`` block in ``PyMusaSynchronize`` without
    ``py::gil_scoped_release``; ``2.13.0.post2`` and later release the GIL in
    C++, so this shim stays disarmed on ``>= 2.13.0.post2`` and unknown builds.
    """
    import torch_musa

    musac_module = getattr(torch_musa, "_MUSAC", None)
    if musac_module is None:
        return
    musa_version = getattr(torch_musa, "__version__", None) or getattr(
        getattr(torch, "musa", None), "__version__", None
    )
    parsed_version = version_of(musa_version)
    if not parsed_version.is_known or parsed_version >= "2.13.0.post2":
        return
    _install_gil_free_musa_synchronize(musac_module, musa_version, _load_musart_device_sync())


@patch_function
@requires_import("torch_musa")
def _patch_autocast():
    """
    Ensure torch.amp.autocast and the legacy torch.autocast alias work with
    'cuda' device_type on MUSA.
    """
    if not hasattr(torch, "amp") or not hasattr(torch.amp, "autocast"):
        return

    original_autocast = torch.amp.autocast

    class PatchedAutocast(original_autocast):
        def __init__(self, device_type, *args, **kwargs):
            # Translate 'cuda' to 'musa'
            if device_type == "cuda":
                device_type = "musa"
            super().__init__(device_type, *args, **kwargs)

    torch.amp.autocast = PatchedAutocast

    # torch.autocast is a separate alias bound at torch import time, so replacing
    # torch.amp.autocast leaves it pointing at the untranslated class. Retarget it so
    # the legacy spelling casts on MUSA as well; torch may drop the alias in a future
    # release, in which case there is nothing to retarget.
    if hasattr(torch, "autocast"):
        torch.autocast = PatchedAutocast


@patch_function
@requires_import("torch_musa")
def _patch_profiler_activity():
    """
    Patch torch.profiler.profile to translate ProfilerActivity.CUDA to PrivateUse1 on MUSA.

    On MUSA, ProfilerActivity.CUDA doesn't work - you need to use ProfilerActivity.PrivateUse1.
    Simply assigning `ProfilerActivity.CUDA = ProfilerActivity.PrivateUse1` doesn't work because
    ProfilerActivity is an enum. Instead, we wrap the profile() function to translate
    CUDA activities to PrivateUse1 in the activities list.
    """
    if not hasattr(torch, "profiler") or not hasattr(torch.profiler, "profile"):
        return

    original_profile = torch.profiler.profile

    def _translate_activities(activities):
        """Translate ProfilerActivity.CUDA to PrivateUse1 on MUSA."""
        if activities is None:
            return None

        translated = []
        for activity in activities:
            if activity == torch.profiler.ProfilerActivity.CUDA:
                # On MUSA, use PrivateUse1 instead of CUDA
                translated.append(torch.profiler.ProfilerActivity.PrivateUse1)
            else:
                translated.append(activity)
        return translated

    class ProfileWrapper:
        """Wrapper for torch.profiler.profile that translates CUDA activities."""

        def __init__(self, *args, activities=None, **kwargs):
            translated_activities = _translate_activities(activities)
            self._profiler = original_profile(*args, activities=translated_activities, **kwargs)

        def __enter__(self):
            return self._profiler.__enter__()

        def __exit__(self, *args):
            return self._profiler.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self._profiler, name)

    torch.profiler.profile = ProfileWrapper


@patch_function
@requires_import("torch_musa")
def _patch_musa_warnings():
    """
    Suppress noisy MUSA-specific warnings from torch_musa.

    These warnings are informational but can clutter logs:
    - "In musa autocast, but the target dtype is not supported. Disabling autocast."
    - "Unsupported qk_head_dim: X v_head_dim: Y for FlashAttention in MUSA backend"

    We suppress them using Python's warnings.filterwarnings().
    """
    # Suppress autocast dtype warning from torch/amp/autocast_mode.py
    # This happens when autocast is used with unsupported dtypes on MUSA
    warnings.filterwarnings(
        "ignore",
        message=r"In musa autocast, but the target dtype is not supported.*",
        category=UserWarning,
    )

    # Suppress FlashAttention unsupported dimension warning from torch_musa
    # This happens when SDP attention is used with unsupported head dimensions
    warnings.filterwarnings(
        "ignore",
        message=r"Unsupported qk_head_dim:.*for FlashAttention in MUSA backend.*",
        category=UserWarning,
    )


@patch_function
@requires_import("torch_musa")
def _patch_library_impl():
    """
    Patch torch.library.Library.impl() to translate CUDA dispatch keys to PrivateUse1.

    On MUSA, tensors dispatch to PrivateUse1, not CUDA. When code registers custom ops
    with CUDA backends, they won't work with MUSA tensors. This patch automatically
    translates CUDA dispatch keys to PrivateUse1 equivalents:

        CUDA -> PrivateUse1 (except in the ``bitsandbytes`` namespace, where
            CUDA registrations stay on CUDA so that CUDA-only kernels do not
            shadow native MUSA or composite implementations)
        AutogradCUDA -> AutogradPrivateUse1
        AutocastCUDA -> AutocastPrivateUse1
        SparseCUDA -> SparsePrivateUse1
        SparseCsrCUDA -> SparseCsrPrivateUse1
        QuantizedCUDA -> QuantizedPrivateUse1
        NestedTensorCUDA -> NestedTensorPrivateUse1

    This patch preserves the full original signature including the with_keyset parameter.

    Example of code that needs this patch:
        my_lib.impl(op_name, op_func, "CUDA")  # Now works on MUSA!
        my_lib.impl(op_name, op_func, "Autograd", with_keyset=True)  # Also works!
        my_lib.impl(op_name, op_func, "Autograd", with_keyset=True, allow_override=True)  # Also works!
    """
    if not hasattr(torch, "library") or not hasattr(torch.library, "Library"):
        return

    original_impl = torch.library.Library.impl

    # Mapping of CUDA dispatch keys to PrivateUse1 equivalents
    cuda_dispatch_key_map = {
        "CUDA": "PrivateUse1",
        "AutogradCUDA": "AutogradPrivateUse1",
        "AutocastCUDA": "AutocastPrivateUse1",
        "SparseCUDA": "SparsePrivateUse1",
        "SparseCsrCUDA": "SparseCsrPrivateUse1",
        "QuantizedCUDA": "QuantizedPrivateUse1",
        "NestedTensorCUDA": "NestedTensorPrivateUse1",
    }

    def patched_impl(self, *args, **kwargs):
        # Translate CUDA dispatch keys to PrivateUse1 equivalents for MUSA compatibility
        sig = inspect.signature(original_impl)
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()

        dispatch_key = bound.arguments.get("dispatch_key")
        # Keep bitsandbytes CUDA registrations on CUDA (see docstring).
        if dispatch_key in cuda_dispatch_key_map and not (
            dispatch_key == "CUDA" and self.ns == "bitsandbytes"
        ):
            bound.arguments["dispatch_key"] = cuda_dispatch_key_map[dispatch_key]

        return original_impl(*bound.args, **bound.kwargs)

    torch.library.Library.impl = patched_impl


@patch_function
@requires_import("torch_musa")
def _patch_torch_c_exports():
    """
    Patch torch._C to include MUSA-specific functions from torch_musa._MUSAC.

    Some functions like _storage_Use_Count exist in torch_musa._MUSAC but not
    in torch._C. Code that tries to do:
        from torch._C import _storage_Use_Count
    will fail without this patch.

    This patch adds missing functions from torch_musa._MUSAC to torch._C.
    """
    import torch_musa

    if not hasattr(torch_musa, "_MUSAC"):
        return

    musac = torch_musa._MUSAC

    # List of functions/classes to copy from _MUSAC to torch._C
    # These are commonly imported by downstream code
    _MUSAC_EXPORTS = [
        "_storage_Use_Count",
        # PyTorch's MUSA build exposes host allocator cleanup through
        # torch_musa._MUSAC. Keep the legacy CUDA-authored name available to
        # downstream projects such as MagiCompiler.
        "_host_emptyCache",
        # Add more as needed
    ]

    for name in _MUSAC_EXPORTS:
        if hasattr(musac, name) and not hasattr(torch._C, name):
            setattr(torch._C, name, getattr(musac, name))

    # CUDA-named symbols that downstream code (e.g. torch._inductor's
    # cudagraph_trees, reached via torch.compiler.cudagraph_mark_step_begin)
    # imports from torch._C once torch.backends.cuda.is_built() reports True
    # (which torchada itself enables on MUSA). Alias each to its real MUSA
    # counterpart so the import chain keeps working.
    _CUDA_TO_MUSA_C_EXPORTS = {
        "_cuda_CUDAAllocator_AllocatorState": "_musa_MUSAAllocator_AllocatorState",
        # cuBLAS-named bindings that torch's Python layer calls but this build
        # only binds under their muBLAS names.
        "_cuda_clearCublasWorkspaces": "_musa_clearMublasWorkspaces",
        "_cuda_getCurrentBlasHandle": "_musa_getCurrentBlasHandle",
    }

    for cuda_name, musa_name in _CUDA_TO_MUSA_C_EXPORTS.items():
        if not hasattr(torch._C, cuda_name) and hasattr(musac, musa_name):
            setattr(torch._C, cuda_name, getattr(musac, musa_name))

    # torch._C._cuda_getCurrentRawStream has no _MUSAC counterpart: the MUSA
    # torch build drops the binding, and downstream CUDA backends (e.g.
    # bitsandbytes) read it at import time. Synthesize it from torch_musa's
    # stream API. Resolve through torch.musa (not torch.cuda) so this patch
    # does not depend on _patch_torch_cuda_module or _patch_stream_cuda_stream
    # having run first in the registry.
    if not hasattr(torch._C, "_cuda_getCurrentRawStream"):

        def _cuda_getCurrentRawStream(device):
            return torch.musa.current_stream(device).musa_stream

        torch._C._cuda_getCurrentRawStream = _cuda_getCurrentRawStream


@patch_function
@requires_import("torch_musa")
def _patch_backends_cuda():
    """
    Patch torch.backends.cuda to work on MUSA platform.

    This patches:
    - is_built() to return True when MUSA is available (since we're using
      torch.cuda APIs that are redirected to MUSA)
    - torch.backends.cuda.matmul attribute access to MUSA matmul semantics
    """
    if not hasattr(torch, "backends") or not hasattr(torch.backends, "cuda"):
        return

    # Patch is_built() to return True when MUSA is available
    # This allows code that checks torch.backends.cuda.is_built() to proceed
    original_is_built = torch.backends.cuda.is_built

    # Cache the result since it won't change at runtime
    _is_built_cache = {}

    def patched_is_built():
        if "result" not in _is_built_cache:
            # On MUSA platform, report as "built" since we redirect cuda->musa.
            # Use is_musa_platform() instead of torch.musa.is_available() so this
            # works even when no GPU card is present (build-only environments).
            if is_musa_platform():
                _is_built_cache["result"] = True
            else:
                _is_built_cache["result"] = original_is_built()
        return _is_built_cache["result"]

    torch.backends.cuda.is_built = patched_is_built

    _patch_sdp_backend_functions()

    if not (
        is_musa_platform()
        and hasattr(torch.backends, "musa")
        and hasattr(torch.backends.musa, "matmul")
        and hasattr(torch.backends.cuda, "matmul")
    ):
        return

    cuda_matmul = torch.backends.cuda.matmul
    musa_matmul = torch.backends.musa.matmul
    matmul_class = cuda_matmul.__class__
    original_getattr = matmul_class.__getattr__
    original_setattr = matmul_class.__setattr__

    try:
        _ = cuda_matmul.fp32_precision
        has_native_fp32_precision = True
    except AttributeError:
        has_native_fp32_precision = False

    def patched_getattr(self, name):
        if name == "fp32_precision" and not has_native_fp32_precision:
            return torch.get_float32_matmul_precision()
        try:
            return getattr(musa_matmul, name)
        except (AttributeError, AssertionError):
            return original_getattr(self, name)

    def patched_setattr(self, name, value):
        if name == "fp32_precision" and not has_native_fp32_precision:
            return torch.set_float32_matmul_precision(value)
        try:
            return setattr(musa_matmul, name, value)
        except (AttributeError, AssertionError):
            return original_setattr(self, name, value)

    matmul_class.__getattr__ = patched_getattr
    matmul_class.__setattr__ = patched_setattr


_SDP_BACKEND_FUNCTIONS = (
    "enable_cudnn_sdp",
    "cudnn_sdp_enabled",
    "enable_flash_sdp",
    "flash_sdp_enabled",
    "enable_mem_efficient_sdp",
    "mem_efficient_sdp_enabled",
    "enable_math_sdp",
    "math_sdp_enabled",
)


def _patch_sdp_backend_functions():
    """Forward CUDA SDPA toggles to a matching MUSA backend when available.

    ``torch.backends.cuda`` exposes the SDPA feature flags even in builds where
    the MUSA backend has no corresponding Python API.  Calling those CUDA
    functions can then mutate a CUDA-only implementation or fail while a
    MUSA-only model is selecting its attention backend.  Keep the CUDA
    implementation untouched unless ``torch.backends.musa`` explicitly
    provides the same callable.  This also keeps the shim compatible with
    torch_musa releases that expose only a subset of the SDPA controls.
    """
    if not is_musa_platform():
        return

    backends = getattr(torch, "backends", None)
    cuda_backend = getattr(backends, "cuda", None)
    musa_backend = getattr(backends, "musa", None)
    if cuda_backend is None or musa_backend is None:
        return

    for name in _SDP_BACKEND_FUNCTIONS:
        cuda_fn = getattr(cuda_backend, name, None)
        musa_fn = getattr(musa_backend, name, None)
        if not callable(cuda_fn) or not callable(musa_fn):
            continue
        if getattr(cuda_fn, "_torchada_musa_sdp_wrapper", False):
            continue

        @functools.wraps(cuda_fn)
        def sdp_wrapper(*args, _musa_fn=musa_fn, **kwargs):
            return _musa_fn(*args, **kwargs)

        sdp_wrapper._torchada_musa_sdp_wrapper = True
        setattr(cuda_backend, name, sdp_wrapper)


@patch_function
@requires_import("torchada.utils.cpp_extension", "torch.utils.cpp_extension")
def _patch_cpp_extension():
    """
    Patch torch.utils.cpp_extension to use torchada's MUSA-compatible versions.

    This allows developers to use standard imports like:
        from torch.utils.cpp_extension import CUDAExtension, BuildExtension

    And have them work transparently on MUSA platform.

    Also patches include_paths and library_paths to support both:
    - PyTorch < 2.6: include_paths(cuda=True)
    - PyTorch 2.6+: include_paths(device_type="cuda")
    """
    import torch.utils.cpp_extension as torch_cpp_ext

    from .utils import cpp_extension as torchada_cpp_ext

    # Patch the key classes and functions
    torch_cpp_ext.CUDAExtension = torchada_cpp_ext.CUDAExtension
    torch_cpp_ext.BuildExtension = torchada_cpp_ext.BuildExtension
    torch_cpp_ext.CUDA_HOME = torchada_cpp_ext.CUDA_HOME

    # Patch include_paths and library_paths to handle both old and new signatures
    # and to correctly translate "cuda" to MUSA on MUSA platform
    torch_cpp_ext.include_paths = torchada_cpp_ext.include_paths
    torch_cpp_ext.library_paths = torchada_cpp_ext.library_paths

    # Also update sys.modules entry
    sys.modules["torch.utils.cpp_extension"] = torch_cpp_ext


@patch_function
@requires_import("torch._inductor.autotune_process")
def _patch_autotune_process():
    """
    Patch torch._inductor.autotune_process to use MUSA_VISIBLE_DEVICES on MUSA platform.

    The autotune subprocess uses CUDA_VISIBLE_DEVICES to control GPU visibility.
    On MUSA platform, we need to use MUSA_VISIBLE_DEVICES instead.

    Reference: https://github.com/pytorch/pytorch/blob/main/torch/_inductor/autotune_process.py#L61
    """
    import torch._inductor.autotune_process as autotune_process

    # Patch the CUDA_VISIBLE_DEVICES constant to use MUSA_VISIBLE_DEVICES
    if hasattr(autotune_process, "CUDA_VISIBLE_DEVICES"):
        autotune_process.CUDA_VISIBLE_DEVICES = "MUSA_VISIBLE_DEVICES"


@patch_function
@requires_import("torch_musa", "torch.nn.attention.flex_attention")
def _patch_validate_device():
    """
    Patch torch.nn.attention.flex_attention._validate_device to accept MUSA devices.

    The original upstream validator only allows certain device types (cuda, cpu, etc.)
    and rejects MUSA tensors. Instead of replacing the entire function (which varies
    across PyTorch versions), this wraps the original and short-circuits for MUSA
    devices, delegating all other cases to the upstream implementation.
    """
    import torch.nn.attention.flex_attention

    _orig_validate_device = None
    if hasattr(torch.nn.attention.flex_attention, "_validate_device"):
        _orig_validate_device = torch.nn.attention.flex_attention._validate_device

    def _validate_device(query, key, value):
        if query.device.type == "musa" or _orig_validate_device is None:
            return
        return _orig_validate_device(query, key, value)

    torch.nn.attention.flex_attention._validate_device = _validate_device


@patch_function
@requires_import("flash_attn_interface")
def _patch_flash_attn():
    """
    Redirect sgl_kernel.flash_attn imports to the MUSA flash_attn_interface package.

    On CUDA (NVIDIA), sgl_kernel provides its own flash_attn submodule:
        from sgl_kernel.flash_attn import flash_attn_varlen_func

    On MUSA, the mate package provides an equivalent flash_attn_interface package.
    This patch registers flash_attn_interface as sgl_kernel.flash_attn and
    sgl_fa3 in sys.modules so that code using either interface works
    transparently on MUSA.

    If sgl_kernel is not installed, a stub module is created so that
    sgl_kernel.flash_attn imports still resolve correctly.
    """
    import flash_attn_interface

    # Ensure sgl_kernel package exists in sys.modules.
    # First try to import the real package; only create a stub if it's truly not installed.
    if "sgl_kernel" not in sys.modules:
        try:
            import sgl_kernel  # noqa: F401
        except ImportError:
            sgl_kernel_stub = ModuleType("sgl_kernel")
            sgl_kernel_stub.__path__ = []  # Make it a package
            sgl_kernel_stub.__package__ = "sgl_kernel"
            sys.modules["sgl_kernel"] = sgl_kernel_stub

    # Register flash_attn_interface as sgl_kernel.flash_attn submodule
    sgl_kernel = sys.modules["sgl_kernel"]
    sgl_kernel.flash_attn = flash_attn_interface
    sys.modules["sgl_kernel.flash_attn"] = flash_attn_interface
    sys.modules.setdefault("sgl_fa3", flash_attn_interface)

    # Newer callers (e.g. sglang's FA3 path) pass an ``only_qv`` argument to the
    # flash attention entry points. The MUSA flash_attn_interface package does
    # not implement that parameter yet and would otherwise raise
    # ``TypeError: ... got an unexpected keyword argument 'only_qv'``. Wrap the
    # flash attention functions so the argument is dropped before delegating,
    # but only for implementations we can prove ignore it (see
    # ``_accepts_only_qv``), so a future native implementation -- or one that
    # forwards the argument -- is passed through untouched. Mutating the
    # functions on the module in place keeps ``sgl_kernel.flash_attn`` and
    # ``flash_attn_interface`` pointing at the same (wrapped) callables.
    _ignore_only_qv_param = "_torchada_ignores_only_qv"

    def _drop_only_qv(original: Callable) -> Callable:
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            kwargs.pop("only_qv", None)
            return original(*args, **kwargs)

        setattr(wrapper, _ignore_only_qv_param, True)
        return wrapper

    def _accepts_only_qv(func: Callable) -> bool:
        # Be conservative so a meaningful ``only_qv`` is never silently dropped:
        # report False (i.e. safe to strip) only when the signature is
        # introspectable AND declares no ``only_qv`` parameter AND accepts no
        # arbitrary ``**kwargs`` (which could forward ``only_qv`` onward).
        # Anything we can't prove ignores the argument is left untouched.
        try:
            params = inspect.signature(func).parameters
        except (ValueError, TypeError):
            return True
        if "only_qv" in params:
            return True
        return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    # Harden every public flash attention entry point the module advertises,
    # plus a few well-known names in case the package exposes them lazily via a
    # module-level ``__getattr__`` (PEP 562), which would keep them out of
    # ``dir()``. flash_attn_varlen_func and flash_attn_with_kvcache are the ones
    # sglang's FA3 path forwards ``only_qv`` into.
    candidate_names = {n for n in dir(flash_attn_interface) if n.startswith("flash_attn")}
    candidate_names.update(
        (
            "flash_attn_func",
            "flash_attn_varlen_func",
            "flash_attn_with_kvcache",
        )
    )

    for _name in sorted(candidate_names):
        _func = getattr(flash_attn_interface, _name, None)
        if _func is None or inspect.isclass(_func) or not callable(_func):
            continue
        if getattr(_func, _ignore_only_qv_param, False) or _accepts_only_qv(_func):
            continue
        setattr(flash_attn_interface, _name, _drop_only_qv(_func))

    # Ring Attention imports the private forward API for its softmax LSE.
    # Adapt the public output+LSE contract only when the provider omits it.
    if not hasattr(flash_attn_interface, "_flash_attn_forward"):
        _public_flash_attn = getattr(flash_attn_interface, "flash_attn_func", None)
        try:
            _public_parameters = inspect.signature(_public_flash_attn).parameters
        except (TypeError, ValueError):
            _public_parameters = {}

        if callable(_public_flash_attn) and "return_softmax_lse" in _public_parameters:

            def _flash_attn_forward(
                q,
                k,
                v,
                *,
                softmax_scale=None,
                causal=False,
                window_size_left=-1,
                window_size_right=-1,
                softcap=0.0,
            ):
                """Adapt public FA3 output+LSE to its low-level Ring contract."""
                result = _public_flash_attn(
                    q,
                    k,
                    v,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=(window_size_left, window_size_right),
                    softcap=softcap,
                    return_softmax_lse=True,
                )
                if not isinstance(result, (tuple, list)) or len(result) < 2:
                    raise RuntimeError(
                        "flash_attn_func(return_softmax_lse=True) must return (output, softmax_lse)"
                    )
                output, softmax_lse = result[:2]
                # Inference-only Ring consumers use output and LSE; the public
                # API does not expose the private dropout auxiliaries.
                return output, softmax_lse, None, None

            _flash_attn_forward.__name__ = "_flash_attn_forward"
            _flash_attn_forward.__qualname__ = "_flash_attn_forward"
            _flash_attn_forward.__module__ = flash_attn_interface.__name__
            _flash_attn_forward._torchada_compat_shim = True
            flash_attn_interface._flash_attn_forward = _flash_attn_forward


_SGLANG_ROPE_MODULE = "sglang.kernels.ops.attention.rope"


def _apply_sglang_rope_patch(rope):
    from . import apply_rope_inplace

    rope.apply_rope_inplace = apply_rope_inplace


class _SglangRopeLoader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        if hasattr(self.loader, "create_module"):
            return self.loader.create_module(spec)
        return None

    def exec_module(self, module):
        self.loader.exec_module(module)
        _apply_sglang_rope_patch(module)


class _SglangRopeFinder:
    _torchada_sglang_rope = True

    def find_spec(self, fullname, path, target=None):
        if fullname != _SGLANG_ROPE_MODULE:
            return None
        if fullname in sys.modules:
            _apply_sglang_rope_patch(sys.modules[fullname])
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None:
                continue
            spec.loader = _SglangRopeLoader(spec.loader)
            return spec
        return None


@patch_function
def _patch_sglang_rope():
    """Patch SGLang-Omni's fused-RoPE import when that module is loaded."""
    if any(getattr(finder, "_torchada_sglang_rope", False) for finder in sys.meta_path):
        return
    sys.meta_path.insert(0, _SglangRopeFinder())
    rope = sys.modules.get(_SGLANG_ROPE_MODULE)
    if rope is not None:
        _apply_sglang_rope_patch(rope)


_TE_FA2_MODULE = "transformer_engine.pytorch.attention.dot_product_attention.utils"
_TE_FA2_ATTRIBUTE = "get_device_compute_capability"
_TE_FA2_ENV = "TORCHADA_TRANSFORMER_ENGINE_FA2"
_TE_FA2_OFF_VALUES = frozenset({"0", "false", "no", "off", "disable", "disabled"})
# MUSA archs Transformer Engine's FA2 gate should treat as sm80.  There is no universal MUSA/CUDA
# capability correspondence, so the mapping stays scoped to this one consumer.
_TE_FA2_CAPABILITY = {(3, 1): (8, 0)}


def _transformer_engine_fa2_enabled() -> bool:
    """TORCHADA_TRANSFORMER_ENGINE_FA2: unset means on; an explicit false word means off."""
    value = os.environ.get(_TE_FA2_ENV)
    return value is None or value.strip().lower() not in _TE_FA2_OFF_VALUES


def _apply_transformer_engine_fa2(module) -> bool:
    """Report the CUDA-equivalent capability inside Transformer Engine's attention-backend module.

    Transformer Engine gates FlashAttention-2 on the NVIDIA SM level -- ``< (8, 0)`` disables it and
    ``head_dim > 192`` needs ``(8, 0)``/``(9, 0)``/``(10, 0)``/``(12, 0)`` -- while a
    MUSA device reports ``(3, 1)``.  The original function stays the source of the
    real capability, and an arch this patch does not cover keeps it, so a device
    without a consumer-specific equivalent is never given a made-up one.  Only this module's
    answer changes: Transformer Engine's other modules and torch.cuda keep the MUSA capability.
    """
    if not _transformer_engine_fa2_enabled():
        return False
    original = getattr(module, _TE_FA2_ATTRIBUTE, None)
    if original is None or getattr(original, "_torchada_fa2_capability", False):
        return False

    def capability(*args, **kwargs):
        value = original(*args, **kwargs)
        try:
            major, minor = value
        except (TypeError, ValueError):
            return value
        equivalent = _TE_FA2_CAPABILITY.get((major, minor))
        return value if equivalent is None else equivalent

    capability._torchada_fa2_capability = True
    # Transformer Engine marks the original ``@torch.compiler.assume_constant_result`` (it sets
    # ``_dynamo_marked_constant``).  Keep that promise on the wrapper, otherwise
    # Dynamo traces into it instead of treating the result as a constant.
    if getattr(original, "_dynamo_marked_constant", False):
        capability._dynamo_marked_constant = True
    setattr(module, _TE_FA2_ATTRIBUTE, capability)
    return True


class _TransformerEngineFa2Loader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        if hasattr(self.loader, "create_module"):
            return self.loader.create_module(spec)
        return None

    def exec_module(self, module):
        self.loader.exec_module(module)
        _apply_transformer_engine_fa2(module)


class _TransformerEngineFa2Finder:
    """Patch Transformer Engine's attention-backend module when it is imported, not when torchada is."""

    _torchada_transformer_engine_fa2 = True

    def find_spec(self, fullname, path, target=None):
        if fullname != _TE_FA2_MODULE:
            return None
        if fullname in sys.modules:
            _apply_transformer_engine_fa2(sys.modules[fullname])
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None:
                continue
            spec.loader = _TransformerEngineFa2Loader(spec.loader)
            return spec
        return None


def _install_transformer_engine_fa2() -> bool:
    """Install the import hook, once, and patch the module if Transformer Engine is already loaded."""
    if not _transformer_engine_fa2_enabled():
        return False
    for finder in sys.meta_path:
        if getattr(finder, "_torchada_transformer_engine_fa2", False):
            return False
    sys.meta_path.insert(0, _TransformerEngineFa2Finder())
    module = sys.modules.get(_TE_FA2_MODULE)
    if module is not None:
        _apply_transformer_engine_fa2(module)
    return True


@patch_function
def _patch_transformer_engine_fa2():
    """Let Transformer Engine's attention backend select FlashAttention-2 on MUSA.

    The capability torch.cuda reports stays truthful; only Transformer Engine's attention-backend
    module sees the CUDA-equivalent level, and only for the FA2 selection those
    filters guard.  The patch is an import hook, so Transformer Engine may be imported before or
    after torchada.
    """
    if not is_musa_platform():
        return
    if _install_transformer_engine_fa2():
        logger.info(
            "%s: Transformer Engine's attention backend now sees the CUDA-equivalent "
            "compute capability",
            _TE_FA2_ENV,
        )


class _CDLLWrapper:
    """
    Wrapper for ctypes.CDLL that automatically translates CUDA/NCCL function names
    to MUSA/MCCL equivalents when accessing library functions.

    This allows code that uses ctypes to load CUDA libraries (libcudart, libnccl) and
    access CUDA-named functions to work transparently on MUSA without code changes.

    Example:
        # Original code uses CUDA function names:
        lib = ctypes.CDLL("libmusart.so")
        func = lib.cudaIpcOpenMemHandle  # Automatically translates to musaIpcOpenMemHandle

        lib = ctypes.CDLL("libmccl.so")
        func = lib.ncclAllReduce  # Automatically translates to mcclAllReduce
    """

    # Detect library type from filename patterns
    _MUSART_PATTERNS = ("libmusart", "musart.so", "libmusa_runtime")
    _MCCL_PATTERNS = ("libmccl", "mccl.so")
    _MUBLAS_PATTERNS = ("libmublas", "mublas.so")
    _MURAND_PATTERNS = ("libmurand", "murand.so")

    def __init__(self, cdll_instance, lib_path: str):
        # Store the original CDLL instance
        object.__setattr__(self, "_cdll", cdll_instance)
        object.__setattr__(self, "_lib_path", lib_path)
        object.__setattr__(self, "_lib_type", self._detect_lib_type(lib_path))

    def _detect_lib_type(self, lib_path: str) -> str:
        """Detect the type of library from its path."""
        lib_path_lower = lib_path.lower()
        if any(p in lib_path_lower for p in self._MUSART_PATTERNS):
            return "musart"
        elif any(p in lib_path_lower for p in self._MCCL_PATTERNS):
            return "mccl"
        elif any(p in lib_path_lower for p in self._MUBLAS_PATTERNS):
            return "mublas"
        elif any(p in lib_path_lower for p in self._MURAND_PATTERNS):
            return "murand"
        return "unknown"

    def _translate_name(self, name: str) -> str:
        """Translate CUDA/NCCL function name to MUSA/MCCL equivalent."""
        lib_type = object.__getattribute__(self, "_lib_type")

        if lib_type == "musart":
            # cudaXxx -> musaXxx
            if name.startswith("cuda"):
                return "musa" + name[4:]
        elif lib_type == "mccl":
            # ncclXxx -> mcclXxx
            if name.startswith("nccl"):
                return "mccl" + name[4:]
        elif lib_type == "mublas":
            # cublasXxx -> mublasXxx
            if name.startswith("cublas"):
                return "mublas" + name[6:]
        elif lib_type == "murand":
            # curandXxx -> murandXxx
            if name.startswith("curand"):
                return "murand" + name[6:]

        return name

    def __getattr__(self, name: str):
        cdll = object.__getattribute__(self, "_cdll")
        translated_name = self._translate_name(name)
        value = getattr(cdll, translated_name)
        # Cache in __dict__ for faster subsequent access
        object.__setattr__(self, name, value)
        return value

    def __setattr__(self, name: str, value):
        cdll = object.__getattribute__(self, "_cdll")
        translated_name = self._translate_name(name)
        setattr(cdll, translated_name, value)

    def __getitem__(self, name: str):
        cdll = object.__getattribute__(self, "_cdll")
        translated_name = self._translate_name(name)
        return cdll[translated_name]


# Store original ctypes.CDLL for patching
_original_ctypes_CDLL = None


class _AcceleratorModuleWrapper(ModuleType):
    """
    Wrapper module that extends torch.accelerator with fallbacks to torch.musa.

    torch.accelerator is the unified accelerator abstraction being built up over
    successive PyTorch releases. Many APIs scheduled for PyTorch 2.9+
    (e.g. empty_cache, memory_stats, memory_allocated, Stream, Event,
    manual_seed, get_device_name, ...) do not yet exist on torch.accelerator
    in torch 2.7 / torch_musa, but do exist on torch.musa. This wrapper lets
    user code written against the newer unified API work on current MUSA builds
    by falling back to torch.musa for any attribute missing from the original
    torch.accelerator module.

    Resolution order for attribute access:
        1. Explicit overrides installed by torchada (e.g. patched synchronize,
           device_index / stream context managers, and memory APIs that exist
           upstream but are broken on MUSA)
        2. The original torch.accelerator module (so existing APIs keep their
           real implementations)
        3. torch.musa as a fallback for APIs that have not yet been added to
           torch.accelerator upstream, applying _REMAP_ATTRS for APIs whose
           torch.musa equivalent has a different name

    Resolved attributes are cached in __dict__ for fast subsequent access,
    matching the pattern used by _CudaModuleWrapper.
    """

    # Attribute name remappings (torch.accelerator name -> torch.musa name).
    # torch.accelerator uses an *_index / *_idx naming convention introduced in
    # newer PyTorch releases, while torch.musa keeps the older torch.cuda style
    # without the suffix. When the original torch.accelerator module does not
    # expose these names (e.g. older PyTorch builds), the wrapper falls back to
    # torch.musa using the remapped name so callers still get a working API.
    _REMAP_ATTRS = {
        "set_device_index": "set_device",
        "set_device_idx": "set_device",
        "current_device_index": "current_device",
        "current_device_idx": "current_device",
        # MUSA: torch.accelerator.get_memory_info (torch 2.10+) is absent on
        # torch_musa 2.9; mem_get_info has the same (free, total) contract.
        "get_memory_info": "mem_get_info",
    }

    # Special attribute mappings for attributes not at top level of torch_musa.
    # Maps attribute name -> dot-separated path within torch_musa.
    _SPECIAL_ATTRS = {
        "StreamContext": "core.stream.StreamContext",
    }

    # Before torch_musa 2.11.0.post2, memory APIs that exist on
    # torch.accelerator internally call torch._C._accelerator_* C++ functions
    # which fail on MUSA because the MUSA allocator is not a CUDA
    # DeviceAllocator. On those releases, delegate to torch.musa following the
    # same pattern as synchronize().
    # When an API in this list exists on the original torch.accelerator AND on
    # torch.musa, we install an override that prefers torch.musa over the
    # upstream implementation.
    _MUSA_OVERRIDES = (
        "empty_cache",
        "empty_host_cache",
        "memory_stats",
        "memory_allocated",
        "max_memory_allocated",
        "memory_reserved",
        "max_memory_reserved",
        "reset_accumulated_memory_stats",
        "reset_peak_memory_stats",
        "get_memory_info",
    )

    def __init__(self, original_accel, musa_module):
        super().__init__("torch.accelerator")
        self._original_accel = original_accel
        self._musa_module = musa_module
        self._overrides = {}

        # Legacy shim (installed below 2.11.0.post2): those releases route these
        # APIs through torch._C._accelerator_* without dispatching to the MUSA
        # allocator. From that release on, the unified accelerator implementations
        # work, so preserve them instead of forcing the torch.musa path.
        if version_of(musa_module) < "2.11.0.post2":
            for name in self._MUSA_OVERRIDES:
                musa_name = self._REMAP_ATTRS.get(name, name)
                if hasattr(original_accel, name) and hasattr(musa_module, musa_name):
                    self._set_override(name, getattr(musa_module, musa_name))

    def _set_override(self, name, value):
        """Install an override that takes precedence over the wrapped modules."""
        self._overrides[name] = value
        object.__setattr__(self, name, value)

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        try:
            value = getattr(self._original_accel, name)
        except AttributeError:
            # Fall back to torch.musa with several strategies in order:
            # 1. Same-name lookup (e.g., empty_cache)
            # 2. Special nested attributes (e.g., StreamContext -> core.stream.StreamContext)
            # 3. Name remapping (e.g., set_device_index -> set_device)
            if hasattr(self._musa_module, name):
                value = getattr(self._musa_module, name)
            elif name in self._SPECIAL_ATTRS:
                obj = self._musa_module
                for part in self._SPECIAL_ATTRS[name].split("."):
                    obj = getattr(obj, part)
                value = obj
            elif name in self._REMAP_ATTRS:
                value = getattr(self._musa_module, self._REMAP_ATTRS[name])
            else:
                raise AttributeError(f"module 'torch.accelerator' has no attribute '{name}'")
        object.__setattr__(self, name, value)
        return value

    def __dir__(self):
        attrs = set(dir(self._original_accel))
        attrs.update(dir(self._musa_module))
        attrs.update(self._REMAP_ATTRS.keys())
        attrs.update(self._SPECIAL_ATTRS.keys())
        attrs.update(self._overrides.keys())
        return list(attrs)


# Store original torch.accelerator module before patching
_original_torch_accelerator = None


def _make_patched_accelerator_synchronize(musa_module):
    """Build a torch.accelerator.synchronize replacement that delegates to torch.musa."""

    def patched_synchronize(device=None):
        """
        Patched synchronize that redirects to torch.musa.synchronize().

        The MUSA backend does not implement synchronization of all streams on a
        device, so the default torch.accelerator.synchronize() raises at runtime.
        Redirecting to torch.musa.synchronize() restores the expected behavior.

        Args:
            device: torch.device, str, int, or None. If None, synchronizes the
                current device.

        Raises:
            TypeError: If device is not a valid type (torch.device, str, int, or None).
        """
        # Validate the device type to catch invalid inputs early
        if device is not None and not isinstance(device, (torch.device, str, int)):
            raise TypeError(
                f"synchronize() expected device to be torch.device, str, int, or None, "
                f"but got {type(device).__name__}"
            )

        # torch.musa.synchronize natively handles all valid device types:
        # - None: synchronizes the current device
        # - int: synchronizes device at that index
        # - str: handles both "musa" (current device) and "musa:N" (specific device)
        # - torch.device: handles both torch.device("musa") and torch.device("musa:N")
        # Delegate directly instead of manually parsing to preserve upstream semantics.
        musa_module.synchronize(device)

    return patched_synchronize


def _make_accelerator_context_managers(accel_module):
    """Build device_index / stream context managers that bind to accel_module."""

    class device_index:
        """Context manager to temporarily set the current device index."""

        def __init__(self, idx):
            self.idx = idx
            self.prev_idx = None

        def __enter__(self):
            self.prev_idx = accel_module.current_device_index()
            accel_module.set_device_index(self.idx)
            return self

        def __exit__(self, *args):
            if self.prev_idx is not None:
                accel_module.set_device_index(self.prev_idx)

    class stream:
        """Context manager to temporarily set the current stream."""

        def __init__(self, stream_obj):
            self.stream = stream_obj
            self.prev_stream = None

        def __enter__(self):
            self.prev_stream = accel_module.current_stream()
            accel_module.set_stream(self.stream)
            return self

        def __exit__(self, *args):
            if self.prev_stream is not None:
                accel_module.set_stream(self.prev_stream)

    return device_index, stream


@patch_function
@requires_import("torch_musa", "torch.accelerator")
def _patch_torch_accelerator():
    """
    Wrap torch.accelerator with an _AcceleratorModuleWrapper on MUSA platform.

    This provides:

    1. A fix for torch.accelerator.synchronize() - the MUSA backend does not
       implement the all-streams synchronization hook, so the default
       implementation raises. The wrapper installs a patched synchronize that
       delegates to torch.musa.synchronize().

    2. Overrides for memory APIs that exist on torch.accelerator (PyTorch 2.9+)
       but are broken before torch_musa 2.11.0.post2 because they route through
       torch._C._accelerator_* C++ functions that don't dispatch to the MUSA
       allocator. On affected versions, these are redirected to torch.musa
       implementations (see _AcceleratorModuleWrapper._MUSA_OVERRIDES).

    3. Forward compatibility for APIs that PyTorch is expected to add to
       torch.accelerator in future releases but are not yet present (Stream,
       Event, manual_seed, get_device_name, ...). Any attribute missing from
       the current torch.accelerator module is looked up on torch.musa instead.

    4. device_index(idx) and stream(s) context managers, which are not yet
       present on torch.accelerator in torch 2.7.

    """
    global _original_torch_accelerator

    import torch.accelerator as accel

    if _original_torch_accelerator is None:
        _original_torch_accelerator = accel

    wrapper = _AcceleratorModuleWrapper(_original_torch_accelerator, torch.musa)

    wrapper._set_override("synchronize", _make_patched_accelerator_synchronize(torch.musa))
    device_index_cm, stream_cm = _make_accelerator_context_managers(wrapper)
    if not hasattr(_original_torch_accelerator, "device_index"):
        wrapper._set_override("device_index", device_index_cm)
    if not hasattr(_original_torch_accelerator, "stream"):
        wrapper._set_override("stream", stream_cm)

    sys.modules["torch.accelerator"] = wrapper
    torch.accelerator = wrapper


@patch_function
@requires_import("torch_musa", "triton.language")
def _patch_triton_extra():
    if not is_musa_platform():
        return

    import triton.language as tl

    if hasattr(tl.extra, "musa"):
        tl.extra.cuda = tl.extra.musa
    elif not hasattr(tl.extra, "cuda"):
        tl.extra.cuda = SimpleNamespace()

    def gdc_wait():
        raise NotImplementedError("tl.extra.cuda.gdc_wait is not supported on MUSA")

    def gdc_launch_dependents():
        raise NotImplementedError("tl.extra.cuda.gdc_launch_dependents is not supported on MUSA")

    if not hasattr(tl.extra.cuda, "gdc_wait"):
        tl.extra.cuda.gdc_wait = gdc_wait
    if not hasattr(tl.extra.cuda, "gdc_launch_dependents"):
        tl.extra.cuda.gdc_launch_dependents = gdc_launch_dependents


@patch_function
def _patch_ctypes_cdll():
    """
    Patch ctypes.CDLL to automatically translate CUDA/NCCL function names to MUSA/MCCL.

    This allows code that uses ctypes to directly call CUDA runtime or NCCL functions
    (like sglang's cuda_wrapper.py and pynccl.py) to work transparently on MUSA
    without requiring code changes.

    When loading MUSA libraries (libmusart.so, libmccl.so, etc.), the returned CDLL
    wrapper will automatically translate function name lookups:
        - cudaXxx -> musaXxx (for libmusart)
        - ncclXxx -> mcclXxx (for libmccl)
        - cublasXxx -> mublasXxx (for libmublas)
        - curandXxx -> murandXxx (for libmurand)

    Example (in sglang):
        lib = ctypes.CDLL("libmusart.so")
        # This will automatically find musaIpcOpenMemHandle:
        func = lib.cudaIpcOpenMemHandle
    """
    import ctypes

    global _original_ctypes_CDLL

    # Only patch once
    if _original_ctypes_CDLL is not None:
        return

    _original_ctypes_CDLL = ctypes.CDLL

    class PatchedCDLL:
        """Patched CDLL that wraps MUSA libraries with function name translation."""

        def __new__(cls, name, *args, **kwargs):
            name_str = str(name) if name else ""
            # CUDA-authored code commonly asks ctypes for libcudart.so. MUSA
            # ships libmusart.so, so resolve that name before loading and then
            # expose the CUDA symbol spellings through the normal wrapper.
            is_cuda_runtime = any(
                pattern in name_str.lower() for pattern in ("libcudart", "cudart.so")
            )
            if is_cuda_runtime:
                last_error = None
                for musa_name in _MUSART_SONAMES:
                    try:
                        cdll_instance = _original_ctypes_CDLL(musa_name, *args, **kwargs)
                        name_str = musa_name
                        break
                    except OSError as exc:
                        last_error = exc
                else:
                    assert last_error is not None
                    raise last_error
            else:
                cdll_instance = _original_ctypes_CDLL(name, *args, **kwargs)

            # Check if this is a MUSA library that needs wrapping
            if any(
                pattern in name_str.lower()
                for pattern in (
                    "libmusart",
                    "musart.so",
                    "libmusa_runtime",
                    "libmccl",
                    "mccl.so",
                    "libmublas",
                    "mublas.so",
                    "libmurand",
                    "murand.so",
                )
            ):
                return _CDLLWrapper(cdll_instance, name_str)

            # For non-MUSA libraries, return the original CDLL instance
            return cdll_instance

    ctypes.CDLL = PatchedCDLL


def apply_patches():
    """
    Apply all necessary patches for CUDA to MUSA translation.

    After calling this, developers can use torch.cuda.* APIs normally
    and they will be transparently redirected to torch.musa on MUSA platform.

    This includes:
    - torch.device("cuda") -> torch.device("musa")
    - torch.cuda.* API -> torch.musa.*
    - Transformer Engine's attention-backend capability lookup -> CUDA equivalent, so
      FlashAttention-2 is selectable on MUSA (TORCHADA_TRANSFORMER_ENGINE_FA2=0 opts out)
    - torch.cuda.nvtx -> no-op stub
    - torch.cuda.Stream.cuda_stream -> musa_stream
    - torch.cuda.Event.cuda_event -> musa_event
    - GIL-releasing _musa_synchronize() on torch_musa < 2.13.0.post2
    - torch.Tensor.cuda() -> torch.Tensor.to("musa")
    - torch.Tensor.is_cuda -> True for MUSA tensors
    - torch.nn.Module.cuda() -> torch.nn.Module.to("musa")
    - Device string translation ("cuda" -> "musa")
    - torch.distributed with 'nccl' backend -> 'mccl'
    - torch.cuda.CUDAGraph -> torch.musa.MUSAGraph
    - optional CUDA graph debug dumps via TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH
    - torch.cuda.nccl -> torch.musa.mccl
    - torch.amp.autocast(device_type='cuda') -> 'musa' (and the legacy torch.autocast alias)
    - torch.mm / torch.bmm out_dtype= backport while the MUSA dtype overload
      does not write its result
    - torch.utils.cpp_extension (CUDAExtension, BuildExtension) -> MUSA versions
    - CUDA_VISIBLE_DEVICES -> MUSA_VISIBLE_DEVICES environment fallback
    - torch._inductor.autotune_process.CUDA_VISIBLE_DEVICES -> MUSA_VISIBLE_DEVICES
    - torch.accelerator.synchronize() -> torch.musa.synchronize()
    - torch.accelerator context managers (device_index, stream) for forward compatibility
    - Triton tl.extra.cuda.gdc_wait / gdc_launch_dependents unsupported shim
    - ctypes.CDLL function name translation for MUSA libraries:
        - cudaXxx -> musaXxx (for libmusart)
        - ncclXxx -> mcclXxx (for libmccl)
        - cublasXxx -> mublasXxx, curandXxx -> murandXxx (for libmublas, libmurand)

    This function should be called once at import time.

    Patch functions are registered via the @patch_function decorator and
    can be guarded with @requires_import for optional module dependencies.
    """
    global _patched

    if _patched:
        return

    if not is_musa_platform():
        _patched = True
        return

    # Import torch_musa to ensure it's initialized
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        _patched = True
        return

    # Apply all registered patch functions
    # These are registered via @patch_function decorator in definition order
    for patch_fn in _patch_registry:
        patch_fn()

    # Patch torch.Tensor.to()
    if hasattr(torch.Tensor, "to"):
        torch.Tensor.to = _wrap_to_method(torch.Tensor.to)

    # Patch torch.Tensor.cuda()
    if hasattr(torch.Tensor, "cuda"):
        torch.Tensor.cuda = _wrap_tensor_cuda(torch.Tensor.cuda)

    # Patch torch.nn.Module.cuda()
    if hasattr(torch.nn.Module, "cuda"):
        torch.nn.Module.cuda = _wrap_module_cuda(torch.nn.Module.cuda)

    # Translate the ``device=`` kwarg of tensor factory functions
    # (``"cuda"`` -> ``"musa"``) so CUDA-authored code such as
    # ``torch.asarray(..., device="cuda")`` runs on MUSA. The factory set is
    # discovered at runtime from torch's own device-constructor registry (no
    # hand-kept list). Namespace wrappers add no per-op cost to non-factory ops
    # and are CUDA-graph-capture-safe; _mark_factory_wrappers_cacheable() below
    # keeps torch.compile AOT caching working.
    wrapped_names: List[str] = []
    original_fns = []
    device_injectable_fns = set()
    factory_names, device_injectable_names = _discover_factory_functions()
    for fn_name in factory_names:
        original_fn = getattr(torch, fn_name, None)
        if original_fn is None or hasattr(original_fn, "__wrapped__"):
            continue  # missing on this torch, or already wrapped
        original_fns.append(original_fn)
        if fn_name in device_injectable_names:
            device_injectable_fns.add(original_fn)
        wrapped_fn = _wrap_factory_function(original_fn)
        _register_jit_builtin_alias(original_fn, wrapped_fn)
        setattr(torch, fn_name, wrapped_fn)
        wrapped_names.append(fn_name)

    # PyTorch's __torch_function__ dispatch (e.g. the ``with torch.device(...):``
    # context manager) receives the original C functions, so the
    # device-constructor set must include the unwrapped originals -- but only the
    # ones torch itself device-injects into.  Re-adding the ``*_like`` family
    # silently overrode their device inheritance (see
    # ``_discover_factory_functions``), turning device tensors into host tensors
    # that sgl-kernel then dereferenced as device pointers.
    try:
        from torch.utils._device import _device_constructors

        constructors = _device_constructors()
        for orig_fn in device_injectable_fns:
            constructors.add(orig_fn)
    except (ImportError, AttributeError):
        pass

    _mark_factory_wrappers_cacheable(wrapped_names)

    if not getattr(torch.jit.script, "_torchada_device_wrapper", False):
        wrapped_script = _wrap_jit_script(torch.jit.script)
        wrapped_script._torchada_device_wrapper = True
        torch.jit.script = wrapped_script

    _patched = True


def _apply_dynamo_tensor_is_cuda(module) -> bool:
    """Teach Dynamo that a MUSA tensor is CUDA-compatible for ``Tensor.is_cuda``.

    ``TensorVariable.method_attr_is_cuda`` hard-codes ``device.type == "cuda"``,
    so compiled code sees ``False`` on MUSA even though torchada patches the eager
    property to ``True``.  CUDA-authored code that asserts ``tensor.is_cuda``
    (Transformer Engine's ``prepare_forward``, for one) then fails while Dynamo
    traces it.  The wrapper returns the same constant for a MUSA device and keeps
    the original behavior everywhere else.
    """
    tensor_variable = getattr(module, "TensorVariable", None)
    # A torch release may rename the method; skip instead of breaking the import.
    original = getattr(tensor_variable, "method_attr_is_cuda", None)
    if original is None or getattr(original, "_torchada_musa_is_cuda", False):
        return False

    try:
        from torch._dynamo.variables.constant import ConstantVariable
    except ImportError:
        return False

    def method_attr_is_cuda(self, tx):
        device = getattr(self, "device", None)
        if device is not None and getattr(device, "type", None) == "musa":
            return ConstantVariable.create(True)
        return original(self, tx)

    method_attr_is_cuda._torchada_musa_is_cuda = True
    tensor_variable.method_attr_is_cuda = method_attr_is_cuda
    return True


_DYNAMO_TENSOR_IS_CUDA_ENV = "TORCHADA_DYNAMO_TENSOR_IS_CUDA"


def _dynamo_tensor_is_cuda_enabled() -> bool:
    """Return True when TORCHADA_DYNAMO_TENSOR_IS_CUDA opts into the Dynamo patch."""
    value = os.environ.get(_DYNAMO_TENSOR_IS_CUDA_ENV, "")
    return value.strip().lower() in _TRUTHY_ENV_VALUES


@patch_function
def _patch_dynamo_tensor_is_cuda():
    """Report ``Tensor.is_cuda`` as ``True`` for MUSA tensors inside torch.compile.

    TorchDynamo specializes ``Tensor.is_cuda`` to ``device.type == "cuda"`` in
    ``torch._dynamo.variables.tensor``, which bypasses torchada's eager property
    patch.  Aligning the two keeps compiled and eager behavior identical on MUSA.

    Opt-in: the patch changes what every compiled graph sees, which inference
    stacks that branch on ``is_cuda`` may be sensitive to, so it stays off unless
    ``TORCHADA_DYNAMO_TENSOR_IS_CUDA=1`` is set before ``import torchada``.  The
    Inductor patch above already imports ``torch._inductor`` (which loads
    ``torch._dynamo``) before this runs, so the import below is a defensive lookup
    rather than new startup work.
    """
    if not is_musa_platform():
        return
    if not _dynamo_tensor_is_cuda_enabled():
        return
    try:
        from torch._dynamo.variables import tensor as dynamo_tensor
    except ImportError:
        return
    _apply_dynamo_tensor_is_cuda(dynamo_tensor)


def is_patched() -> bool:
    """Check if patches have been applied."""
    return _patched


# Additional exports for advanced usage
def get_original_init_process_group():
    """Get the original torch.distributed.init_process_group function."""
    return _original_init_process_group
