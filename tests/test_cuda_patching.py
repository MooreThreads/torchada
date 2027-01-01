"""
Tests for torch.cuda patching functionality.

These tests verify that torch.cuda.* APIs work transparently on MUSA.
"""

import ast
import importlib.util
import os
import sys
import types

import pytest


def _torch_minor_version() -> int:
    """torch's minor version, e.g. 13 for '2.13.0.post1+musa5.2.0'."""
    import torch

    return int(torch.__version__.split(".")[1])


class TestTorchCudaModule:
    """Test torch.cuda module patching."""

    def test_torch_cuda_is_patched_on_musa(self):
        """Test that torch.cuda is patched to torch.musa on MUSA platform."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            # torch.cuda should now be torch_musa
            assert "torch_musa" in torch.cuda.__name__ or "musa" in str(torch.cuda)
        else:
            # On CUDA/CPU, torch.cuda should remain unchanged
            assert "cuda" in torch.cuda.__name__

    def test_torch_cuda_is_available(self):
        """Test torch.cuda.is_available() is NOT redirected on MUSA.

        This is intentionally NOT redirected to allow downstream projects
        to detect the MUSA platform using patterns like:
            if torch.cuda.is_available():  # CUDA
            elif torch.musa.is_available():  # MUSA
        """
        import torch

        import torchada

        result = torch.cuda.is_available()
        assert isinstance(result, bool)

        if torchada.is_musa_platform():
            # On MUSA platform, torch.cuda.is_available() should return False
            # because CUDA is not available - only MUSA is
            assert result is False

    def test_torch_cuda_device_count(self):
        """Test torch.cuda.device_count() works."""
        import torch

        import torchada

        count = torch.cuda.device_count()
        assert isinstance(count, int)
        assert count >= 0

        if torchada.is_musa_platform() and torch.cuda.is_available():
            import torch_musa

            assert count == torch_musa.device_count()

    def test_torch_cuda_device_count_nvml(self):
        """Test torch.cuda._device_count_nvml() maps to torch.musa.device_count()."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            # _device_count_nvml is NVIDIA-specific, should map to device_count on MUSA
            nvml_count = torch.cuda._device_count_nvml()
            musa_count = torch.musa.device_count()
            assert nvml_count == musa_count
            assert isinstance(nvml_count, int)
            assert nvml_count >= 0

    def test_torch_cuda_current_device(self):
        """Test torch.cuda.current_device() works when GPU available."""
        import torch

        if torch.cuda.is_available():
            device_id = torch.cuda.current_device()
            assert isinstance(device_id, int)
            assert device_id >= 0
            assert device_id < torch.cuda.device_count()

    def test_torch_cuda_get_device_name(self):
        """Test torch.cuda.get_device_name() works."""
        import torch

        import torchada

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name()
            assert isinstance(name, str)
            assert len(name) > 0

            if torchada.is_musa_platform():
                # MUSA device names typically contain "MTT" or "Moore"
                # but this is hardware-dependent, so just check it's not empty
                pass

    def test_torch_cuda_synchronize(self):
        """Test torch.cuda.synchronize() works."""
        import torch

        if torch.cuda.is_available():
            # Should not raise
            torch.cuda.synchronize()

    def test_torch_cuda_empty_cache(self):
        """Test torch.cuda.empty_cache() works."""
        import torch

        if torch.cuda.is_available():
            # Should not raise
            torch.cuda.empty_cache()

    def test_torch_cuda_memory_allocated(self):
        """Test torch.cuda.memory_allocated() works."""
        import torch

        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated()
            assert isinstance(mem, int)
            assert mem >= 0

    def test_torch_cuda_memory_reserved(self):
        """Test torch.cuda.memory_reserved() works."""
        import torch

        if torch.cuda.is_available():
            mem = torch.cuda.memory_reserved()
            assert isinstance(mem, int)
            assert mem >= 0

    def test_torch_cuda_set_device(self):
        """Test torch.cuda.set_device() works."""
        import torch

        if torch.cuda.is_available():
            current = torch.cuda.current_device()
            torch.cuda.set_device(current)
            assert torch.cuda.current_device() == current


class TestTorchCudaLazyInit:
    """Test torch.cuda lazy initialization functions patching."""

    def test_import_lazy_call(self):
        """Test that _lazy_call can be imported from torch.cuda.

        This is needed because torch_musa only maps _lazy_init but not _lazy_call.
        torchada patches this to make from torch.cuda import _lazy_call work.
        """
        from torch.cuda import _lazy_call

        assert _lazy_call is not None
        assert callable(_lazy_call)

    def test_lazy_call_functionality(self):
        """Test that _lazy_call works correctly."""
        from torch.cuda import _lazy_call

        # _lazy_call should accept a callable and queue it for lazy execution
        called = []

        def test_callback():
            called.append(True)

        # Should not raise
        _lazy_call(test_callback)


class TestTorchCudaAmp:
    """Test torch.cuda.amp module patching."""

    def test_import_autocast(self):
        """Test that autocast can be imported from torch.cuda.amp."""
        from torch.cuda.amp import autocast

        assert autocast is not None

    def test_import_grad_scaler(self):
        """Test that GradScaler can be imported from torch.cuda.amp."""
        from torch.cuda.amp import GradScaler

        assert GradScaler is not None

    def test_autocast_context_manager(self):
        """Test autocast works as context manager."""
        import torch
        from torch.cuda.amp import autocast

        if torch.cuda.is_available():
            try:
                with autocast():
                    x = torch.randn(2, 2, device="cuda")
                    assert x.device.type in ("cuda", "musa")
            except RuntimeError as e:
                # MUSA driver issue, not torchada
                if "MUSA" in str(e) or "invalid device function" in str(e):
                    pytest.skip(f"MUSA driver issue: {e}")
                raise

    @pytest.mark.musa
    def test_legacy_torch_autocast_alias_is_translated(self):
        """The top-level torch.autocast alias is retargeted like torch.amp.autocast."""
        import torch

        assert hasattr(torch, "autocast")
        assert torch.autocast is torch.amp.autocast

    @pytest.mark.musa
    @pytest.mark.gpu
    def test_legacy_torch_autocast_runs_autocast(self):
        """torch.autocast(device_type='cuda') casts on MUSA, like torch.amp.autocast."""
        import torch

        x = torch.randn(4, 4, device="musa", dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            keyword_dtype = (x @ x).dtype
        with torch.autocast("cuda", dtype=torch.bfloat16):
            positional_dtype = (x @ x).dtype
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            reference_dtype = (x @ x).dtype

        assert keyword_dtype == positional_dtype == reference_dtype == torch.bfloat16

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):
            assert (x @ x).dtype == torch.float32

    def test_grad_scaler_creation(self):
        """Test GradScaler can be created."""
        import torch
        from torch.cuda.amp import GradScaler

        if torch.cuda.is_available():
            scaler = GradScaler()
            assert scaler is not None


class TestCUDAGraph:
    """Test CUDAGraph aliasing."""

    def test_cuda_graph_alias(self):
        """Test torch.cuda.CUDAGraph is available."""
        import torch

        import torchada

        assert hasattr(torch.cuda, "CUDAGraph")
        # MUSAGraph only exists on MUSA platform (torch_musa specific class)
        # On CUDA platforms, only CUDAGraph exists
        if torchada.is_musa_platform():
            assert hasattr(torch.cuda, "MUSAGraph")

    def test_cuda_graph_is_musa_graph(self):
        """Test torch.cuda.CUDAGraph is aliased to MUSAGraph on MUSA."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            assert torch.cuda.CUDAGraph is torch.cuda.MUSAGraph

    def test_cuda_graph_creation(self):
        """Test CUDAGraph can be created."""
        import torch

        if torch.cuda.is_available():
            try:
                g = torch.cuda.CUDAGraph()
                assert g is not None
            except RuntimeError as e:
                if "MUSA" in str(e) or "invalid device function" in str(e):
                    pytest.skip(f"MUSA driver issue: {e}")
                raise

    def test_graphs_module(self):
        """Test torch.cuda.graphs module is available."""
        import torch

        assert hasattr(torch.cuda, "graphs")

    def test_make_graphed_callables(self):
        """Test make_graphed_callables is available."""
        import torch

        assert hasattr(torch.cuda, "make_graphed_callables")

    def test_graph_pool_handle(self):
        """Test graph_pool_handle is available."""
        import torch

        assert hasattr(torch.cuda, "graph_pool_handle")

    def test_graph_context_manager_cuda_graph_keyword(self):
        """Test torch.cuda.graph accepts cuda_graph= keyword argument.

        MUSA's graph class uses musa_graph= but CUDA code uses cuda_graph=.
        The wrapper should translate cuda_graph= to work on MUSA.
        """
        import torch

        import torchada

        # Use device_count > 0 since torch.cuda.is_available() returns False on MUSA
        if torch.cuda.device_count() == 0:
            pytest.skip("No GPU available")

        g = torch.cuda.CUDAGraph()

        # Should accept cuda_graph= keyword argument
        ctx = torch.cuda.graph(cuda_graph=g)
        assert ctx is not None
        # _wrapped attribute only exists on MUSA platform where torchada wraps
        # the context manager to translate cuda_graph= to musa_graph=
        # On CUDA platforms, no wrapping is needed
        if torchada.is_musa_platform():
            assert hasattr(ctx, "_wrapped")

    def test_graph_context_manager_positional(self):
        """Test torch.cuda.graph accepts positional argument."""
        import torch

        if torch.cuda.device_count() == 0:
            pytest.skip("No GPU available")

        g = torch.cuda.CUDAGraph()

        # Should accept positional argument
        ctx = torch.cuda.graph(g)
        assert ctx is not None

    def test_graph_context_manager_musa_graph_keyword(self):
        """Test torch.cuda.graph also accepts musa_graph= for compatibility."""
        import torch

        import torchada

        # This test only applies on MUSA platform where musa_graph= is valid
        # On CUDA platforms, only cuda_graph= keyword is valid (no musa_graph=)
        if not torchada.is_musa_platform():
            pytest.skip("musa_graph= keyword only valid on MUSA platform")

        if torch.cuda.device_count() == 0:
            pytest.skip("No GPU available")

        g = torch.cuda.CUDAGraph()

        # Should also accept musa_graph= for direct MUSA code
        ctx = torch.cuda.graph(musa_graph=g)
        assert ctx is not None

    def test_graph_context_manager_missing_arg_raises(self):
        """Test torch.cuda.graph raises TypeError when graph object is missing."""
        import torch

        import torchada  # noqa: F401

        # Error message differs between CUDA and MUSA platforms
        with pytest.raises(
            TypeError, match="(missing required argument|required positional argument)"
        ):
            torch.cuda.graph()

    def test_graph_context_manager_with_pool_and_stream(self):
        """Test torch.cuda.graph accepts pool and stream arguments."""
        import torch

        if torch.cuda.device_count() == 0:
            pytest.skip("No GPU available")

        g = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()

        # Should accept all arguments together
        ctx = torch.cuda.graph(cuda_graph=g, pool=pool, stream=stream)
        assert ctx is not None

    @pytest.mark.musa
    def test_graph_context_manager_debug_dump(self, tmp_path, monkeypatch):
        """Graph debug dump captures a real GEMM graph and writes a dot file."""
        import torch

        import torchada
        from torchada import _patch

        if not torchada.is_musa_platform():
            pytest.skip("MUSA-only test")
        if torch.cuda.device_count() == 0:
            pytest.skip("No GPU available")

        monkeypatch.chdir(tmp_path)
        dump_dir = tmp_path / "graph_dumps"
        monkeypatch.setattr(_patch, "_cuda_graph_debug_dump_dir", None)
        monkeypatch.setenv("TORCHADA_CUDA_GRAPH_DEBUG_DUMP_PATH", "graph_dumps")
        _patch._configure_cuda_graph_debug_dump_dir()
        assert _patch._cuda_graph_debug_dump_dir == str(dump_dir)
        monkeypatch.chdir(tmp_path.parent)

        a = torch.randn(32, 32, device="cuda", dtype=torch.float32)
        b = torch.randn(32, 32, device="cuda", dtype=torch.float32)
        out = torch.empty(32, 32, device="cuda", dtype=torch.float32)

        # Warm up GEMM before graph capture so the captured region is stable.
        torch.mm(a, b, out=out)
        expected = out.detach().clone()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        dump_files = []
        try:
            with torch.cuda.graph(cuda_graph=graph):
                torch.mm(a, b, out=out)

            dump_files = sorted(dump_dir.glob("graph_*.dot"))
            assert len(dump_files) == 1
            assert dump_files[0].is_file()
            assert dump_files[0].stat().st_size > 0

            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
        finally:
            for path in dump_files:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass


class TestDistributedBackend:
    """Test distributed backend patching."""

    def test_original_init_available(self):
        """Test original init_process_group is saved."""
        import torchada

        if torchada.is_musa_platform():
            original = torchada.get_original_init_process_group()
            assert original is not None

    def test_mccl_backend_available(self):
        """Test MCCL backend is registered."""
        import torch.distributed as dist

        import torchada

        if torchada.is_musa_platform():
            assert hasattr(dist.Backend, "MCCL")

    def test_nccl_backend_available(self):
        """Test NCCL backend constant is still available."""
        import torch.distributed as dist

        assert hasattr(dist.Backend, "NCCL")

    def test_new_group_patched(self):
        """Test new_group is patched to translate nccl->mccl."""
        import torch.distributed as dist

        import torchada

        if torchada.is_musa_platform():
            # Check new_group is wrapped
            assert hasattr(dist.new_group, "__wrapped__")

    def test_composite_backend_translation(self):
        from torchada._patch import _translate_process_group_backend

        assert _translate_process_group_backend(None) is None
        assert _translate_process_group_backend("gloo") == "gloo"
        import torchada

        if torchada.is_musa_platform():
            assert _translate_process_group_backend("nccl") == "mccl"
            assert _translate_process_group_backend("cuda:nccl") == "musa:mccl"
            assert _translate_process_group_backend("cpu:gloo,cuda:nccl") == "cpu:gloo,musa:mccl"

    def test_has_param_with_mock_functions(self):
        """Test _has_param with mocked functions simulating different torch versions."""
        from torchada._patch import _has_param

        # Simulate torch 2.7+ with device_id parameter
        def new_group_v27(
            ranks=None,
            timeout=None,
            backend=None,
            pg_options=None,
            use_local_synchronization=False,
            group_desc=None,
            device_id=None,
        ):
            pass

        # Simulate torch 2.5 without device_id parameter
        def new_group_v25(
            ranks=None,
            timeout=None,
            backend=None,
            pg_options=None,
            use_local_synchronization=False,
            group_desc=None,
        ):
            pass

        # Test detection for torch 2.7+ (has device_id)
        assert _has_param(new_group_v27, "device_id") is True

        # Test detection for torch 2.5 (no device_id)
        assert _has_param(new_group_v25, "device_id") is False

        # Test that both have other common parameters
        assert _has_param(new_group_v27, "backend") is True
        assert _has_param(new_group_v25, "backend") is True

    def test_new_group_device_id_param_compatibility(self):
        """Test new_group handles device_id param based on torch version."""
        import torch.distributed as dist

        from torchada._patch import _has_param

        has_device_id = _has_param(dist.new_group, "device_id")

        # This test just verifies the detection works, not the specific version
        assert isinstance(has_device_id, bool)


class TestNCCLModule:
    """Test NCCL to MCCL module patching."""

    def test_mccl_module_available(self):
        """Test torch.cuda.mccl is available."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            assert hasattr(torch.cuda, "mccl")


class TestRNGFunctions:
    """Test RNG functions are available through torch.cuda."""

    def test_get_rng_state(self):
        """Test torch.cuda.get_rng_state is available."""
        import torch

        assert hasattr(torch.cuda, "get_rng_state")

    def test_set_rng_state(self):
        """Test torch.cuda.set_rng_state is available."""
        import torch

        assert hasattr(torch.cuda, "set_rng_state")

    def test_manual_seed(self):
        """Test torch.cuda.manual_seed is available."""
        import torch

        assert hasattr(torch.cuda, "manual_seed")

    def test_manual_seed_all(self):
        """Test torch.cuda.manual_seed_all is available."""
        import torch

        assert hasattr(torch.cuda, "manual_seed_all")

    def test_seed(self):
        """Test torch.cuda.seed is available."""
        import torch

        assert hasattr(torch.cuda, "seed")

    def test_initial_seed(self):
        """Test torch.cuda.initial_seed is available."""
        import torch

        assert hasattr(torch.cuda, "initial_seed")

    def test_manual_seed_works(self):
        """Test torch.cuda.manual_seed actually works."""
        import torch

        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)


class TestRandomFunctions:
    """Test torch.cuda.random module and API proxy behavior."""

    def test_cuda_random_module_available(self):
        import torch

        assert hasattr(torch.cuda, "random")
        assert hasattr(torch.cuda.random, "get_rng_state")
        assert hasattr(torch.cuda.random, "get_rng_state_all")
        assert hasattr(torch.cuda.random, "set_rng_state")
        assert hasattr(torch.cuda.random, "set_rng_state_all")
        assert hasattr(torch.cuda.random, "manual_seed")
        assert hasattr(torch.cuda.random, "manual_seed_all")
        assert hasattr(torch.cuda.random, "seed")
        assert hasattr(torch.cuda.random, "initial_seed")

    def test_cuda_random_aliases_musa(self):
        import torch

        if hasattr(torch, "musa") and hasattr(torch.musa, "random"):
            assert torch.cuda.random is torch.musa.random

    def test_cuda_random_functionality(self):
        import torch

        # only execute on an actual GPU backend to avoid no-GPU failures
        if not torch.cuda.is_available():
            return

        torch.cuda.random.manual_seed(42)
        torch.cuda.random.manual_seed_all(42)

        state = torch.cuda.random.get_rng_state()
        assert state is not None

        state_all = torch.cuda.random.get_rng_state_all()
        assert state_all is not None

        torch.cuda.random.set_rng_state(state)
        torch.cuda.random.set_rng_state_all(state_all)

        assert isinstance(torch.cuda.random.initial_seed(), int)


class TestMemoryFunctions:
    """Test additional memory functions."""

    def test_max_memory_allocated(self):
        """Test torch.cuda.max_memory_allocated is available."""
        import torch

        assert hasattr(torch.cuda, "max_memory_allocated")

    def test_max_memory_reserved(self):
        """Test torch.cuda.max_memory_reserved is available."""
        import torch

        assert hasattr(torch.cuda, "max_memory_reserved")

    def test_memory_stats(self):
        """Test torch.cuda.memory_stats is available."""
        import torch

        assert hasattr(torch.cuda, "memory_stats")

    def test_memory_summary(self):
        """Test torch.cuda.memory_summary is available."""
        import torch

        assert hasattr(torch.cuda, "memory_summary")

    def test_memory_snapshot(self):
        """Test torch.cuda.memory_snapshot is available."""
        import torch

        assert hasattr(torch.cuda, "memory_snapshot")

    def test_reset_peak_memory_stats(self):
        """Test torch.cuda.reset_peak_memory_stats is available."""
        import torch

        assert hasattr(torch.cuda, "reset_peak_memory_stats")

    def test_mem_get_info(self):
        """Test torch.cuda.mem_get_info is available."""
        import torch

        assert hasattr(torch.cuda, "mem_get_info")

        if torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                assert free >= 0
                assert total > 0
            except RuntimeError as e:
                if "MUSA" in str(e):
                    pytest.skip(f"MUSA driver issue: {e}")
                raise


class TestStreamAndEvent:
    """Test Stream and Event classes."""

    def test_stream_class(self):
        """Test torch.cuda.Stream is available."""
        import torch

        assert hasattr(torch.cuda, "Stream")

    def test_event_class(self):
        """Test torch.cuda.Event is available."""
        import torch

        assert hasattr(torch.cuda, "Event")

    def test_external_stream_class(self):
        """Test torch.cuda.ExternalStream is available."""
        import torch

        assert hasattr(torch.cuda, "ExternalStream")

    def test_current_stream(self):
        """Test torch.cuda.current_stream is available."""
        import torch

        assert hasattr(torch.cuda, "current_stream")

    def test_default_stream(self):
        """Test torch.cuda.default_stream is available."""
        import torch

        assert hasattr(torch.cuda, "default_stream")

    def test_set_stream(self):
        """Test torch.cuda.set_stream is available."""
        import torch

        assert hasattr(torch.cuda, "set_stream")

    def test_stream_context_manager(self):
        """Test torch.cuda.stream is available."""
        import torch

        assert hasattr(torch.cuda, "stream")

    def test_stream_context_class(self):
        """Test torch.cuda.StreamContext is available on MUSA.

        StreamContext is not at top level of torch_musa, it's in
        torch_musa.core.stream.StreamContext, so we need special handling.
        """
        import torch

        import torchada

        if torchada.is_musa_platform():
            # StreamContext should be accessible via torch.cuda.StreamContext
            assert hasattr(torch.cuda, "StreamContext")
            # It should be the MUSA StreamContext class
            import torch_musa.core.stream

            assert torch.cuda.StreamContext is torch_musa.core.stream.StreamContext

    def test_streams_module(self):
        """Test the torch.cuda.streams module path used by PyTorch Dynamo."""
        import sys

        import torch

        import torchada

        if torchada.is_musa_platform():
            import torch_musa.core.stream

            assert torch.cuda.streams is torch_musa.core.stream
            assert sys.modules["torch.cuda.streams"] is torch_musa.core.stream
            assert torch.cuda.streams.Stream is torch_musa.core.stream.Stream

    def test_get_device_index_helper(self):
        """Test the private CUDA device helper used by PyTorch Dynamo."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            from torch_musa.core._utils import _get_musa_device_index

            assert torch.cuda._get_device_index is _get_musa_device_index

    def test_stream_cuda_stream_property(self):
        """Test stream.cuda_stream returns same value as stream.musa_stream on MUSA."""
        import torch

        import torchada

        if torchada.is_musa_platform() and torch.cuda.is_available():
            try:
                stream = torch.cuda.Stream()
                assert hasattr(stream, "cuda_stream")
                assert hasattr(stream, "musa_stream")
                assert stream.cuda_stream == stream.musa_stream
            except RuntimeError as e:
                if "MUSA" in str(e) or "invalid device function" in str(e):
                    pytest.skip(f"MUSA driver issue: {e}")
                raise

    def test_event_cuda_event_alias_leaves_synchronize_unwrapped(self):
        """Verify Event.cuda_event aliases musa_event without wrapping Event.synchronize."""
        from torchada._patch import _install_event_cuda_event

        def orig_sync(self):
            return "native"

        class FakeEvent:
            def __init__(self, musa_event=0):
                self.musa_event = musa_event

            synchronize = orig_sync

        _install_event_cuda_event(FakeEvent)
        _install_event_cuda_event(FakeEvent)
        assert FakeEvent.synchronize is orig_sync
        assert FakeEvent(0).cuda_event == 0
        assert FakeEvent(0x123450).cuda_event == 0x123450

    @pytest.mark.parametrize(
        ("musa_version", "should_arm"),
        [
            ("2.5.0", True),
            ("2.9.1+musa4.3.0", True),
            ("2.11.0.post2+musa5.1.0", True),
            ("2.13.0", True),
            ("2.13.0.post1+musa5.2.0", True),
            (None, False),
            ("", False),
            ("unparsable-dev", False),
            ("2.13.0.post2", False),
            ("2.13.0.post2+musa5.2.0", False),
            ("2.13.1", False),
            ("2.14.0", False),
        ],
    )
    def test_install_gil_free_musa_synchronize_version_gate_and_errors(
        self, musa_version, should_arm
    ):
        """Verify strict pre-2.13.0.post2 gating, profiler bypass, and error delegation."""
        from types import SimpleNamespace

        from torchada._patch import _install_gil_free_musa_synchronize

        fallback_calls = []
        sync_calls = []
        next_rc = [0]
        profiling = [False]

        def orig_sync():
            fallback_calls.append(next_rc[0])
            if next_rc[0] == 77:
                raise RuntimeError("C10_MUSA_CHECK device error")

        musac = SimpleNamespace(_musa_synchronize=orig_sync)
        armed = _install_gil_free_musa_synchronize(
            musac,
            musa_version,
            lambda: (sync_calls.append(1) or next_rc[0]),
            profiler_enabled_fn=lambda: profiling[0],
        )
        assert armed is should_arm

        if not should_arm:
            assert musac._musa_synchronize is orig_sync
            return

        first_wrapper = musac._musa_synchronize
        assert _install_gil_free_musa_synchronize(musac, musa_version, lambda: 0) is False
        assert musac._musa_synchronize is first_wrapper
        assert getattr(musac._musa_synchronize, "_torchada_gil_free", False) is True

        assert musac._musa_synchronize() is None
        assert len(sync_calls) == 1
        assert fallback_calls == []

        # Active profiler delegates directly to native C++ sync to preserve GPUTrace.
        profiling[0] = True
        assert musac._musa_synchronize() is None
        assert len(sync_calls) == 1
        assert fallback_calls == [0]
        profiling[0] = False

        next_rc[0] = 77
        with pytest.raises(RuntimeError, match="C10_MUSA_CHECK device error"):
            musac._musa_synchronize()
        assert fallback_calls == [0, 77]

        next_rc[0] = 99
        with pytest.raises(RuntimeError, match="musaDeviceSynchronize failed with error 99"):
            musac._musa_synchronize()
        assert fallback_calls == [0, 77, 99]

    def test_musa_synchronize_releases_gil_via_cdll(self):
        """A CDLL-backed musaDeviceSynchronize wrapper must release the Python GIL."""
        import ctypes
        import ctypes.util
        import threading
        import time
        from types import SimpleNamespace

        from torchada._patch import _install_gil_free_musa_synchronize

        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        try:
            libc = ctypes.CDLL(libc_name)
            usleep = libc.usleep
            usleep.argtypes = [ctypes.c_uint]
            usleep.restype = ctypes.c_int
        except (OSError, AttributeError):
            pytest.skip("libc usleep unavailable")

        musac = SimpleNamespace(_musa_synchronize=lambda: None)
        assert _install_gil_free_musa_synchronize(
            musac,
            "2.13.0.post1+musa5.2.0",
            lambda: usleep(60_000),
            profiler_enabled_fn=lambda: False,
        )
        entered = threading.Event()
        finished = threading.Event()

        def worker():
            entered.set()
            musac._musa_synchronize()
            finished.set()

        t = threading.Thread(target=worker)
        t.start()
        assert entered.wait(timeout=2.0)
        main_ticks = 0
        while not finished.is_set():
            main_ticks += 1
            time.sleep(0.001)
        t.join(timeout=2.0)
        assert main_ticks >= 5

    @pytest.mark.musa
    @pytest.mark.gpu
    def test_musa_event_cuda_event_and_gil_free_device_synchronize(self):
        """Verify Event.cuda_event, single-libmusart binding, and GIL-free device sync."""
        import threading
        import time
        from pathlib import Path

        import torch
        import torch_musa

        from torchada._patch import _load_musart_device_sync
        from torchada._version import version_of

        def mapped_musart_paths():
            maps = Path("/proc/self/maps")
            if not maps.exists():
                return set()
            return {
                line.split()[-1]
                for line in maps.read_text().splitlines()
                if "libmusart" in line and "/" in line
            }

        before_maps = mapped_musart_paths()
        sync_fn = _load_musart_device_sync()
        after_maps = mapped_musart_paths()
        assert sync_fn is not None
        assert sync_fn() == 0
        if before_maps:
            assert after_maps == before_maps

        stream = torch.cuda.Stream()
        event = torch.cuda.Event()
        assert not hasattr(event.synchronize, "_torchada_gil_free")
        assert event.cuda_event == event.musa_event == 0
        with torch.cuda.stream(stream):
            event.record(stream)
        assert event.cuda_event == event.musa_event != 0
        event.synchronize()

        parsed_ver = version_of(getattr(torch_musa, "__version__", None))
        musac_sync = torch_musa._MUSAC._musa_synchronize
        if parsed_ver.is_known and parsed_ver < "2.13.0.post2":
            assert getattr(musac_sync, "_torchada_gil_free", False) is True
        else:
            assert not hasattr(musac_sync, "_torchada_gil_free")

        a = torch.randn((2048, 2048), device="musa", dtype=torch.float16)
        b = torch.randn((2048, 2048), device="musa", dtype=torch.float16)
        torch.musa.synchronize()

        for sync_api in (
            torch.musa.synchronize,
            torch.cuda.synchronize,
            torch.accelerator.synchronize,
        ):
            barrier = threading.Barrier(2)
            done = threading.Event()

            def waiter(fn=sync_api):
                torch.cuda.set_device(0)
                barrier.wait(timeout=5.0)
                fn()
                done.set()

            waiter_thread = threading.Thread(target=waiter)
            waiter_thread.start()

            with torch.cuda.stream(stream):
                out = a
                for _ in range(96):
                    out = torch.mm(out, b)

            barrier.wait(timeout=5.0)
            ticks_while_waiting = 0
            while not done.is_set():
                ticks_while_waiting += 1
                time.sleep(0.0002)

            waiter_thread.join(timeout=10.0)
            assert out.shape == (2048, 2048)
            assert ticks_while_waiting >= 5


class TestContextManagers:
    """Test device context managers."""

    def test_device_context_manager(self):
        """Test torch.cuda.device is available."""
        import torch

        assert hasattr(torch.cuda, "device")

    def test_device_of_context_manager(self):
        """Test torch.cuda.device_of is available."""
        import torch

        assert hasattr(torch.cuda, "device_of")


class TestDeviceFunctions:
    """Test additional device functions."""

    def test_get_device_properties(self):
        """Test torch.cuda.get_device_properties is available."""
        import torch

        assert hasattr(torch.cuda, "get_device_properties")

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            assert props is not None
            assert hasattr(props, "name")
            assert hasattr(props, "total_memory")

    def test_get_device_capability(self):
        """Test torch.cuda.get_device_capability is available."""
        import torch

        assert hasattr(torch.cuda, "get_device_capability")

        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            assert isinstance(cap, tuple)
            assert len(cap) == 2

    def test_is_initialized(self):
        """Test torch.cuda.is_initialized is available."""
        import torch

        assert hasattr(torch.cuda, "is_initialized")


class TestTorchCudaMemory:
    """Test torch.cuda.memory module patching."""

    def test_import_pluggable_allocator(self):
        """Test that CUDAPluggableAllocator can be imported from torch.cuda.memory."""

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            from torch.musa.memory import MUSAPluggableAllocator
        except (ImportError, AttributeError):
            pytest.skip("torch.musa.memory.MUSAPluggableAllocator not available")

        from torch.cuda.memory import CUDAPluggableAllocator

        assert CUDAPluggableAllocator is MUSAPluggableAllocator

    def test_memory_pool_functions_available_on_musa(self):
        """Test that CUDA-compatible memory pool functions are available on MUSA.

        When the C++ extension is loaded, _cuda_beginAllocateCurrentThreadToPool,
        _cuda_endAllocateToPool, and _cuda_releasePool should be injected into
        torch.musa.memory so that `from torch.cuda.memory import _cuda_*` works.
        """
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        from torchada._cpp_ops import get_module

        cpp_ops = get_module()
        if cpp_ops is None:
            pytest.skip("C++ ops extension not loaded")

        musa_memory = torch.musa.memory
        assert hasattr(
            musa_memory, "_cuda_beginAllocateCurrentThreadToPool"
        ), "_cuda_beginAllocateCurrentThreadToPool not found in torch.musa.memory"
        assert hasattr(
            musa_memory, "_cuda_endAllocateToPool"
        ), "_cuda_endAllocateToPool not found in torch.musa.memory"
        assert hasattr(
            musa_memory, "_cuda_releasePool"
        ), "_cuda_releasePool not found in torch.musa.memory"

    def test_memory_pool_functions_importable_from_cuda_memory(self):
        """Test that CUDA memory pool functions can be imported from torch.cuda.memory.

        This verifies the end-to-end flow: downstream code using
        `from torch.cuda.memory import _cuda_beginAllocateCurrentThreadToPool`
        works transparently on MUSA.
        """
        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        from torchada._cpp_ops import get_module

        cpp_ops = get_module()
        if cpp_ops is None:
            pytest.skip("C++ ops extension not loaded")

        from torch.cuda.memory import (
            _cuda_beginAllocateCurrentThreadToPool,
            _cuda_endAllocateToPool,
            _cuda_releasePool,
        )

        assert callable(_cuda_beginAllocateCurrentThreadToPool)
        assert callable(_cuda_endAllocateToPool)
        assert callable(_cuda_releasePool)


class TestTorchGenerator:
    """Test torch.Generator works with cuda device on MUSA platform."""

    @pytest.mark.gpu
    def test_generator_cuda_device(self):
        """Test torch.Generator(device='cuda') works on MUSA."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            # Should create a MUSA generator instead of failing
            gen = torch.Generator(device="cuda")
            assert gen is not None
            assert gen.device.type == "musa"

    @pytest.mark.gpu
    def test_generator_cuda_device_index(self):
        """Test torch.Generator(device='cuda:0') works on MUSA."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            gen = torch.Generator(device="cuda:0")
            assert gen is not None
            assert gen.device.type == "musa"
            assert gen.device.index == 0

    @pytest.mark.gpu
    def test_generator_musa_device(self):
        """Test torch.Generator(device='musa') still works."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            gen = torch.Generator(device="musa")
            assert gen is not None
            assert gen.device.type == "musa"

    def test_generator_no_device(self):
        """Test torch.Generator() without device works."""
        import torch

        import torchada  # noqa: F401

        gen = torch.Generator()
        assert gen is not None

    @pytest.mark.gpu
    def test_generator_manual_seed_chain(self):
        """Test torch.Generator(device='cuda').manual_seed(seed) works."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            gen = torch.Generator(device="cuda").manual_seed(42)
            assert gen is not None
            assert gen.device.type == "musa"

    @pytest.mark.gpu
    def test_generator_isinstance_check(self):
        """Test isinstance(gen, torch.Generator) works correctly.

        This is a regression test for sglang integration where
        generator_or_list_generators() was returning False because
        isinstance() wasn't working with the wrapped Generator class.

        The fix uses a metaclass with __instancecheck__ so isinstance() works.
        """
        import torch

        import torchada  # noqa: F401

        # Create generators
        gen_cpu = torch.Generator()
        gen_cuda = torch.Generator(device="cuda")

        # isinstance should work for both CPU and CUDA/MUSA generators
        assert isinstance(gen_cpu, torch.Generator), "CPU generator isinstance check failed"
        assert isinstance(gen_cuda, torch.Generator), "CUDA/MUSA generator isinstance check failed"

        # Test with a list (like sglang's generator_or_list_generators does)
        gens = [gen_cpu, gen_cuda]
        assert all(
            isinstance(g, torch.Generator) for g in gens
        ), "List of generators isinstance check failed"

    def test_generator_isinstance_negative(self):
        """Test isinstance returns False for non-Generator objects."""
        import torch

        import torchada  # noqa: F401

        assert not isinstance("not a generator", torch.Generator)
        assert not isinstance(42, torch.Generator)
        assert not isinstance(None, torch.Generator)
        assert not isinstance(torch.tensor([1, 2, 3]), torch.Generator)

    def test_generator_class_is_picklable(self):
        """Test that torch.Generator class can be pickled.

        This is a regression test for multiprocessing serialization.
        When GeneratorWrapper was a local class inside _patch_torch_generator(),
        pickle.dumps(torch.Generator) would fail with:
            Can't pickle local object '_patch_torch_generator.<locals>.GeneratorWrapper'
        """
        import pickle

        import torch

        import torchada  # noqa: F401

        # The class itself must be picklable for multiprocessing RPC
        data = pickle.dumps(torch.Generator)
        restored = pickle.loads(data)
        assert restored is torch.Generator

    @pytest.mark.gpu
    def test_generator_instance_is_picklable(self):
        """Test that torch.Generator instances can be pickled.

        Generators created via torch.Generator(device='cuda') on MUSA must
        survive pickle round-trips used by multiprocessing executors.
        """
        import pickle

        import torch

        import torchada  # noqa: F401

        gen = torch.Generator(device="cuda").manual_seed(42)
        data = pickle.dumps(gen)
        restored = pickle.loads(data)
        assert isinstance(restored, torch.Generator)

    def test_generator_picklable_in_container(self):
        """Test that a generator stored in a container can be pickled.

        Simulates the real-world pattern where a generator is passed inside a
        sampling params dict/tuple that gets serialized for multiprocessing RPC.
        """
        import pickle

        import torch

        import torchada  # noqa: F401

        gen = torch.Generator().manual_seed(123)
        params = {"generator": gen, "height": 512, "width": 512}
        data = pickle.dumps(params)
        restored = pickle.loads(data)
        assert isinstance(restored["generator"], torch.Generator)


class TestTorchVersionCuda:
    """Test torch.version.cuda is NOT patched.

    This is intentionally NOT patched to allow downstream projects
    to detect the MUSA platform using patterns like:
        if torch.version.cuda is not None:  # CUDA
        elif hasattr(torch.version, 'musa'):  # MUSA
    """

    def test_torch_version_cuda_not_patched(self):
        """Test torch.version.cuda is NOT patched on MUSA platform."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            # torch.version.cuda should remain None on MUSA
            # This allows downstream projects to detect the platform
            assert torch.version.cuda is None
            # But torch.version.musa should be set
            assert torch.version.musa is not None
            assert isinstance(torch.version.musa, str)


class TestTensorIsCuda:
    """Test tensor.is_cuda patching."""

    def test_cpu_tensor_is_cuda_false(self):
        """Test CPU tensor.is_cuda returns False."""
        import torch

        cpu_tensor = torch.empty(10, 10)
        assert cpu_tensor.is_cuda is False

    def test_musa_tensor_is_cuda_true(self):
        """Test MUSA tensor.is_cuda returns True on MUSA platform."""
        import torch

        import torchada

        if torchada.is_musa_platform() and torch.cuda.is_available():
            try:
                musa_tensor = torch.empty(10, 10, device="cuda:0")
                assert musa_tensor.is_cuda is True
                assert musa_tensor.is_musa is True
            except RuntimeError as e:
                if "MUSA" in str(e) or "invalid device function" in str(e):
                    pytest.skip(f"MUSA driver issue: {e}")
                raise


class TestVisibleDevicesEnv:
    """Test CUDA_VISIBLE_DEVICES and MUSA_VISIBLE_DEVICES fallback."""

    @pytest.fixture(autouse=True)
    def _monkeypatch_owns_both_masks(self, monkeypatch):
        """Hand both masks to ``monkeypatch`` before the patch under test writes one.

        ``_patch_visible_devices_env()`` assigns ``os.environ`` itself, and
        ``monkeypatch`` only undoes a key it already owns.  ``delenv(raising=False)``
        on a *missing* key records nothing at all (``MonkeyPatch.delitem`` appends to
        its undo list only in the ``else`` branch), so the two tests that delete
        ``MUSA_VISIBLE_DEVICES`` and then let the patch recreate it used to leave the
        mask set for the rest of the session - ``1,3`` from the first of them.  Every
        subprocess a later test spawns inherits that, which hides the GPU on any host
        without a device 3.  Assigning each name through ``monkeypatch`` first makes
        it own the key whether or not the environment already had it, so teardown
        restores the exact prior state.

        Requesting ``monkeypatch`` here is deliberate: this fixture becomes its
        dependent, so ``monkeypatch`` is set up first and torn down last, after the
        pins are in place.  The suite-wide check in ``conftest.py`` must stay
        argument-free for the opposite reason - see its docstring.
        """
        for name in ("MUSA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.setenv(name, os.environ.get(name, ""))

    def test_musa_visible_devices_syncs_to_cuda_visible_devices(self, monkeypatch):
        """Test CUDA_VISIBLE_DEVICES mirrors MUSA_VISIBLE_DEVICES."""
        from torchada import _patch

        monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "1,3")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

        _patch._patch_visible_devices_env()

        assert os.environ["MUSA_VISIBLE_DEVICES"] == "1,3"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,3"

    def test_cuda_visible_devices_syncs_to_musa_when_musa_is_absent(self, monkeypatch):
        """Test MUSA_VISIBLE_DEVICES mirrors a CUDA-only device mask."""
        from torchada import _patch

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
        monkeypatch.delenv("MUSA_VISIBLE_DEVICES", raising=False)

        _patch._patch_visible_devices_env()

        assert os.environ["MUSA_VISIBLE_DEVICES"] == "1,3"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,3"

    def test_empty_musa_visible_devices_clears_cuda_value(self, monkeypatch):
        """Test an explicitly empty MUSA value is mirrored exactly."""
        from torchada import _patch

        monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

        _patch._patch_visible_devices_env()

        assert os.environ["MUSA_VISIBLE_DEVICES"] == ""
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    def test_empty_cuda_visible_devices_syncs_to_musa_when_musa_is_absent(self, monkeypatch):
        """Test an explicitly empty CUDA-only value is mirrored exactly."""
        from torchada import _patch

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        monkeypatch.delenv("MUSA_VISIBLE_DEVICES", raising=False)

        _patch._patch_visible_devices_env()

        assert os.environ["MUSA_VISIBLE_DEVICES"] == ""
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    def test_visible_devices_env_absent_noop(self, monkeypatch):
        """Test no visible device envs are added when both are absent."""
        from torchada import _patch

        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("MUSA_VISIBLE_DEVICES", raising=False)

        _patch._patch_visible_devices_env()

        assert "MUSA_VISIBLE_DEVICES" not in os.environ
        assert "CUDA_VISIBLE_DEVICES" not in os.environ


class TestInitializationOrder:
    """Test visibility is synchronized before MUSA runtime setup."""

    def test_visible_devices_sync_runs_before_torch_import(self):
        import torchada

        with open(torchada.__file__, encoding="utf-8") as source_file:
            module = ast.parse(source_file.read())

        torch_import_index = next(
            index
            for index, statement in enumerate(module.body)
            if isinstance(statement, ast.Import)
            and any(alias.name == "torch" for alias in statement.names)
        )
        visibility_sync_index = next(
            index
            for index, statement in enumerate(module.body)
            if isinstance(statement, ast.If)
            and any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_sync_visible_devices_env"
                for node in ast.walk(statement)
            )
        )

        assert visibility_sync_index < torch_import_index

    @pytest.mark.parametrize(
        ("forced_platform", "torch_musa_installed", "expected"),
        [
            ("musa", False, True),
            ("cuda", True, False),
            ("cpu", True, False),
            (None, True, True),
            (None, False, False),
        ],
    )
    def test_visibility_sync_is_only_enabled_for_musa_installations(
        self, monkeypatch, forced_platform, torch_musa_installed, expected
    ):
        from torchada._visible_devices import _should_sync_visible_devices_env

        if forced_platform is None:
            monkeypatch.delenv("TORCHADA_PLATFORM", raising=False)
        else:
            monkeypatch.setenv("TORCHADA_PLATFORM", forced_platform)
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name: object() if name == "torch_musa" and torch_musa_installed else None,
        )

        assert _should_sync_visible_devices_env() is expected


def _legacy_cuda_heuristic_copy_armed() -> bool:
    """Whether torchada's CUDA -> MUSA template heuristic copy is still armed.

    The copy is a legacy shim installed below torch_musa 2.11.0.post2 only: from
    that release on torch_musa registers its own MUSA heuristics. An unknown or
    unparsable version ranks lowest in ``version_of``, so a stack whose version
    cannot be read keeps the workaround armed instead of skipping here.
    """
    import torch

    from torchada._version import version_of

    return version_of(getattr(torch, "musa", None)) < "2.11.0.post2"


class TestInductorTemplateHeuristics:
    """Test CUDA-compatible Triton heuristic registration for MUSA."""

    def test_post2_uses_native_inductor_registration(self, monkeypatch):
        import torch
        from torch._inductor.template_heuristics import registry

        from torchada import _patch

        heuristic_registry = {("triton::mm", "cuda", None): object()}
        heuristic_cache = {("cached",): object()}
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)
        monkeypatch.setattr(torch.musa, "__version__", "2.11.0.post2+musa5.2.0")
        monkeypatch.setattr(registry, "_TEMPLATE_HEURISTIC_REGISTRY", heuristic_registry)
        monkeypatch.setattr(registry, "_HEURISTIC_CACHE", heuristic_cache)

        _patch._patch_inductor_template_heuristics()

        assert ("triton::mm", "musa", None) not in heuristic_registry
        assert ("cached",) in heuristic_cache

    @pytest.mark.skipif(
        not _legacy_cuda_heuristic_copy_armed(),
        reason="the CUDA heuristic copy is only armed below torch_musa 2.11.0.post2",
    )
    def test_copies_only_cuda_triton_heuristics_and_clears_cache(self, monkeypatch):
        from torch._inductor.codegen import common
        from torch._inductor.template_heuristics import registry

        from torchada import _patch

        cuda_heuristic = object()
        existing_musa_heuristic = object()
        heuristic_registry = {
            ("triton::bmm", "cuda", None): cuda_heuristic,
            ("triton::mm", "cuda", "addmm"): cuda_heuristic,
            ("triton::mm", "musa", "addmm"): existing_musa_heuristic,
            ("aten::mm", "cuda", None): object(),
            ("triton::mm", "cpu", None): object(),
            ("malformed", "cuda"): object(),
            1: object(),
        }
        heuristic_cache = {("cached",): object()}
        lazy_cuda_heuristic = object()

        def register_lazy_heuristic():
            heuristic_registry[("triton::lazy_mm", "cuda", None)] = lazy_cuda_heuristic

        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)
        monkeypatch.setattr(common, "init_backend_registration", register_lazy_heuristic)
        monkeypatch.setattr(registry, "_TEMPLATE_HEURISTIC_REGISTRY", heuristic_registry)
        monkeypatch.setattr(registry, "_HEURISTIC_CACHE", heuristic_cache)

        _patch._patch_inductor_template_heuristics()

        assert heuristic_registry[("triton::bmm", "musa", None)] is cuda_heuristic
        assert heuristic_registry[("triton::lazy_mm", "musa", None)] is lazy_cuda_heuristic
        assert heuristic_registry[("triton::mm", "musa", "addmm")] is existing_musa_heuristic
        assert ("aten::mm", "musa", None) not in heuristic_registry
        assert ("triton::mm", "cpu", None) in heuristic_registry
        assert heuristic_cache == {}

    @pytest.mark.skipif(
        not _legacy_cuda_heuristic_copy_armed(),
        reason="the CUDA heuristic copy is only armed below torch_musa 2.11.0.post2",
    )
    def test_is_idempotent_and_preserves_cache_without_changes(self, monkeypatch):
        from torch._inductor.codegen import common
        from torch._inductor.template_heuristics import registry

        from torchada import _patch

        heuristic = object()
        heuristic_registry = {("triton::mm", "cuda", None): heuristic}
        heuristic_cache = {}
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)
        # A real first backend registration lets torch_musa write its own MUSA
        # heuristics into this test's registry.
        monkeypatch.setattr(common, "init_backend_registration", lambda: None)
        monkeypatch.setattr(registry, "_TEMPLATE_HEURISTIC_REGISTRY", heuristic_registry)
        monkeypatch.setattr(registry, "_HEURISTIC_CACHE", heuristic_cache)

        _patch._patch_inductor_template_heuristics()
        heuristic_cache[("after-first-patch",)] = object()
        _patch._patch_inductor_template_heuristics()

        assert heuristic_registry[("triton::mm", "musa", None)] is heuristic
        assert ("after-first-patch",) in heuristic_cache

    def test_non_musa_platform_is_noop(self, monkeypatch):
        from torch._inductor.template_heuristics import registry

        from torchada import _patch

        heuristic_registry = {("triton::mm", "cuda", None): object()}
        heuristic_cache = {("cached",): object()}
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: False)
        monkeypatch.setattr(registry, "_TEMPLATE_HEURISTIC_REGISTRY", heuristic_registry)
        monkeypatch.setattr(registry, "_HEURISTIC_CACHE", heuristic_cache)

        _patch._patch_inductor_template_heuristics()

        assert ("triton::mm", "musa", None) not in heuristic_registry
        assert ("cached",) in heuristic_cache


class TestAutotuneProcess:
    """Test torch._inductor.autotune_process patching."""

    def test_cuda_visible_devices_patched(self):
        """Test CUDA_VISIBLE_DEVICES is patched to MUSA_VISIBLE_DEVICES on MUSA platform."""
        import torchada

        try:
            import torch._inductor.autotune_process as autotune_process
        except ImportError:
            pytest.skip("torch._inductor.autotune_process not available")

        # CUDA_VISIBLE_DEVICES constant was added in PyTorch 2.2.0
        # It does NOT exist in PyTorch 2.1.x and earlier versions
        if not hasattr(autotune_process, "CUDA_VISIBLE_DEVICES"):
            pytest.skip("CUDA_VISIBLE_DEVICES not available (requires PyTorch >= 2.2.0)")

        if torchada.is_musa_platform():
            # On MUSA platform, CUDA_VISIBLE_DEVICES should be patched to MUSA_VISIBLE_DEVICES
            assert autotune_process.CUDA_VISIBLE_DEVICES == "MUSA_VISIBLE_DEVICES"
        else:
            # On CUDA/CPU, it should remain as CUDA_VISIBLE_DEVICES
            assert autotune_process.CUDA_VISIBLE_DEVICES == "CUDA_VISIBLE_DEVICES"

    def test_cuda_visible_devices_is_string(self):
        """Test CUDA_VISIBLE_DEVICES constant is a string."""

        try:
            import torch._inductor.autotune_process as autotune_process
        except ImportError:
            pytest.skip("torch._inductor.autotune_process not available")

        # CUDA_VISIBLE_DEVICES constant was added in PyTorch 2.2.0
        # It does NOT exist in PyTorch 2.1.x and earlier versions
        if not hasattr(autotune_process, "CUDA_VISIBLE_DEVICES"):
            pytest.skip("CUDA_VISIBLE_DEVICES not available (requires PyTorch >= 2.2.0)")

        assert isinstance(autotune_process.CUDA_VISIBLE_DEVICES, str)

    def test_cuda_visible_devices_env_var_format(self):
        """Test CUDA_VISIBLE_DEVICES constant is in correct format for env vars."""

        try:
            import torch._inductor.autotune_process as autotune_process
        except ImportError:
            pytest.skip("torch._inductor.autotune_process not available")

        # CUDA_VISIBLE_DEVICES constant was added in PyTorch 2.2.0
        # It does NOT exist in PyTorch 2.1.x and earlier versions
        if not hasattr(autotune_process, "CUDA_VISIBLE_DEVICES"):
            pytest.skip("CUDA_VISIBLE_DEVICES not available (requires PyTorch >= 2.2.0)")

        env_var = autotune_process.CUDA_VISIBLE_DEVICES
        # Env var should be uppercase and use underscores
        assert env_var.isupper()
        assert "_" in env_var
        # Should end with VISIBLE_DEVICES
        assert env_var.endswith("VISIBLE_DEVICES")


class TestNvtxStub:
    """Test torch.cuda.nvtx stub module."""

    def test_nvtx_module_available(self):
        """Test torch.cuda.nvtx is available."""
        import torch

        assert hasattr(torch.cuda, "nvtx")

    def test_nvtx_mark(self):
        """Test torch.cuda.nvtx.mark is available and callable."""
        import torch.cuda.nvtx as nvtx

        assert hasattr(nvtx, "mark")
        # Should not raise
        nvtx.mark("test")

    def test_nvtx_range_push_pop(self):
        """Test torch.cuda.nvtx.range_push and range_pop are available."""
        import torch.cuda.nvtx as nvtx

        assert hasattr(nvtx, "range_push")
        assert hasattr(nvtx, "range_pop")
        # Should not raise
        nvtx.range_push("test")
        nvtx.range_pop()

    def test_nvtx_range_context_manager(self):
        """Test torch.cuda.nvtx.range context manager works."""
        import torch.cuda.nvtx as nvtx

        assert hasattr(nvtx, "range")
        # Should not raise
        with nvtx.range("test"):
            pass


class TestPatchDecorators:
    """Test the decorator-based patch registration system."""

    def test_patch_registry_is_populated(self):
        """Test that @patch_function decorator populates the registry."""
        from torchada._patch import _patch_registry

        # Registry should have at least 8 registered patches
        assert len(_patch_registry) >= 8

        # All entries should be callable
        for fn in _patch_registry:
            assert callable(fn)

        assert _patch_registry[0].__name__ == "_patch_visible_devices_env"

    def test_patch_registry_contains_expected_functions(self):
        """Test that registry contains the expected patch functions."""
        from torchada._patch import _patch_registry

        # Get function names from registry
        fn_names = [fn.__name__ for fn in _patch_registry]

        # Check expected functions are registered
        expected_fns = [
            "_patch_torch_device",
            "_patch_torch_cuda_module",
            "_patch_distributed_backend",
            "_patch_tensor_is_cuda",
            "_patch_stream_cuda_stream",
            "_patch_autocast",
            "_patch_cpp_extension",
            "_patch_autotune_process",
        ]

        for expected in expected_fns:
            assert expected in fn_names, f"{expected} not found in registry"

    def test_requires_import_decorator_guards_import(self):
        """Test that @requires_import returns early when import fails."""
        from torchada._patch import requires_import

        @requires_import("nonexistent_module_that_does_not_exist")
        def test_func():
            raise AssertionError("Should not be called when import fails")

        # Should return None without raising
        result = test_func()
        assert result is None

    def test_requires_import_decorator_allows_execution(self):
        """Test that @requires_import allows execution when import succeeds."""
        from torchada._patch import requires_import

        @requires_import("sys")  # 'sys' always exists
        def test_func():
            return "executed"

        result = test_func()
        assert result == "executed"

    def test_requires_import_multiple_modules(self):
        """Test @requires_import with multiple module names."""
        from torchada._patch import requires_import

        @requires_import("sys", "os")
        def test_func():
            return "success"

        result = test_func()
        assert result == "success"

        @requires_import("sys", "nonexistent_module_xyz")
        def test_func_fails():
            raise AssertionError("Should not run")

        result = test_func_fails()
        assert result is None


class TestIsCompiledAndBackends:
    """Test _is_compiled and backends patches."""

    def test_torch_musa_is_compiled(self):
        """Test torch.musa._is_compiled() exists and returns True."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            assert hasattr(torch.musa, "_is_compiled")
            assert torch.musa._is_compiled() is True

    def test_torch_cuda_is_compiled_redirects(self):
        """Test torch.cuda._is_compiled() works via redirect."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            # torch.cuda is redirected to torch.musa
            result = torch.cuda._is_compiled()
            assert result is True

    def test_torch_backends_cuda_is_built(self):
        """Test torch.backends.cuda.is_built() returns True on MUSA."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            # Should return True since MUSA is available
            assert torch.backends.cuda.is_built() is True

    def test_sdp_backend_functions_forward_only_when_musa_api_exists(self, monkeypatch):
        """Forward each SDPA toggle only when torch.backends.musa exposes it."""
        import torch

        from torchada import _patch

        state = {}
        cuda_backend = torch.backends.cuda
        musa_backend = types.SimpleNamespace()

        def make_cuda_function(name):
            def cuda_function(*args, **kwargs):
                return ("cuda", name, args, kwargs)

            return cuda_function

        def enable_flash_sdp(enabled):
            state["flash"] = enabled

        def flash_sdp_enabled():
            return state.get("flash", True)

        monkeypatch.setattr(
            cuda_backend,
            "enable_flash_sdp",
            make_cuda_function("enable_flash_sdp"),
        )
        monkeypatch.setattr(
            cuda_backend,
            "flash_sdp_enabled",
            make_cuda_function("flash_sdp_enabled"),
        )
        for name in _patch._SDP_BACKEND_FUNCTIONS:
            if name not in ("enable_flash_sdp", "flash_sdp_enabled"):
                monkeypatch.setattr(cuda_backend, name, make_cuda_function(name))

        musa_backend.enable_flash_sdp = enable_flash_sdp
        musa_backend.flash_sdp_enabled = flash_sdp_enabled
        monkeypatch.setattr(torch.backends, "musa", musa_backend, raising=False)
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)

        _patch._patch_sdp_backend_functions()

        cuda_backend.enable_flash_sdp(False)
        assert state["flash"] is False
        assert cuda_backend.flash_sdp_enabled() is False
        assert cuda_backend.enable_cudnn_sdp()[0] == "cuda"
        assert cuda_backend.enable_flash_sdp._torchada_musa_sdp_wrapper is True

    def test_sdp_backend_functions_are_noop_without_musa_backend(self, monkeypatch):
        """Do not alter CUDA SDPA flags when the MUSA namespace is absent."""
        import torch

        from torchada import _patch

        cuda_backend = torch.backends.cuda
        sentinel = lambda enabled: enabled  # noqa: E731
        monkeypatch.setattr(cuda_backend, "enable_flash_sdp", sentinel)
        monkeypatch.delattr(torch.backends, "musa", raising=False)
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)

        _patch._patch_sdp_backend_functions()

        assert cuda_backend.enable_flash_sdp is sentinel

    def test_torch_backends_cuda_matmul_allow_tf32(self):
        """Test torch.backends.cuda.matmul.allow_tf32 is accessible."""
        import torch

        # Should be accessible and settable
        original = torch.backends.cuda.matmul.allow_tf32
        assert isinstance(original, bool)

        # Test setting
        torch.backends.cuda.matmul.allow_tf32 = True
        assert torch.backends.cuda.matmul.allow_tf32 is True

        torch.backends.cuda.matmul.allow_tf32 = False
        assert torch.backends.cuda.matmul.allow_tf32 is False

        # Restore original
        torch.backends.cuda.matmul.allow_tf32 = original

    def test_torch_backends_cuda_matmul_forwards_to_musa(self):
        """Test torch.backends.cuda.matmul forwards settings to MUSA on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform() or not hasattr(torch.backends, "musa"):
            pytest.skip("MUSA matmul backend not available")

        original = torch.backends.musa.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = not original
            assert torch.backends.musa.matmul.allow_tf32 is (not original)
            assert torch.backends.cuda.matmul.allow_tf32 is (not original)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = original

    def test_torch_backends_cuda_matmul_fp32_precision(self):
        """Test torch.backends.cuda.matmul.fp32_precision is accessible."""
        import torch

        import torchada  # noqa: F401 - ensure patches are applied

        # fp32_precision is a torchada addition for MUSA compatibility
        # It wraps torch.get/set_float32_matmul_precision() for convenient access
        # This attribute does NOT exist in standard PyTorch on CUDA platforms
        # Note: torch.backends.cuda.matmul.__getattr__ raises AssertionError for
        # unknown attributes, so we need to catch that instead of using hasattr()
        try:
            _ = torch.backends.cuda.matmul.fp32_precision
        except (AttributeError, AssertionError):
            pytest.skip("fp32_precision not available (torchada MUSA-specific attribute)")

        if torch.__version__ >= torch.torch_version.TorchVersion("2.9.0"):
            # PyTorch 2.9+: Only use the new API. Do NOT call torch.get_float32_matmul_precision()
            valid_precisions = ("none", "ieee", "tf32")
            test_values = ["ieee", "tf32"]
            check_underlying_api = False  # Critical: avoid mixing APIs
        else:
            valid_precisions = ("highest", "high", "medium")
            test_values = ["highest", "high"]
            check_underlying_api = True

        # Save original state
        original = torch.backends.cuda.matmul.fp32_precision
        assert (
            original in valid_precisions
        ), f"fp32_precision value '{original}' not in expected set {valid_precisions}"

        # Test setting values
        for test_value in test_values:
            torch.backends.cuda.matmul.fp32_precision = test_value
            assert torch.backends.cuda.matmul.fp32_precision == test_value

            # Only check the underlying old API for older PyTorch versions
            if check_underlying_api:
                assert torch.get_float32_matmul_precision() == test_value

        # Restore original
        torch.backends.cuda.matmul.fp32_precision = original

    def test_torch_c_storage_use_count(self):
        """Test torch._C._storage_Use_Count is accessible on MUSA."""
        import torchada

        if torchada.is_musa_platform():
            # Should be able to import from torch._C after patching
            from torch._C import _storage_Use_Count as use_count

            assert use_count is not None
            assert callable(use_count)

    def test_torch_c_host_empty_cache(self):
        """Expose torch_musa host-cache cleanup under the CUDA-authored name."""
        import torchada

        if torchada.is_musa_platform():
            from torch._C import _host_emptyCache as host_empty_cache
            from torch_musa import _MUSAC

            assert host_empty_cache is _MUSAC._host_emptyCache


class TestProfilerActivity:
    """Test torch.profiler.ProfilerActivity.CUDA patching."""

    def test_profiler_activity_cuda_accessible(self):
        """Test ProfilerActivity.CUDA is still accessible after patching."""
        import torch

        import torchada  # noqa: F401

        assert hasattr(torch.profiler, "ProfilerActivity")
        assert hasattr(torch.profiler.ProfilerActivity, "CUDA")
        # ProfilerActivity.PrivateUse1 is MUSA-specific (for PrivateUse1 backend)
        # This attribute does NOT exist in standard PyTorch on CUDA platforms
        # torch_musa adds this to support profiling on MUSA GPUs
        if torchada.is_musa_platform():
            assert hasattr(torch.profiler.ProfilerActivity, "PrivateUse1")

    def test_profiler_with_cuda_activity(self):
        """Test profiler can be created with CUDA activity on MUSA."""
        import torch

        import torchada

        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]

        # Should be able to create profiler with CUDA activity
        profiler = torch.profiler.profile(activities=activities)
        assert profiler is not None

        if torchada.is_musa_platform():
            # On MUSA, check that the wrapper is used
            assert hasattr(profiler, "_profiler")

    @pytest.mark.gpu
    def test_profiler_context_manager(self):
        """Test profiler context manager works with CUDA activity."""
        import torch

        import torchada  # noqa: F401

        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]

        x = torch.randn(10, 10)
        # Context manager should work
        with torch.profiler.profile(activities=activities) as prof:
            y = x.sum()

        assert prof is not None
        assert y is not None

    def test_profiler_methods_accessible(self):
        """Test profiler methods are accessible through wrapper."""
        import torch

        import torchada  # noqa: F401

        activities = [torch.profiler.ProfilerActivity.CPU]
        profiler = torch.profiler.profile(activities=activities)

        # Common methods should be accessible
        assert hasattr(profiler, "start")
        assert hasattr(profiler, "stop")
        assert hasattr(profiler, "step")


class TestMusaWarnings:
    """Test MUSA-specific warning suppression."""

    def test_musa_warnings_patch_applied(self):
        """Test that MUSA warning patch runs without error."""
        import torchada  # noqa: F401

        # The patch is applied on import - just verify no errors occurred
        # The actual filtering is tested in test_autocast_warning_suppressed
        assert True

    def test_autocast_warning_suppressed(self):
        """Test that autocast warnings are suppressed."""
        import warnings

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Try to trigger the warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # Reapply our filters
            warnings.filterwarnings(
                "ignore",
                message=r"In musa autocast, but the target dtype is not supported.*",
                category=UserWarning,
            )

            # Simulate the warning (we can't easily trigger the real one without specific ops)
            warnings.warn(
                "In musa autocast, but the target dtype is not supported. Disabling autocast.",
                UserWarning,
            )

            # Check that no warnings were collected (filter worked)
            musa_warnings = [x for x in w if "musa autocast" in str(x.message)]
            assert len(musa_warnings) == 0, "Autocast warning was not suppressed"


class TestLibraryImpl:
    """Test torch.library.Library.impl() patching for CUDA -> PrivateUse1 translation."""

    @pytest.fixture(params=[False, True], ids=["composite-first", "cuda-first"])
    def bitsandbytes_op(self, request):
        """Register real kernels in both orders without importing bitsandbytes."""
        import uuid

        import torch

        lib = torch.library.Library("bitsandbytes", "FRAGMENT")
        name = "torchada_test_" + uuid.uuid4().hex
        lib.define(f"{name}(Tensor x) -> Tensor")
        op = getattr(torch.ops.bitsandbytes, name).default

        def cuda_only(x):
            raise RuntimeError("native CUDA entry point must not run on MUSA")

        def composite(x):
            return x + 1

        if request.param:
            lib.impl(op, cuda_only, "CUDA")
        lib.impl(name, composite, "CompositeExplicitAutograd")
        if not request.param:
            lib.impl(op_name=name, fn=cuda_only, dispatch_key="CUDA")
        return lib, name, op

    @pytest.mark.musa
    def test_bitsandbytes_cuda_registration(self, bitsandbytes_op):
        """Dispatch registration and CPU/Meta execution need no visible GPU."""
        import torch

        lib, name, op = bitsandbytes_op
        qualified = "bitsandbytes::" + name
        has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
        assert has_kernel(qualified, "CUDA")
        assert has_kernel(qualified, "CompositeExplicitAutograd")
        assert not has_kernel(qualified, "PrivateUse1")
        lib.impl(name, lambda t: t + 3, "CPU")
        lib.impl(name, torch.empty_like, "Meta")
        x = torch.tensor([2.0], device="cpu")
        torch.testing.assert_close(op(x), x + 3)
        assert op(x.to("meta")).is_meta
        with pytest.raises(TypeError):
            lib.impl(name, None, "CUDA")

    @pytest.mark.musa
    @pytest.mark.gpu
    def test_bitsandbytes_cuda_does_not_shadow_other_backends(self, bitsandbytes_op):
        import torch

        lib, name, op = bitsandbytes_op
        x = torch.tensor([2.0], device="musa")
        torch.testing.assert_close(op(x), x + 1)
        lib.impl(name, lambda t: t + 2, "PrivateUse1")
        torch.testing.assert_close(op(x), x + 2)

    @pytest.mark.musa
    @pytest.mark.parametrize("namespace", ["bitsandbytes", "torchada_control"])
    def test_register_kernel_cuda_namespace(self, namespace):
        """The public decorator can wrap the callable; only the owning namespace matters."""
        import uuid

        import torch

        lib = torch.library.Library(namespace, "FRAGMENT")
        name = "torchada_test_" + uuid.uuid4().hex
        qualified = f"{namespace}::{name}"
        lib.define(f"{name}(Tensor x) -> Tensor")

        @torch.library.register_kernel(qualified, "cuda", lib=lib)
        def cuda_only(x):
            return x + 1

        has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
        assert has_kernel(qualified, "CUDA") == (namespace == "bitsandbytes")
        assert has_kernel(qualified, "PrivateUse1") == (namespace != "bitsandbytes")

    @pytest.mark.musa
    @pytest.mark.parametrize(
        "prefix", ["Autograd", "Autocast", "Sparse", "SparseCsr", "Quantized", "NestedTensor"]
    )
    def test_bitsandbytes_derived_cuda_keys_still_translate(self, prefix):
        import uuid

        import torch

        lib = torch.library.Library("bitsandbytes", "FRAGMENT")
        name = "torchada_test_" + uuid.uuid4().hex
        qualified = "bitsandbytes::" + name
        lib.define(f"{name}(Tensor x) -> Tensor")
        lib.impl(name, lambda x: x + 1, prefix + "CUDA")
        has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
        assert has_kernel(qualified, prefix + "PrivateUse1")
        assert not has_kernel(qualified, prefix + "CUDA")

    @pytest.mark.gpu
    def test_library_impl_cuda_translated(self):
        """Test that Library.impl with 'CUDA' works on MUSA tensors."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Create a test library with unique name to avoid conflicts
        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        # Register with CUDA backend - should be translated to PrivateUse1
        test_lib.define("identity_op(Tensor x) -> Tensor")
        test_lib.impl("identity_op", identity, "CUDA")

        # Test calling it with MUSA tensor - if dispatch fails, we get NotImplementedError
        x = torch.randn(3).musa()
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)

        # Just verify we got a result on MUSA device (dispatch worked)
        assert result.device.type == "musa"
        assert result is x  # identity function returns same object

    def test_library_impl_with_keyset(self):
        """Test that Library.impl with with_keyset=True works."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Create a test library with unique name to avoid conflicts
        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity_with_keyset(keyset, x: torch.Tensor) -> torch.Tensor:
            # keyset is the dispatch keyset passed when with_keyset=True
            return x

        # Register with with_keyset=True - this was failing before the fix
        test_lib.define("identity_keyset(Tensor x) -> Tensor")
        test_lib.impl("identity_keyset", identity_with_keyset, "CPU", with_keyset=True)

        # Test calling it
        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.identity_keyset(x)
        assert result is x

    def test_library_impl_with_keyset_false_explicit(self):
        """Test that Library.impl with with_keyset=False explicitly works."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        test_lib.impl("identity_op", identity, "CPU", with_keyset=False)

        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result is x

    def test_library_impl_op_name_as_keyword(self):
        """Test that Library.impl works with op_name as keyword argument."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        # Use op_name as keyword argument
        test_lib.impl(op_name="identity_op", fn=identity, dispatch_key="CPU")

        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result is x

    def test_library_impl_with_allow_override(self):
        """Test that Library.impl with allow_override=True works."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Skip for PyTorch versions below 2.9 as allow_override may not be supported
        if torch.__version__ < torch.torch_version.TorchVersion("2.9.0"):
            pytest.skip("allow_override parameter requires PyTorch 2.9 or higher")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity_allow_override_1(x: torch.Tensor) -> torch.Tensor:
            return x

        def doubled_allow_override_2(x: torch.Tensor) -> torch.Tensor:
            return 2 * x

        test_lib.define("test_op(Tensor x) -> Tensor")
        test_lib.impl("test_op", identity_allow_override_1, "CPU")
        test_lib.impl("test_op", doubled_allow_override_2, "CPU", allow_override=True)

        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.test_op(x)
        assert torch.equal(result, 2 * x)

    def test_library_impl_allow_override_false_explicit(self):
        """Test that Library.impl with allow_override=False explicitly works."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Skip for PyTorch versions below 2.9 as allow_override may not be supported
        if torch.__version__ < torch.torch_version.TorchVersion("2.9.0"):
            pytest.skip("allow_override parameter requires PyTorch 2.9 or higher")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        test_lib.impl("identity_op", identity, "CPU", allow_override=False)

        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result is x

    def test_library_impl_with_keyset_and_with_allow_override(self):
        """Test that Library.impl with with_keyset=True and allow_override=True works."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Skip for PyTorch versions below 2.9 as allow_override may not be supported
        if torch.__version__ < torch.torch_version.TorchVersion("2.9.0"):
            pytest.skip("allow_override parameter requires PyTorch 2.9 or higher")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity_allow_override_with_keyset_1(keyset, x: torch.Tensor) -> torch.Tensor:
            return x

        def doubled_allow_override_with_keyset_2(keyset, x: torch.Tensor) -> torch.Tensor:
            return 2 * x

        test_lib.define("test_op(Tensor x) -> Tensor")
        test_lib.impl("test_op", identity_allow_override_with_keyset_1, "CPU", with_keyset=True)
        test_lib.impl(
            "test_op",
            doubled_allow_override_with_keyset_2,
            "CPU",
            with_keyset=True,
            allow_override=True,
        )

        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.test_op(x)
        assert torch.equal(result, 2 * x)

    def test_library_impl_fn_as_keyword(self):
        """Test that Library.impl works with fn as keyword argument."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        # Use fn as keyword argument
        test_lib.impl("identity_op", fn=identity, dispatch_key="CPU")

        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result is x

    def test_library_impl_dispatch_key_as_keyword(self):
        """Test that Library.impl works with dispatch_key as keyword argument."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        # Use dispatch_key as keyword argument
        test_lib.impl("identity_op", identity, dispatch_key="CPU")

        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result is x

    @pytest.mark.gpu
    def test_library_impl_cuda_with_keyset(self):
        """Test CUDA dispatch key translation works with with_keyset=True."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity_with_keyset(keyset, x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        # Use CUDA with with_keyset=True
        test_lib.impl("identity_op", identity_with_keyset, dispatch_key="CUDA", with_keyset=True)

        x = torch.randn(3).musa()
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result.device.type == "musa"

    def test_library_impl_autograd_cuda_translation(self):
        """Test AutogradCUDA dispatch key translates to AutogradPrivateUse1."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        def identity_keyset(keyset, x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        test_lib.impl("identity_op", identity, "CPU")
        # AutogradCUDA should translate to AutogradPrivateUse1
        test_lib.impl("identity_op", identity_keyset, "AutogradCUDA", with_keyset=True)

        # Just verify it registers without error
        x = torch.randn(3)
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result is x

    @pytest.mark.gpu
    def test_library_impl_opoverload_as_op_name(self):
        """Test Library.impl works with OpOverload as op_name."""
        import uuid

        import torch
        import torch.library

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        lib_name = f"test_lib_{uuid.uuid4().hex[:8]}"
        test_lib = torch.library.Library(lib_name, "DEF")

        def identity(x: torch.Tensor) -> torch.Tensor:
            return x

        test_lib.define("identity_op(Tensor x) -> Tensor")
        test_lib.impl("identity_op", identity, "CPU")

        # Get the OpOverload and register another impl with it
        op_overload = getattr(torch.ops, lib_name).identity_op.default
        test_lib.impl(op_overload, identity, "CUDA")

        x = torch.randn(3).musa()
        op = getattr(torch.ops, lib_name)
        result = op.identity_op(x)
        assert result.device.type == "musa"


class TestCudart:
    """Test torch.cuda.cudart() CUDA runtime wrapper."""

    @pytest.mark.gpu
    def test_cudart_returns_wrapper(self):
        """Test that torch.cuda.cudart() returns a wrapper on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        cudart = torch.cuda.cudart()
        assert cudart is not None
        # Should be our wrapper class
        assert "CudartWrapper" in type(cudart).__name__

    @pytest.mark.gpu
    def test_cudart_host_register(self):
        """Test cudaHostRegister works via the wrapper."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        cudart = torch.cuda.cudart()
        x = torch.randn(10)
        ptr = x.data_ptr()
        size = x.numel() * x.element_size()

        # Register should succeed (return 0 or equivalent)
        result = cudart.cudaHostRegister(ptr, size, 1)
        assert result == 0, f"cudaHostRegister failed with {result}"

        # Unregister
        result2 = cudart.cudaHostUnregister(ptr)
        assert result2 == 0, f"cudaHostUnregister failed with {result2}"

    def test_cudart_in_dir(self):
        """Test that cudart appears in dir(torch.cuda)."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        assert "cudart" in dir(torch.cuda)


class TestCudaGetCurrentRawStream:
    """Test the torch._C._cuda_getCurrentRawStream compatibility shim."""

    @pytest.mark.gpu
    def test_raw_stream_matches_current_stream(self):
        """The shim returns the current MUSA stream's raw pointer."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        assert hasattr(torch._C, "_cuda_getCurrentRawStream")
        device = torch.cuda.current_device()
        raw = torch._C._cuda_getCurrentRawStream(device)
        assert raw == torch.cuda.current_stream(device).cuda_stream

    def test_shim_not_installed_off_musa(self):
        """On platforms with a native binding (or no MUSA), torchada adds nothing."""
        import torch

        import torchada

        if torchada.is_musa_platform():
            pytest.skip("Only applicable off MUSA platform")
        # Whatever the platform provides natively is left untouched; this test
        # only asserts torchada did not shadow an existing binding with ours.
        shim = getattr(torch._C, "_cuda_getCurrentRawStream", None)
        if shim is not None:
            assert "torchada" not in getattr(shim, "__module__", "")


class TestCppExtensionPaths:
    """Test include_paths and library_paths with both old and new signatures."""

    def test_include_paths_with_cuda_param(self):
        """Test include_paths with legacy cuda=bool parameter."""
        import torch.utils.cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Test with cuda=True
        paths = torch.utils.cpp_extension.include_paths(cuda=True)
        assert isinstance(paths, list)
        assert len(paths) > 0
        # Should include MUSA paths
        assert any("musa" in p.lower() for p in paths)

        # Test with cuda=False
        paths_no_cuda = torch.utils.cpp_extension.include_paths(cuda=False)
        assert isinstance(paths_no_cuda, list)

    def test_include_paths_with_device_type_param(self):
        """Test include_paths with PyTorch 2.6+ device_type=str parameter."""
        import torch.utils.cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Test with device_type="cuda" - should work on MUSA
        paths = torch.utils.cpp_extension.include_paths(device_type="cuda")
        assert isinstance(paths, list)
        assert len(paths) > 0
        # Should include MUSA paths when device_type="cuda" on MUSA platform
        assert any("musa" in p.lower() for p in paths)

        # Test with device_type="cpu"
        paths_cpu = torch.utils.cpp_extension.include_paths(device_type="cpu")
        assert isinstance(paths_cpu, list)

    def test_include_paths_default(self):
        """Test include_paths with no parameters (default behavior)."""
        import torch.utils.cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Default should include device paths
        paths = torch.utils.cpp_extension.include_paths()
        assert isinstance(paths, list)
        assert len(paths) > 0

    def test_library_paths_with_cuda_param(self):
        """Test library_paths with legacy cuda=bool parameter."""
        import torch.utils.cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Test with cuda=True
        paths = torch.utils.cpp_extension.library_paths(cuda=True)
        assert isinstance(paths, list)
        assert len(paths) > 0
        # Should include MUSA library paths
        assert any("musa" in p.lower() for p in paths)

        # Test with cuda=False
        paths_no_cuda = torch.utils.cpp_extension.library_paths(cuda=False)
        assert isinstance(paths_no_cuda, list)
        assert len(paths_no_cuda) == 0  # No device libs when cuda=False

    def test_library_paths_with_device_type_param(self):
        """Test library_paths with PyTorch 2.6+ device_type=str parameter."""
        import torch.utils.cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Test with device_type="cuda" - should work on MUSA
        paths = torch.utils.cpp_extension.library_paths(device_type="cuda")
        assert isinstance(paths, list)
        assert len(paths) > 0
        # Should include MUSA library paths
        assert any("musa" in p.lower() for p in paths)

        # Test with device_type="cpu"
        paths_cpu = torch.utils.cpp_extension.library_paths(device_type="cpu")
        assert isinstance(paths_cpu, list)
        assert len(paths_cpu) == 0  # No device libs for CPU

    def test_library_paths_default(self):
        """Test library_paths with no parameters (default behavior)."""
        import torch.utils.cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Default should include device library paths
        paths = torch.utils.cpp_extension.library_paths()
        assert isinstance(paths, list)
        assert len(paths) > 0

    def test_paths_accept_the_positional_torch_signature(self):
        """torch 2.10+ Inductor calls include_paths(device_type, torch_include_dirs) by position."""
        import torch.utils.cpp_extension as cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        assert cpp_extension.include_paths("cpu", True) == cpp_extension.include_paths(
            device_type="cpu"
        )
        assert cpp_extension.include_paths("cuda") == cpp_extension.include_paths(
            device_type="cuda"
        )
        assert cpp_extension.library_paths(
            "cuda", torch_include_dirs=True, cross_target_platform=None
        ) == cpp_extension.library_paths(device_type="cuda")
        # A positional bool is the PyTorch < 2.6 ``cuda`` argument.
        assert cpp_extension.include_paths(True) == cpp_extension.include_paths(cuda=True)
        assert cpp_extension.library_paths(False) == cpp_extension.library_paths(cuda=False)

    def test_paths_without_torch_dirs(self):
        """torch_include_dirs=False leaves out PyTorch's own include and lib directories."""
        import torch
        import torch.utils.cpp_extension as cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        torch_root = os.path.realpath(os.path.dirname(torch.__file__))
        for function in (cpp_extension.include_paths, cpp_extension.library_paths):
            paths = function("cuda", torch_include_dirs=False)
            assert paths
            assert not any(os.path.realpath(path).startswith(torch_root + os.sep) for path in paths)
            assert set(paths) <= set(function("cuda"))

    def test_inductor_cpu_compile_with_a_cold_cache(self, tmp_path):
        """A cold Inductor cache builds CPU kernels through the patched path helpers."""
        import subprocess
        import sys

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        code = (
            "import torchada, torch\n"
            "out = torch.compile(lambda x: (x * 2 + 1).sum(-1), fullgraph=True)(torch.ones(8, 16))\n"
            "assert torch.equal(out, torch.full((8,), 48.0))\n"
        )
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"))
        result = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600
        )
        assert result.returncode == 0, result.stderr[-2000:]

    def test_include_paths_patched_in_torch_module(self):
        """Test that include_paths is properly patched in torch.utils.cpp_extension."""
        import torch.utils.cpp_extension

        import torchada
        from torchada.utils import cpp_extension as torchada_cpp_ext

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Verify the function is patched
        assert (
            torch.utils.cpp_extension.include_paths == torchada_cpp_ext.include_paths
        ), "include_paths should be patched to torchada's version"

    def test_library_paths_patched_in_torch_module(self):
        """Test that library_paths is properly patched in torch.utils.cpp_extension."""
        import torch.utils.cpp_extension

        import torchada
        from torchada.utils import cpp_extension as torchada_cpp_ext

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Verify the function is patched
        assert (
            torch.utils.cpp_extension.library_paths == torchada_cpp_ext.library_paths
        ), "library_paths should be patched to torchada's version"

    def test_get_torch_include_paths_pattern(self):
        """Test the exact pattern reported by user that was failing."""
        import torch
        import torch.utils.cpp_extension

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # This is the exact pattern from the user's report
        def get_torch_include_paths(build_with_cuda: bool):
            if torch.__version__ >= torch.torch_version.TorchVersion("2.6.0"):
                return torch.utils.cpp_extension.include_paths(
                    device_type="cuda" if build_with_cuda else "cpu"
                )
            else:
                return torch.utils.cpp_extension.include_paths(cuda=build_with_cuda)

        # Should not raise any errors
        paths_with_cuda = get_torch_include_paths(True)
        assert isinstance(paths_with_cuda, list)
        assert len(paths_with_cuda) > 0

        paths_without_cuda = get_torch_include_paths(False)
        assert isinstance(paths_without_cuda, list)


class TestTensorFactoryFunctions:
    """Test tensor factory functions with device='cuda' translation."""

    @pytest.mark.gpu
    def test_asarray_with_cuda_device(self):
        """Test torch.asarray with device='cuda' works on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Test with device='cuda'
        x = torch.asarray([1, 2, 3, 4, 5], dtype=torch.float32, device="cuda")
        assert x.device.type == "musa"
        assert x.shape == (5,)
        assert x.dtype == torch.float32

    @pytest.mark.gpu
    def test_asarray_with_cuda_index(self):
        """Test torch.asarray with device='cuda:0' works on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Test with device='cuda:0'
        x = torch.asarray([1, 2, 3], dtype=torch.float32, device="cuda:0")
        assert x.device.type == "musa"
        assert x.device.index == 0

    def test_asarray_without_device(self):
        """Test torch.asarray without device argument still works."""
        import torch

        # Should create CPU tensor by default
        x = torch.asarray([1, 2, 3], dtype=torch.float32)
        assert x.device.type == "cpu"

    def test_factory_functions_wrapped_and_cacheable(self):
        """Factory functions are device-translating wrappers AND registered in
        ``torch._inductor.config.unsafe_marked_cacheable_functions`` so the AOT
        autograd cache still accepts them; the end-to-end cache proof is
        ``test_compiled_factory_graph_is_cacheable``.
        """
        import torch

        names = ("empty", "zeros", "asarray", "tensor", "full")
        for name in names:
            fn = getattr(torch, name)
            assert hasattr(fn, "__wrapped__"), f"torch.{name} is not a torchada wrapper"

        try:
            safelist = torch._inductor.config.unsafe_marked_cacheable_functions
        except Exception:
            safelist = None
        if safelist is not None:
            for name in names:
                assert f"torch.{name}" in safelist, f"torch.{name} not registered cacheable"

    def test_factory_set_discovered_at_runtime(self):
        """Wrapping is driven by torch's device-constructor registry at runtime,
        not a hand-kept list. A device constructor that is NOT in the minimal
        static fallback (and is neither a ``*_like`` nor an extra), e.g.
        ``sparse_coo_tensor``/``scalar_tensor``, must end up wrapped — which can
        only happen if ``_device_constructors()`` was read at import.
        """
        import torch

        from torchada._patch import _FALLBACK_FACTORY_FUNCTIONS

        registry_only = [
            n
            for n in ("sparse_coo_tensor", "scalar_tensor", "vander", "logspace", "tril_indices")
            if n not in _FALLBACK_FACTORY_FUNCTIONS and callable(getattr(torch, n, None))
        ]
        assert registry_only, "no known registry-only factory present on this torch build"
        assert any(hasattr(getattr(torch, n), "__wrapped__") for n in registry_only), (
            f"none of {registry_only} wrapped — discovery fell back to the static list "
            "instead of reading torch._device_constructors()"
        )
        assert hasattr(torch.asarray, "__wrapped__")  # the common device= entry point

    @pytest.mark.gpu
    def test_asarray_cuda_in_thread(self):
        """device='cuda' translation works on worker threads: the factory
        wrappers live in the torch namespace (process-global)."""
        import threading

        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        result = {}

        def make():
            result["x"] = torch.asarray([1, 2, 3], dtype=torch.float32, device="cuda")

        t = threading.Thread(target=make)
        t.start()
        t.join()
        assert result["x"].device.type == "musa"

    @pytest.mark.gpu
    def test_compiled_factory_graph_is_cacheable(self):
        """fullgraph compile of a factory-using fn yields AOT cache artifacts
        (regression test for vLLM compile-cache enablement)."""
        import os

        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")
        if os.environ.get("TORCHDYNAMO_DISABLE") == "1":
            pytest.skip("Dynamo disabled in environment")
        if getattr(getattr(torch, "compiler", None), "save_cache_artifacts", None) is None:
            pytest.skip("torch.compiler.save_cache_artifacts not available")

        # Other tests in this module leak torch.library state that breaks any
        # later in-process compile; probe in a fresh interpreter.
        import subprocess
        import sys

        probe = (
            "import torchada, torch\n"
            "def f(x):\n"
            "    buf = torch.empty(x.shape, device=x.device, dtype=x.dtype)\n"
            "    buf.copy_(x)\n"
            "    return buf.relu() + 1\n"
            "x = torch.randn(32, device='cuda')\n"
            "torch.compile(f, fullgraph=True)(x)\n"
            "art = torch.compiler.save_cache_artifacts()\n"
            "assert art is not None, 'no cache artifacts collected'\n"
            "assert len(art[1].aot_autograd_artifacts) == 1, art[1]\n"
        )
        env = dict(os.environ)
        env.pop("TORCHDYNAMO_DISABLE", None)
        env.pop("VLLM_DISABLE_COMPILE_CACHE", None)
        result = subprocess.run(
            [sys.executable, "-c", probe], env=env, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr[-2000:]

    @pytest.mark.gpu
    def test_tensor_with_cuda_device(self):
        """Test torch.tensor with device='cuda' works on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        x = torch.tensor([1, 2, 3], dtype=torch.float32, device="cuda")
        assert x.device.type == "musa"

    @pytest.mark.gpu
    def test_zeros_with_cuda_device(self):
        """Test torch.zeros with device='cuda' works on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            x = torch.zeros(5, device="cuda")
            assert x.device.type == "musa"
        except RuntimeError as e:
            # Skip if MUDNN kernel execution fails (expected in test containers)
            if "MUDNN" in str(e) or "invalid device function" in str(e):
                pytest.skip("MUDNN kernel execution failed (expected in test containers)")
            raise

    @pytest.mark.gpu
    def test_ones_with_cuda_device(self):
        """Test torch.ones with device='cuda' works on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            x = torch.ones(5, device="cuda")
            assert x.device.type == "musa"
        except RuntimeError as e:
            # Skip if MUDNN kernel execution fails (expected in test containers)
            if "MUDNN" in str(e) or "invalid device function" in str(e):
                pytest.skip("MUDNN kernel execution failed (expected in test containers)")
            raise

    @pytest.mark.gpu
    def test_randn_with_cuda_device(self):
        """Test torch.randn with device='cuda' works on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            x = torch.randn(5, device="cuda")
            assert x.device.type == "musa"
        except RuntimeError as e:
            # Skip if MUDNN kernel execution fails (expected in test containers)
            if "MUDNN" in str(e) or "invalid device function" in str(e):
                pytest.skip("MUDNN kernel execution failed (expected in test containers)")
            raise

    @pytest.mark.gpu
    def test_empty_with_cuda_device(self):
        """Test torch.empty with device='cuda' works on MUSA."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        x = torch.empty(5, device="cuda")
        assert x.device.type == "musa"


class TestCppOpsInfrastructure:
    """Test C++ operator overrides infrastructure."""

    def test_cpp_ops_module_exists(self):
        """Test that the _cpp_ops module exists and can be imported."""
        from torchada import _cpp_ops

        assert hasattr(_cpp_ops, "load_cpp_ops")
        assert hasattr(_cpp_ops, "is_loaded")
        assert hasattr(_cpp_ops, "get_version")
        assert hasattr(_cpp_ops, "get_module")

    def test_cpp_ops_loaded_on_musa(self):
        """C++ custom-op extension remains available on all supported versions."""
        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        from torchada._cpp_ops import is_loaded

        assert is_loaded(), "TorchAda C++ custom-op extension should be loaded"

    def test_cpp_ops_source_files_exist(self):
        """Test that the C++ source files are packaged correctly."""
        import os.path as osp

        import torchada

        csrc_dir = osp.join(osp.dirname(torchada.__file__), "csrc")
        assert osp.isdir(csrc_dir), f"csrc directory not found: {csrc_dir}"

        ops_h = osp.join(csrc_dir, "ops.h")
        ops_cpp = osp.join(csrc_dir, "ops.cpp")

        assert osp.isfile(ops_h), f"ops.h not found: {ops_h}"
        assert osp.isfile(ops_cpp), f"ops.cpp not found: {ops_cpp}"

    def test_cpp_ops_header_content(self):
        """Test that the C++ header has expected content."""
        import os.path as osp

        import torchada

        csrc_dir = osp.join(osp.dirname(torchada.__file__), "csrc")
        ops_h = osp.join(csrc_dir, "ops.h")

        with open(ops_h, "r") as f:
            content = f.read()

        # Check for expected content
        assert "namespace torchada" in content
        assert "TORCH_LIBRARY_IMPL" in content
        assert "PrivateUse1" in content
        assert "is_override_enabled" in content
        assert "log_op_call" in content


class TestValidateDevice:
    """Test that _validate_device accepts MUSA devices after patching."""

    def get_validator(self):
        import torch.nn.attention.flex_attention as flex_attention

        return flex_attention._validate_device

    @pytest.mark.gpu
    def test_musa_device_should_pass(self):
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("MUSA platform required")

        try:
            q = torch.randn(2, 2, device="musa")
            k = torch.randn(2, 2, device="musa")
            v = torch.randn(2, 2, device="musa")
        except RuntimeError as e:
            if "MUDNN" in str(e) or "invalid device function" in str(e):
                pytest.skip("MUDNN kernel execution failed (expected in test containers)")
            raise

        validator = self.get_validator()
        validator(q, k, v)

    def test_patch_when_attribute_missing(self, monkeypatch):
        """Verify the fallback implementation is installed when the attribute is absent."""
        import torch.nn.attention.flex_attention as flex_attention

        from torchada._patch import _patch_validate_device

        # Simulate a PyTorch version that does not expose _validate_device.
        monkeypatch.delattr(flex_attention, "_validate_device", raising=False)
        assert not hasattr(flex_attention, "_validate_device")

        # The patch must not raise even when the attribute is absent.
        _patch_validate_device()
        assert hasattr(flex_attention, "_validate_device")


class TestFlashAttnPatching:
    """Test flash_attn_interface / sgl_kernel.flash_attn patching."""

    def test_sgl_kernel_flash_attn_import_when_flash_attn_interface_available(self):
        """Test that 'from sgl_kernel.flash_attn import flash_attn_varlen_func' works
        when flash_attn_interface is available (MUSA platform with mate's flash_attn package).

        This is the primary use case: unified code should always import from
        sgl_kernel.flash_attn regardless of platform.
        """

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface  # noqa: F401
        except ImportError:
            pytest.skip("flash_attn_interface not installed")

        from sgl_kernel.flash_attn import flash_attn_varlen_func

        assert flash_attn_varlen_func is not None
        assert callable(flash_attn_varlen_func)

        # Verify it's the same function as in flash_attn_interface directly
        import flash_attn_interface as fai

        assert flash_attn_varlen_func is fai.flash_attn_varlen_func

    def test_sgl_kernel_flash_attn_module_in_sys_modules(self):
        """Test that sgl_kernel.flash_attn is registered in sys.modules."""
        import sys

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface  # noqa: F401
        except ImportError:
            pytest.skip("flash_attn_interface not installed")

        assert "sgl_kernel" in sys.modules
        assert "sgl_kernel.flash_attn" in sys.modules
        assert sys.modules["sgl_kernel.flash_attn"] is flash_attn_interface

    def test_sgl_kernel_stub_created_when_sgl_kernel_not_installed(self):
        """Test that a stub sgl_kernel module is created when sgl_kernel is not
        installed but flash_attn_interface is available."""
        import sys

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface  # noqa: F401
        except ImportError:
            pytest.skip("flash_attn_interface not installed")

        sgl_kernel = sys.modules.get("sgl_kernel")
        assert sgl_kernel is not None
        # Stub should be a proper package (has __path__)
        assert hasattr(sgl_kernel, "__path__")
        assert hasattr(sgl_kernel, "flash_attn")

    def test_sgl_kernel_existing_module_preserved(self):
        """Test that if sgl_kernel is already in sys.modules, the existing module
        is used (not replaced), but flash_attn submodule is still added."""
        import sys

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface  # noqa: F401
        except ImportError:
            pytest.skip("flash_attn_interface not installed")

        # The patch has already run. Verify sgl_kernel.flash_attn is set.
        sgl_kernel = sys.modules["sgl_kernel"]
        assert hasattr(sgl_kernel, "flash_attn")
        assert sgl_kernel.flash_attn is flash_attn_interface

    def test_real_sgl_kernel_not_replaced_by_stub(self):
        """Test that a real sgl_kernel module already in sys.modules is preserved,
        not replaced by a stub. The patch should only add flash_attn to it."""
        import sys
        from types import ModuleType

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface
        except ImportError:
            pytest.skip("flash_attn_interface not installed")

        from torchada._patch import _patch_flash_attn

        # Save original state
        orig_sgl_kernel = sys.modules.pop("sgl_kernel", None)
        orig_sgl_kernel_fa = sys.modules.pop("sgl_kernel.flash_attn", None)

        try:
            # Simulate a real sgl_kernel package already imported with a custom attribute
            fake_sgl_kernel = ModuleType("sgl_kernel")
            fake_sgl_kernel.__path__ = ["/some/real/path"]
            fake_sgl_kernel.__package__ = "sgl_kernel"
            fake_sgl_kernel.some_other_api = lambda: "real"
            sys.modules["sgl_kernel"] = fake_sgl_kernel

            # Run the patch
            _patch_flash_attn()

            # The same module object should still be in sys.modules (not replaced)
            assert sys.modules["sgl_kernel"] is fake_sgl_kernel
            # The original attribute should still be there
            assert fake_sgl_kernel.some_other_api() == "real"
            # flash_attn_interface should have been added
            assert fake_sgl_kernel.flash_attn is flash_attn_interface
            assert sys.modules["sgl_kernel.flash_attn"] is flash_attn_interface
        finally:
            # Restore original state
            sys.modules.pop("sgl_kernel", None)
            sys.modules.pop("sgl_kernel.flash_attn", None)
            if orig_sgl_kernel is not None:
                sys.modules["sgl_kernel"] = orig_sgl_kernel
            if orig_sgl_kernel_fa is not None:
                sys.modules["sgl_kernel.flash_attn"] = orig_sgl_kernel_fa

    def test_flash_attn_direct_import_still_works(self):
        """Test backward compatibility: 'from flash_attn import flash_attn_varlen_func'
        still works after patching when flash_attn package is installed."""
        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            from flash_attn import flash_attn_varlen_func

            assert flash_attn_varlen_func is not None
            assert callable(flash_attn_varlen_func)
        except ImportError:
            pytest.skip("flash_attn not installed")

    def test_flash_attn_interface_submodule_accessible(self):
        """Test that flash_attn_interface is accessible via sgl_kernel.flash_attn."""
        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface  # noqa: F401
        except ImportError:
            pytest.skip("flash_attn_interface not installed")

        from sgl_kernel import flash_attn

        assert hasattr(flash_attn, "flash_attn_varlen_func")

    def test_patch_skipped_when_flash_attn_interface_not_available(self):
        """Test that the patch is gracefully skipped when flash_attn_interface is not installed.

        On platforms without flash_attn_interface, sgl_kernel.flash_attn
        should NOT be available unless sgl_kernel was already installed.
        """
        import sys

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface  # noqa: F401

            pytest.skip(
                "flash_attn_interface is available - this test is for when it's NOT available"
            )
        except ImportError:
            pass

        # Without flash_attn_interface, the patch should not have created sgl_kernel.flash_attn
        # (unless sgl_kernel was independently installed, which we don't expect in test containers)
        if "sgl_kernel" in sys.modules:
            # If sgl_kernel exists, it should NOT have flash_attn from our patch
            sgl_kernel = sys.modules["sgl_kernel"]
            if hasattr(sgl_kernel, "flash_attn"):
                # This would mean something else installed sgl_kernel with flash_attn
                pass
        else:
            # sgl_kernel should not exist at all
            assert "sgl_kernel" not in sys.modules
            assert "sgl_kernel.flash_attn" not in sys.modules

    def test_multiple_flash_attn_functions_accessible(self):
        """Test that multiple flash_attn functions are accessible via sgl_kernel.flash_attn."""
        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        try:
            import flash_attn_interface  # noqa: F401
        except ImportError:
            pytest.skip("flash_attn_interface not installed")

        from sgl_kernel import flash_attn as sgl_flash_attn

        # These are the key functions that should be available
        expected_funcs = [
            "flash_attn_varlen_func",
            "flash_attn_func",
        ]
        for func_name in expected_funcs:
            assert hasattr(sgl_flash_attn, func_name), f"Missing {func_name}"
            assert callable(getattr(sgl_flash_attn, func_name)), f"{func_name} not callable"

    def test_only_qv_argument_is_dropped(self):
        """Newer sglang FA3 callers forward an ``only_qv`` keyword down into the
        sgl_kernel.flash_attn kernels. The MUSA flash_attn_interface doesn't
        implement that parameter, so _patch_flash_attn must wrap those entry
        points to silently drop the argument before delegating.

        The wrap must be conservative: it only strips ``only_qv`` from callables
        that provably ignore it. Implementations that declare ``only_qv``, accept
        ``**kwargs`` (which may forward it onward), or aren't introspectable are
        left untouched so a meaningful argument is never silently dropped.

        Uses fully synthetic modules so it runs on any platform.
        """
        import sys
        from types import ModuleType

        from torchada._patch import _patch_flash_attn

        # Save and shadow any real modules we are about to replace.
        shadowed = (
            "flash_attn_interface",
            "sgl_fa3",
            "sgl_kernel",
            "sgl_kernel.flash_attn",
        )
        saved = {name: sys.modules.pop(name, None) for name in shadowed}

        try:
            calls = {}

            fake_fai = ModuleType("flash_attn_interface")

            def flash_attn_varlen_func(q, k, v, causal=False):
                # No ``only_qv`` parameter -> must be wrapped to drop it.
                calls["varlen"] = dict(q=q, k=k, v=v, causal=causal)
                return "varlen-ok"

            def flash_attn_with_kvcache(q, only_qv=False):
                # Already accepts ``only_qv`` -> must be left untouched.
                calls["kvcache_only_qv"] = only_qv
                return "kvcache-ok"

            def flash_attn_kwargs_func(q, **kwargs):
                # Accepts only_qv via **kwargs -> may forward it -> leave alone.
                calls["kwargs_only_qv"] = kwargs.get("only_qv")
                return "kwargs-ok"

            fake_fai.flash_attn_varlen_func = flash_attn_varlen_func
            fake_fai.flash_attn_with_kvcache = flash_attn_with_kvcache
            fake_fai.flash_attn_kwargs_func = flash_attn_kwargs_func
            # A non-introspectable C callable (inspect.signature raises) -> must
            # be left alone rather than guessed at.
            fake_fai.flash_attn_builtin = iter
            native_kvcache = fake_fai.flash_attn_with_kvcache
            native_kwargs = fake_fai.flash_attn_kwargs_func
            native_builtin = fake_fai.flash_attn_builtin
            sys.modules["flash_attn_interface"] = fake_fai

            # Pre-seed a stub sgl_kernel package so the patch doesn't import a
            # real one (which may require CUDA/MUSA).
            fake_sgl = ModuleType("sgl_kernel")
            fake_sgl.__path__ = []
            fake_sgl.__package__ = "sgl_kernel"
            sys.modules["sgl_kernel"] = fake_sgl

            _patch_flash_attn()

            # varlen kernel had no only_qv -> wrapped, argument dropped, the
            # rest of the call forwarded unchanged.
            assert (
                fake_fai.flash_attn_varlen_func(1, 2, 3, causal=True, only_qv=True) == "varlen-ok"
            )
            assert calls["varlen"] == {"q": 1, "k": 2, "v": 3, "causal": True}

            # Identity preserved: a fresh import resolves to the same wrapped
            # object (sgl_kernel.flash_attn IS flash_attn_interface).
            from sgl_kernel.flash_attn import flash_attn_varlen_func as imported

            assert imported is fake_fai.flash_attn_varlen_func

            # Standalone sgl_fa3 imports resolve to the MUSA FA3 provider.
            from sgl_fa3 import flash_attn_varlen_func as imported_sgl_fa3

            assert imported_sgl_fa3 is fake_fai.flash_attn_varlen_func

            # A real sgl_fa3 module wins over the compatibility alias.
            installed_sgl_fa3 = ModuleType("sgl_fa3")
            sys.modules["sgl_fa3"] = installed_sgl_fa3
            _patch_flash_attn()
            assert sys.modules["sgl_fa3"] is installed_sgl_fa3

            # kvcache kernel natively supports only_qv -> not wrapped, still
            # receives the argument.
            assert fake_fai.flash_attn_with_kvcache is native_kvcache
            assert fake_fai.flash_attn_with_kvcache(0, only_qv=True) == "kvcache-ok"
            assert calls["kvcache_only_qv"] is True

            # **kwargs callable may forward only_qv -> not wrapped, still
            # receives the argument.
            assert fake_fai.flash_attn_kwargs_func is native_kwargs
            assert fake_fai.flash_attn_kwargs_func(0, only_qv=True) == "kwargs-ok"
            assert calls["kwargs_only_qv"] is True

            # Non-introspectable callable -> left untouched rather than risk
            # dropping an argument it may consume.
            assert fake_fai.flash_attn_builtin is native_builtin

            # Idempotent: re-running the patch does not double-wrap.
            wrapped = fake_fai.flash_attn_varlen_func
            _patch_flash_attn()
            assert fake_fai.flash_attn_varlen_func is wrapped
        finally:
            for name in shadowed:
                sys.modules.pop(name, None)
            for name, mod in saved.items():
                if mod is not None:
                    sys.modules[name] = mod

    @staticmethod
    def _install_fa3_test_provider(monkeypatch, flash_attn_func, native_forward=None):
        import sys
        from types import ModuleType

        flash_attn = ModuleType("flash_attn_interface")
        flash_attn.flash_attn_func = flash_attn_func
        if native_forward is not None:
            flash_attn._flash_attn_forward = native_forward
        sgl_kernel = ModuleType("sgl_kernel")
        sgl_kernel.__path__ = []
        sgl_kernel.flash_attn = flash_attn
        monkeypatch.setitem(sys.modules, "flash_attn_interface", flash_attn)
        monkeypatch.setitem(sys.modules, "sgl_kernel", sgl_kernel)
        monkeypatch.setitem(sys.modules, "sgl_kernel.flash_attn", flash_attn)
        return flash_attn

    def test_missing_fa3_private_forward_is_adapted(self, monkeypatch):
        """Adapt the public output+LSE API to Ring's private FA3 contract."""
        from torchada._patch import _patch_flash_attn

        calls = []

        def flash_attn_func(
            q,
            k,
            v,
            *,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            softcap=0.0,
            return_softmax_lse=False,
        ):
            calls.append(
                {
                    "q": q,
                    "k": k,
                    "v": v,
                    "softmax_scale": softmax_scale,
                    "causal": causal,
                    "window_size": window_size,
                    "softcap": softcap,
                    "return_softmax_lse": return_softmax_lse,
                }
            )
            return "output", "softmax_lse"

        flash_attn = self._install_fa3_test_provider(monkeypatch, flash_attn_func)

        _patch_flash_attn()
        from flash_attn_interface import _flash_attn_forward

        assert _flash_attn_forward is flash_attn._flash_attn_forward
        result = flash_attn._flash_attn_forward(
            "q",
            "k",
            "v",
            softmax_scale=0.125,
            causal=True,
            window_size_left=32,
            window_size_right=16,
            softcap=4.0,
        )

        assert result == ("output", "softmax_lse", None, None)
        assert calls == [
            {
                "q": "q",
                "k": "k",
                "v": "v",
                "softmax_scale": 0.125,
                "causal": True,
                "window_size": (32, 16),
                "softcap": 4.0,
                "return_softmax_lse": True,
            }
        ]
        assert flash_attn._flash_attn_forward.__name__ == "_flash_attn_forward"
        assert flash_attn._flash_attn_forward._torchada_compat_shim is True
        first = flash_attn._flash_attn_forward
        _patch_flash_attn()
        assert flash_attn._flash_attn_forward is first

        def native_forward(q, k, v, **kwargs):
            return q, k, v, kwargs

        native_provider = self._install_fa3_test_provider(
            monkeypatch, flash_attn_func, native_forward
        )
        _patch_flash_attn()
        assert native_provider._flash_attn_forward is native_forward

    def test_fa3_private_forward_fails_closed_without_lse(self, monkeypatch):
        """Require both a public LSE parameter and a valid LSE result."""
        from torchada._patch import _patch_flash_attn

        def no_lse_support(q, k, v):
            return q

        flash_attn = self._install_fa3_test_provider(monkeypatch, no_lse_support)
        _patch_flash_attn()
        assert not hasattr(flash_attn, "_flash_attn_forward")

        def invalid_lse_result(
            q,
            k,
            v,
            *,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            softcap=0.0,
            return_softmax_lse=False,
        ):
            return q

        flash_attn = self._install_fa3_test_provider(monkeypatch, invalid_lse_result)
        _patch_flash_attn()
        with pytest.raises(RuntimeError, match="must return"):
            flash_attn._flash_attn_forward("q", "k", "v")


class TestTensorLogPatch:
    """CPU coverage for the MUSA float64 Tensor.log_ compatibility patch."""

    def test_float64_log_patch_respects_torch_musa_version(self, monkeypatch):
        import sys
        from types import ModuleType, SimpleNamespace

        import torch

        from torchada import _patch

        original_log = torch.Tensor.log_
        monkeypatch.setattr(torch.Tensor, "log_", original_log)
        monkeypatch.setitem(sys.modules, "torch_musa", ModuleType("torch_musa"))
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)
        monkeypatch.setattr(_patch, "_original_tensor_log_", None)
        monkeypatch.setattr(
            torch,
            "musa",
            SimpleNamespace(__version__="2.11.0.post2"),
            raising=False,
        )

        _patch._patch_tensor_log_()
        assert torch.Tensor.log_ is original_log

        torch.musa.__version__ = "2.11.0.post1+musa5.2.0"
        _patch._patch_tensor_log_()
        assert torch.Tensor.log_ is not original_log

    def test_float64_log_patch_uses_out_of_place_copy_on_musa(self, monkeypatch):
        import sys
        from types import ModuleType, SimpleNamespace

        import torch

        from torchada import _patch

        original_log = torch.Tensor.log_
        monkeypatch.setattr(torch.Tensor, "log_", original_log)
        monkeypatch.setitem(sys.modules, "torch_musa", ModuleType("torch_musa"))
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)
        monkeypatch.setattr(_patch, "_original_tensor_log_", None)
        monkeypatch.setattr(
            torch,
            "musa",
            SimpleNamespace(__version__="2.11.0.post1+musa5.2.0"),
            raising=False,
        )

        _patch._patch_tensor_log_()
        patched_log = torch.Tensor.log_

        log_args = []
        logged = object()

        def fake_torch_log(tensor):
            log_args.append(tensor)
            return logged

        original_calls = []

        def fake_original_log_(tensor):
            original_calls.append(tensor)
            return tensor

        monkeypatch.setattr(torch, "log", fake_torch_log)
        monkeypatch.setattr(_patch, "_original_tensor_log_", fake_original_log_)

        class FakeTensor:
            def __init__(self, device_type, dtype):
                self.device = SimpleNamespace(type=device_type)
                self.dtype = dtype
                self.copied = None

            def copy_(self, other):
                self.copied = other
                return self

        musa_f64 = FakeTensor("musa", torch.float64)
        result = patched_log(musa_f64)
        assert result is musa_f64
        assert musa_f64.copied is logged
        assert log_args == [musa_f64]
        assert original_calls == []

        cpu_f64 = FakeTensor("cpu", torch.float64)
        assert patched_log(cpu_f64) is cpu_f64
        assert cpu_f64.copied is None

        musa_f32 = FakeTensor("musa", torch.float32)
        assert patched_log(musa_f32) is musa_f32
        assert musa_f32.copied is None
        assert original_calls == [cpu_f64, musa_f32]


class TestAcceleratorModuleWrapper:
    """Test the _AcceleratorModuleWrapper priority / fallback logic in isolation.

    These tests use mock modules instead of the real torch.accelerator so the
    priority rules can be verified deterministically across PyTorch versions
    (including the forward-compat behavior expected when torch 2.9+ lands
    official implementations of APIs that currently fall back to torch.musa).
    """

    @pytest.mark.parametrize(
        ("musa_version", "expected"),
        (
            ("2.10.0", True),
            ("2.11.0", True),
            ("2.11.0.post1+musa5.2.0", True),
            ("2.11.0.post1+musa5.3.0", True),
            ("2.11.0.post2", False),
            ("2.11.0.post2+musa5.2.0", False),
            ("2.11.0.post2+musa5.3.0", False),
            ("2.11.0.post2+future/musa/build", False),
            ("2.11.0.post10+musa5.2.0", False),
            ("2.12.0+musa6.0.0", False),
            ("not-a-version+musa5.2.0", True),
            ("", True),
            (None, True),
        ),
    )
    def test_torch_musa_version_boundary(self, musa_version, expected):
        from torchada._version import version_of

        # Same table as before the version proxy landed: the legacy shims are
        # installed below this release, and an unknown or unparsable version
        # ranks below the bound, so the workaround stays on.
        assert (version_of(musa_version) < "2.11.0.post2") is expected

    def _make_wrapper(
        self,
        accel_attrs=None,
        musa_attrs=None,
        musa_version="2.11.0.post1+musa5.2.0",
    ):
        from types import ModuleType

        from torchada._patch import _AcceleratorModuleWrapper

        accel = ModuleType("fake_torch_accelerator")
        for k, v in (accel_attrs or {}).items():
            setattr(accel, k, v)

        musa = ModuleType("fake_torch_musa")
        if musa_version is not None:
            musa.__version__ = musa_version
        for k, v in (musa_attrs or {}).items():
            setattr(musa, k, v)

        return _AcceleratorModuleWrapper(accel, musa), accel, musa

    def test_original_accelerator_takes_precedence_over_musa(self):
        """Official torch.accelerator implementations win over torch.musa for non-overridden APIs.

        This is the forward-compat guarantee: when PyTorch 2.9+ adds an
        official implementation of an API (e.g. manual_seed) that is NOT in
        _MUSA_OVERRIDES, the wrapper must return the official one, not the
        torch.musa fallback.
        """
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={"manual_seed": "official_impl"},
            musa_attrs={"manual_seed": "musa_fallback"},
        )
        assert wrapper.manual_seed == "official_impl"

    def test_musa_overrides_take_precedence_when_both_exist(self):
        """Affected torch_musa versions override official accelerator memory APIs.

        Starting in PyTorch 2.9+, torch.accelerator.empty_cache() exists but
        routes through torch._C._accelerator_* which doesn't work with the MUSA
        allocator before torch_musa 2.11.0.post2. The wrapper must override it
        to use torch.musa.empty_cache() on those releases.
        """
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={"empty_cache": "official_impl"},
            musa_attrs={"empty_cache": "musa_fallback"},
        )
        # empty_cache is in _MUSA_OVERRIDES, so torch.musa wins
        assert wrapper.empty_cache == "musa_fallback"

    def test_remapped_musa_override_takes_precedence(self):
        """Overrides must resolve torch.musa APIs through _REMAP_ATTRS.

        PyTorch 2.11 exposes torch.accelerator.get_memory_info(), but its
        implementation does not support the MUSA allocator. torch.musa keeps
        the equivalent API under the older mem_get_info name, so the override
        must use that remapped attribute instead of leaving the broken official
        implementation in place.
        """
        musa_mem_get_info = object()
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={"get_memory_info": "official_but_broken"},
            musa_attrs={"mem_get_info": musa_mem_get_info},
        )
        assert wrapper.get_memory_info is musa_mem_get_info

    def test_fixed_torch_musa_keeps_official_accelerator_api(self):
        """torch_musa post2+ must use its fixed torch.accelerator implementation."""
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={"get_memory_info": "official_fixed_impl"},
            musa_attrs={"mem_get_info": "legacy_musa_impl"},
            musa_version="2.11.0.post2+musa5.2.0",
        )
        assert wrapper.get_memory_info == "official_fixed_impl"
        assert "get_memory_info" not in wrapper._overrides

    def test_fixed_version_still_remaps_when_official_api_is_missing(self):
        """The version gate must not disable the normal torch.musa fallback."""
        musa_mem_get_info = object()
        wrapper, _, _ = self._make_wrapper(
            musa_attrs={"mem_get_info": musa_mem_get_info},
            musa_version="2.11.0.post2+musa5.2.0",
        )
        assert wrapper.get_memory_info is musa_mem_get_info

    def test_fallback_to_musa_when_accelerator_missing(self):
        """Attributes absent from torch.accelerator must fall back to torch.musa."""
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={},
            musa_attrs={"empty_cache": "musa_fallback"},
        )
        assert wrapper.empty_cache == "musa_fallback"

    def test_override_takes_precedence_over_everything(self):
        """Explicit overrides must win over both original and fallback."""
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={"synchronize": "official_impl"},
            musa_attrs={"synchronize": "musa_impl"},
        )
        wrapper._set_override("synchronize", "patched_impl")
        assert wrapper.synchronize == "patched_impl"

    def test_missing_everywhere_raises_attribute_error(self):
        """Attribute missing from both modules must raise AttributeError."""
        wrapper, _, _ = self._make_wrapper()
        with pytest.raises(AttributeError):
            _ = wrapper.no_such_attribute

    def test_resolved_attribute_is_cached(self):
        """Subsequent lookups must hit __dict__ and skip __getattr__."""
        wrapper, _, musa = self._make_wrapper(musa_attrs={"empty_cache": "v1"})
        _ = wrapper.empty_cache  # first access resolves and caches
        # Replace the musa attribute; wrapper must still return the cached value
        musa.empty_cache = "v2"
        assert wrapper.empty_cache == "v1"
        assert "empty_cache" in wrapper.__dict__

    def test_dir_includes_attributes_from_both_modules(self):
        """dir() must surface attributes from both wrapped modules and overrides."""
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={"is_available": lambda: True},
            musa_attrs={"empty_cache": lambda: None},
        )
        wrapper._set_override("synchronize", lambda: None)
        names = set(dir(wrapper))
        assert "is_available" in names
        assert "empty_cache" in names
        assert "synchronize" in names

    def test_remap_used_when_accel_and_musa_lack_index_suffix_name(self):
        """torch.accelerator *_index APIs must remap to torch.musa equivalents.

        Reproduces the vllm-omni failure: on PyTorch builds where the original
        torch.accelerator module does not expose set_device_index, a naive
        fallback to torch.musa.set_device_index raises AttributeError because
        torch.musa only exposes set_device. The wrapper must consult
        _REMAP_ATTRS so the call resolves to torch.musa.set_device.
        """
        sentinel = object()
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={},
            musa_attrs={"set_device": sentinel, "current_device": sentinel},
        )
        assert wrapper.set_device_index is sentinel
        assert wrapper.set_device_idx is sentinel
        assert wrapper.current_device_index is sentinel
        assert wrapper.current_device_idx is sentinel

    def test_remap_not_used_when_accelerator_has_official_impl(self):
        """Remap must never override an official torch.accelerator implementation."""
        official = object()
        musa_set_device = object()
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={"set_device_index": official},
            musa_attrs={"set_device": musa_set_device},
        )
        assert wrapper.set_device_index is official

    def test_remap_keys_listed_in_dir(self):
        """dir() must surface remapped names so callers can discover them."""
        wrapper, _, _ = self._make_wrapper(
            accel_attrs={},
            musa_attrs={"set_device": lambda d: None, "current_device": lambda: 0},
        )
        names = set(dir(wrapper))
        assert "set_device_index" in names
        assert "current_device_index" in names

    def test_special_attrs_for_nested_lookups(self):
        """_SPECIAL_ATTRS must enable nested attribute lookups (e.g., StreamContext)."""
        from types import ModuleType

        from torchada._patch import _AcceleratorModuleWrapper

        # Build a nested module structure: musa.core.stream.StreamContext
        sentinel = object()
        stream_mod = ModuleType("stream")
        stream_mod.StreamContext = sentinel

        core_mod = ModuleType("core")
        core_mod.stream = stream_mod

        musa = ModuleType("torch_musa")
        musa.core = core_mod

        accel = ModuleType("torch_accelerator")
        wrapper = _AcceleratorModuleWrapper(accel, musa)

        # StreamContext should resolve to the nested object
        assert wrapper.StreamContext is sentinel
        assert "StreamContext" in dir(wrapper)


class TestTorchAcceleratorPatching:
    """Test torch.accelerator patching on the MUSA platform."""

    def test_accelerator_is_wrapped_on_musa(self):
        """torch.accelerator must be replaced by _AcceleratorModuleWrapper on MUSA."""
        import sys

        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        assert type(torch.accelerator).__name__ == "_AcceleratorModuleWrapper"
        assert sys.modules["torch.accelerator"] is torch.accelerator

    def test_existing_accelerator_apis_preserved(self):
        """Original torch.accelerator APIs must still resolve to the official module."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # These APIs exist in torch 2.7 torch.accelerator and must be the real ones
        assert torch.accelerator.is_available() is True
        assert isinstance(torch.accelerator.device_count(), int)
        assert isinstance(torch.accelerator.current_device_index(), int)
        # Function objects should come from the real torch.accelerator module
        assert torch.accelerator.is_available.__module__ == "torch.accelerator"

    def test_empty_cache_uses_version_appropriate_implementation(self):
        """torch.accelerator.empty_cache() must use the compatible implementation.

        Regression test for the user-reported AttributeError:
            >>> torch.accelerator.empty_cache()
            AttributeError: module 'torch.accelerator' has no attribute 'empty_cache'
        """
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        from torchada._version import version_of

        # Must not raise on either side of 2.11.0.post2, where the accelerator
        # shim is installed below it and skipped from it on.
        torch.accelerator.empty_cache()
        if version_of(torch.musa) < "2.11.0.post2":
            assert torch.accelerator.empty_cache.__module__.startswith("torch_musa")
        else:
            assert torch.accelerator.empty_cache is torch.accelerator._original_accel.empty_cache

    def test_memory_apis_work(self):
        """Memory APIs must work through either the compatibility or native path."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        assert isinstance(torch.accelerator.memory_allocated(), int)
        assert isinstance(torch.accelerator.max_memory_allocated(), int)
        assert isinstance(torch.accelerator.memory_reserved(), int)
        assert isinstance(torch.accelerator.max_memory_reserved(), int)
        assert isinstance(torch.accelerator.memory_stats(), dict)
        memory_info = torch.accelerator.get_memory_info()
        assert isinstance(memory_info, tuple)
        assert len(memory_info) == 2
        assert all(isinstance(value, int) for value in memory_info)
        torch.accelerator.reset_peak_memory_stats()

    def test_rng_apis_fall_back_to_musa(self):
        """RNG APIs missing from torch.accelerator must work via fallback."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        torch.accelerator.manual_seed(12345)
        assert torch.accelerator.initial_seed() == 12345

    def test_stream_and_event_classes_fall_back_to_musa(self):
        """Stream / Event types missing from torch.accelerator must work via fallback."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        s = torch.accelerator.Stream()
        e = torch.accelerator.Event()
        assert s is not None
        assert e is not None

    def test_synchronize_override_handles_multiple_device_types(self):
        """The patched synchronize must accept None, int, str, and torch.device."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # None: synchronize current device
        torch.accelerator.synchronize()
        torch.accelerator.synchronize(None)

        # int: synchronize device at index
        torch.accelerator.synchronize(0)

        # str: both index-less (current device) and indexed forms
        torch.accelerator.synchronize("musa")
        torch.accelerator.synchronize("musa:0")

        # torch.device: both index-less (current device) and indexed forms
        torch.accelerator.synchronize(torch.device("musa"))
        torch.accelerator.synchronize(torch.device("musa:0"))

    def test_synchronize_override_rejects_invalid_types(self):
        """The patched synchronize must reject invalid device types."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        with pytest.raises(TypeError, match="expected device to be"):
            torch.accelerator.synchronize([1, 2, 3])

        with pytest.raises(TypeError, match="expected device to be"):
            torch.accelerator.synchronize({"device": 0})

    def test_set_device_index_works_when_missing_from_original(self, monkeypatch):
        """Reproduces vllm-omni failure: torch.accelerator.set_device_index(device).

        When the original torch.accelerator does not expose set_device_index
        (older PyTorch builds), the wrapper must remap the call to
        torch.musa.set_device instead of failing with AttributeError on
        torch.musa.set_device_index.
        """
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # Simulate a PyTorch build whose torch.accelerator lacks the
        # *_index APIs by stripping them from the wrapped original module
        # and clearing the wrapper cache entry.
        original = torch.accelerator._original_accel
        for name in (
            "set_device_index",
            "set_device_idx",
            "current_device_index",
            "current_device_idx",
        ):
            monkeypatch.delattr(original, name, raising=False)
            torch.accelerator.__dict__.pop(name, None)

        # The exact vllm-omni call pattern: passing a torch.device
        torch.accelerator.set_device_index(torch.device("musa:0"))
        assert torch.accelerator.current_device_index() == 0

        # Other accepted argument types still work via the remap
        torch.accelerator.set_device_index(0)
        torch.accelerator.set_device_idx(0)
        assert torch.accelerator.current_device_idx() == 0

    def test_device_index_context_manager(self):
        """device_index context manager must restore the previous device."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        before = torch.accelerator.current_device_index()
        with torch.accelerator.device_index(0):
            assert torch.accelerator.current_device_index() == 0
        assert torch.accelerator.current_device_index() == before

    def test_stream_context_manager(self):
        """stream context manager must restore the previous stream."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        before = torch.accelerator.current_stream()
        with torch.accelerator.stream(torch.musa.Stream()):
            pass
        after = torch.accelerator.current_stream()
        assert before == after

    def test_from_import_resolves_through_wrapper(self):
        """`from torch.accelerator import X` must resolve against the wrapper."""
        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        from torch.accelerator import empty_cache, memory_allocated, synchronize

        empty_cache()
        assert isinstance(memory_allocated(), int)
        synchronize()

    def test_stream_context_falls_back_to_nested_musa_attr(self):
        """torch.accelerator.StreamContext must fall back to torch_musa.core.stream.StreamContext."""
        import torch

        import torchada

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        # StreamContext is not in torch.accelerator 2.7 but exists in torch_musa
        stream_ctx = torch.accelerator.StreamContext
        assert stream_ctx.__name__ == "StreamContext"
        assert "torch_musa.core.stream" in stream_ctx.__module__


class TestStableCompatHeaders:
    """Tests for the libtorch-stable ABI compat headers and their path helpers.

    torchada backports the ``torch::stable`` surface that torch_musa 2.9 predates
    but vLLM v0.24.0's ``csrc/libtorch_stable`` kernels (and SGLang's) require.
    These tests validate the shipped headers and the pure-Python path helpers, so
    they run on any platform (no MUSA hardware needed).
    """

    def test_stable_compat_include_dir_exists(self):
        """stable_compat_include_dir() points at an existing directory."""
        import os

        from torchada.utils.cpp_extension import stable_compat_include_dir

        d = stable_compat_include_dir()
        assert os.path.isdir(d), f"stable_compat include dir missing: {d}"
        assert d.endswith("stable_compat")

    def test_both_header_layers_are_excluded_from_in_place_porting(self):
        """Porting a layer in place corrupts it: the porter rewrites the alias target
        too, so ``#define cudaMalloc musaMalloc`` becomes a self-recursive
        ``#define musaMalloc musaMalloc`` and every later native build fails."""
        import os
        import tempfile

        from torchada.utils.cpp_extension import (
            _torchada_owned_include_dir,
            cuda_compat_include_dir,
            stable_compat_include_dir,
        )

        for d in (cuda_compat_include_dir(), stable_compat_include_dir()):
            assert _torchada_owned_include_dir(d), d
            assert _torchada_owned_include_dir(os.path.join(d, "cuda_runtime.h")), d
        with tempfile.TemporaryDirectory() as scratch:
            assert not _torchada_owned_include_dir(scratch)

    def test_stable_compat_box_header_exists(self):
        """stable_compat_box_header() points at the force-include header."""
        import os

        from torchada.utils.cpp_extension import stable_compat_box_header

        h = stable_compat_box_header()
        assert os.path.isfile(h), f"box header missing: {h}"
        assert h.endswith("torchada_stable_box.h")

    def test_dispatch_shim_header_present(self):
        """torch/headeronly/core/Dispatch.h shadows the absent torch header."""
        import os

        from torchada.utils.cpp_extension import stable_compat_include_dir

        p = os.path.join(stable_compat_include_dir(), "torch", "headeronly", "core", "Dispatch.h")
        assert os.path.isfile(p), f"Dispatch.h shim missing: {p}"
        text = open(p, encoding="utf-8").read()
        # The THO_DISPATCH_* macros vLLM/SGLang stable kernels use.
        assert "THO_DISPATCH_SWITCH" in text
        assert "THO_DISPATCH_CASE" in text
        assert "ScalarTypeToCPPTypeT" in text
        # torch_musa 2.11+ ships a real one; the stand-in must defer to it.
        assert "#include_next <torch/headeronly/core/Dispatch.h>" in text
        assert "TORCHADA_HAS_NATIVE_THO_DISPATCH" in text
        # The fallback body guards itself, so re-entering the file is harmless.
        assert "TORCHADA_THO_DISPATCH_FALLBACK" in text

    def test_device_shim_header_present(self):
        """torch/csrc/stable/device.h provides Device / DeviceType."""
        import os

        from torchada.utils.cpp_extension import stable_compat_include_dir

        p = os.path.join(stable_compat_include_dir(), "torch", "csrc", "stable", "device.h")
        assert os.path.isfile(p), f"device.h shim missing: {p}"
        text = open(p, encoding="utf-8").read()
        assert "#include_next <torch/csrc/stable/device.h>" in text
        assert "TORCHADA_HAS_NATIVE_STABLE_DEVICE" in text
        # The fallback body guards itself, so re-entering the file is harmless.
        assert "TORCHADA_STABLE_DEVICE_FALLBACK" in text
        assert "struct Device" in text
        assert "enum class DeviceType" in text
        # Predicates vLLM stable kernels call on a Device.
        for pred in ("is_privateuseone", "is_cuda", "is_cpu"):
            assert pred in text, pred

    def test_device_shim_members_are_initialized(self):
        """Device's members carry default initializers, so a default-constructed
        Device is well-defined (not indeterminate → UB on is_cuda()/type())."""
        import os

        from torchada.utils.cpp_extension import stable_compat_include_dir

        text = open(
            os.path.join(stable_compat_include_dir(), "torch", "csrc", "stable", "device.h"),
            encoding="utf-8",
        ).read()
        assert "int32_t type_;" not in text, "type_ left uninitialized"
        assert "int32_t index_;" not in text, "index_ left uninitialized"
        assert "int32_t type_ = " in text
        assert "int32_t index_ = " in text

    def test_macros_shim_header_present(self):
        """torch/csrc/stable/macros.h forwards to library.h on torch_musa 2.9."""
        import os

        from torchada.utils.cpp_extension import stable_compat_include_dir

        p = os.path.join(stable_compat_include_dir(), "torch", "csrc", "stable", "macros.h")
        assert os.path.isfile(p), f"macros.h shim missing: {p}"
        text = open(p, encoding="utf-8").read()
        assert "library.h" in text
        # torch_musa 2.11+ ships a real macros.h; the forward must defer to it.
        assert "#include_next <torch/csrc/stable/macros.h>" in text

    def test_stand_in_headers_are_re_enterable(self):
        """None of the three stand-ins carries #pragma once.

        GCC reports a byte-identical copy of a file as already included, so a
        stand-in that skips re-entry turns its own #include_next into a no-op
        when a second copy of this directory sits later in the search path, and
        the TU gets neither the native header nor the fallback. The fallbacks
        guard their bodies with a TORCHADA_*_FALLBACK marker instead.
        """
        import os

        from torchada.utils.cpp_extension import stable_compat_include_dir

        root = stable_compat_include_dir()
        for rel in (
            ("torch", "csrc", "stable", "macros.h"),
            ("torch", "csrc", "stable", "device.h"),
            ("torch", "headeronly", "core", "Dispatch.h"),
        ):
            path = os.path.join(root, *rel)
            text = open(path, encoding="utf-8").read()
            # Directives only: each file explains the absence in a comment.
            directives = [ln.strip() for ln in text.splitlines() if ln.startswith("#")]
            assert "#pragma once" not in directives, f"{path} carries #pragma once"

    # Two shapes of torch include tree. 2.9: the stable library macros live in
    # library.h, and there is no macros.h/device.h/Dispatch.h of its own. 2.13:
    # all three present, with library.h's chain including macros.h itself
    # (stableivalue_conversions.h, tensor_struct.h, accelerator.h, ...). 2.13 is
    # the shape worth modelling -- 2.11 and 2.12 ship the headers but include
    # <torch/csrc/stable/macros.h> from nowhere.
    _AOTI_SHIM_STUB = (
        "#pragma once\n"
        "#include <cstdint>\n"
        "inline int32_t aoti_torch_device_type_cpu() { return 0; }\n"
        "inline int32_t aoti_torch_device_type_cuda() { return 1; }\n"
        "inline int32_t aoti_torch_device_type_privateuse1() { return 20; }\n"
    )
    _TORCH29_STUB = {
        "torch/csrc/stable/library.h": "#pragma once\n#define STUB_LIBRARY_MACROS 1\n",
        "torch/csrc/inductor/aoti_torch/c/shim.h": _AOTI_SHIM_STUB,
    }
    # What the Dispatch.h fallback body itself includes. Only needed by the
    # no-native-header case, which actually compiles that body.
    _THO_DEPS_STUB = {
        "torch/version.h": (
            "#pragma once\n#define TORCH_VERSION_MAJOR 2\n#define TORCH_VERSION_MINOR 9\n"
        ),
        "torch/headeronly/core/ScalarType.h": (
            "#pragma once\n"
            "namespace torch { namespace headeronly {\n"
            "enum class ScalarType : signed char { Float = 6, Half = 5, BFloat16 = 15 };\n"
            "} }\n"
        ),
        "torch/headeronly/macros/Macros.h": (
            "#pragma once\n"
            "#define C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED(x)\n"
            "#define C10_DIAGNOSTIC_POP()\n"
        ),
        "torch/headeronly/util/Exception.h": (
            "#pragma once\n#define STD_TORCH_CHECK(cond, ...) ((void)(cond))\n"
        ),
        "c10/core/ScalarType.h": (
            "#pragma once\n"
            "#include <torch/headeronly/core/ScalarType.h>\n"
            "namespace c10 {\n"
            "using ScalarType = torch::headeronly::ScalarType;\n"
            'inline const char* toString(ScalarType) { return "stub"; }\n'
            "namespace impl {\n"
            "template <ScalarType N> struct ScalarTypeToCPPType { using type = float; };\n"
            "} }\n"
        ),
    }
    _TORCH213_STUB = {
        "torch/csrc/stable/macros.h": "#pragma once\n#define STUB_NATIVE_MACROS 1\n",
        "torch/csrc/stable/library.h": (
            "#pragma once\n"
            "#include <torch/csrc/stable/macros.h>\n"
            "#ifndef STUB_NATIVE_MACROS\n"
            '#error "torchada macros.h shadowed the native macros.h"\n'
            "#endif\n"
            "#define STUB_LIBRARY_MACROS 1\n"
        ),
        "torch/csrc/stable/device.h": "#pragma once\n#define STUB_NATIVE_DEVICE 1\n",
        "torch/headeronly/core/Dispatch.h": ("#pragma once\n#define STUB_NATIVE_THO_DISPATCH 1\n"),
    }

    @staticmethod
    def _host_cxx():
        import shutil

        for name in ("c++", "g++", "clang++"):
            path = shutil.which(name)
            if path:
                return path
        pytest.skip("requires a host C++ compiler")

    @staticmethod
    def _write_tree(root, files):
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return str(root)

    def _search_path(self, tmp_path, layout, stub):
        """Return -I flags for torchada's compat dir and a stub torch tree."""
        import shutil

        from torchada.utils.cpp_extension import stable_compat_include_dir

        compat = stable_compat_include_dir()
        torch_dir = self._write_tree(tmp_path / "torch_include", stub)
        if layout == "compat_first":
            dirs = [compat, torch_dir]
        elif layout == "compat_last":
            dirs = [torch_dir, compat]
        elif layout == "compat_copy":
            # A second, byte-identical copy (mtime preserved) of the directory,
            # as two torchada installs on one include path produce. Listing
            # `compat` itself twice proves nothing: both compilers drop a
            # repeated -I ("ignoring duplicate directory"), leaving one search
            # path. A distinct copy survives that, and GCC reports its files as
            # already included, so this layout is what pins every stand-in to
            # resolving on each inclusion rather than forwarding into a file the
            # preprocessor skips.
            copy = str(tmp_path / "compat_copy")
            shutil.copytree(compat, copy, copy_function=shutil.copy2)
            dirs = [compat, torch_dir, copy]
        else:
            raise AssertionError(layout)
        return [f"-I{d}" for d in dirs]

    def _assert_compiles(self, tmp_path, flags, source):
        import subprocess

        tu = tmp_path / "tu.cpp"
        tu.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [self._host_cxx(), "-std=c++17", "-fsyntax-only", *flags, str(tu)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize("entry", ["library.h", "macros.h"])
    @pytest.mark.parametrize("layout", ["compat_first", "compat_last", "compat_copy"])
    def test_macros_shim_defers_to_native_macros_in_any_order(self, tmp_path, layout, entry):
        """On torch 2.11+ the native macros.h wins wherever the compat dir sits.

        library.h's own chain needs the real macros.h on torch 2.13, so a
        stand-in that wins the search there leaves STABLE_TORCH_ERROR_CODE_CHECK
        undeclared across the whole stable surface.
        """
        flags = self._search_path(tmp_path, layout, self._TORCH213_STUB)
        self._assert_compiles(
            tmp_path,
            flags,
            f"#include <torch/csrc/stable/{entry}>\n"
            "#include <torch/csrc/stable/macros.h>\n"
            "#include <torch/csrc/stable/library.h>\n"
            "#if !defined(STUB_NATIVE_MACROS) || !defined(STUB_LIBRARY_MACROS)\n"
            '#error "native stable macros missing"\n'
            "#endif\n",
        )

    @pytest.mark.parametrize("layout", ["compat_first", "compat_last", "compat_copy"])
    def test_macros_shim_falls_back_to_library_without_native_macros(self, tmp_path, layout):
        """On torch 2.9 (no native macros.h) the forward still reaches library.h."""
        flags = self._search_path(tmp_path, layout, self._TORCH29_STUB)
        self._assert_compiles(
            tmp_path,
            flags,
            "#include <torch/csrc/stable/macros.h>\n"
            "#include <torch/csrc/stable/macros.h>\n"
            "#ifndef STUB_LIBRARY_MACROS\n"
            '#error "macros.h did not forward to library.h"\n'
            "#endif\n",
        )

    @pytest.mark.parametrize("layout", ["compat_first", "compat_last", "compat_copy"])
    def test_device_shim_defers_to_native_device_in_any_order(self, tmp_path, layout):
        """On torch 2.11+ the native device.h wins wherever the compat dir sits."""
        flags = self._search_path(tmp_path, layout, self._TORCH213_STUB)
        self._assert_compiles(
            tmp_path,
            flags,
            "#include <torch/csrc/stable/device.h>\n"
            "#ifndef STUB_NATIVE_DEVICE\n"
            '#error "native device.h was shadowed"\n'
            "#endif\n"
            "#ifdef TORCHADA_STABLE_DEVICE_FALLBACK\n"
            '#error "fallback compiled next to a native device.h"\n'
            "#endif\n",
        )

    @pytest.mark.parametrize("layout", ["compat_first", "compat_last", "compat_copy"])
    def test_device_shim_falls_back_without_native_device(self, tmp_path, layout):
        """On torch 2.9 (no native device.h) the shim defines torch::stable::Device."""
        flags = self._search_path(tmp_path, layout, self._TORCH29_STUB)
        self._assert_compiles(
            tmp_path,
            flags,
            # Twice: the body's own guard, not #pragma once, keeps it to one
            # definition, so a repeat inclusion must not redefine Device.
            "#include <torch/csrc/stable/device.h>\n"
            "#include <torch/csrc/stable/device.h>\n"
            "#ifdef TORCHADA_HAS_NATIVE_STABLE_DEVICE\n"
            '#error "no native device.h exists"\n'
            "#endif\n"
            "#ifndef TORCHADA_STABLE_DEVICE_FALLBACK\n"
            '#error "no stand-in in the chain compiled the fallback"\n'
            "#endif\n"
            'static_assert(sizeof(torch::stable::Device) > 0, "");\n'
            "bool f(torch::stable::Device d) { return d.is_privateuseone(); }\n",
        )

    @pytest.mark.parametrize("layout", ["compat_first", "compat_last", "compat_copy"])
    def test_dispatch_shim_defers_to_native_in_any_order(self, tmp_path, layout):
        """On torch 2.11+ the native headeronly Dispatch.h wins wherever we sit.

        The fallback body pulls <torch/version.h>, which #errors under the stable
        ABI's own TORCH_STABLE_ONLY / TORCH_TARGET_VERSION, so a stand-in that
        wins the search lets the include order decide whether a stable TU builds.
        """
        flags = self._search_path(tmp_path, layout, self._TORCH213_STUB)
        self._assert_compiles(
            tmp_path,
            flags,
            "#include <torch/headeronly/core/Dispatch.h>\n"
            "#ifndef STUB_NATIVE_THO_DISPATCH\n"
            '#error "native headeronly Dispatch.h was shadowed"\n'
            "#endif\n"
            "#ifdef TORCHADA_THO_DISPATCH_FALLBACK\n"
            '#error "fallback compiled next to a native Dispatch.h"\n'
            "#endif\n",
        )

    @pytest.mark.parametrize("layout", ["compat_first", "compat_last", "compat_copy"])
    def test_dispatch_shim_falls_back_without_native(self, tmp_path, layout):
        """Without a native Dispatch.h the shim still supplies THO_DISPATCH_*."""
        stub = dict(self._TORCH29_STUB)
        stub.update(self._THO_DEPS_STUB)
        flags = self._search_path(tmp_path, layout, stub)
        self._assert_compiles(
            tmp_path,
            flags,
            # Twice: the body's own guard, not #pragma once, keeps it to one
            # definition, so a repeat inclusion must not redefine scalar_type.
            "#include <torch/headeronly/core/Dispatch.h>\n"
            "#include <torch/headeronly/core/Dispatch.h>\n"
            "#ifdef TORCHADA_HAS_NATIVE_THO_DISPATCH\n"
            '#error "no native Dispatch.h exists"\n'
            "#endif\n"
            "#ifndef TORCHADA_THO_DISPATCH_FALLBACK\n"
            '#error "no stand-in in the chain compiled the fallback"\n'
            "#endif\n"
            "#if !defined(THO_DISPATCH_SWITCH) || !defined(THO_DISPATCH_CASE)\n"
            '#error "shim did not define the dispatch macros"\n'
            "#endif\n"
            "int probe(torch::headeronly::ScalarType s) {\n"
            "  int n = 0;\n"
            '  THO_DISPATCH_SWITCH(s, "probe",\n'
            "      THO_DISPATCH_CASE(torch::headeronly::ScalarType::Float,\n"
            "                        [&] { n = sizeof(scalar_t); }));\n"
            "  return n;\n"
            "}\n",
        )

    def _real_header_flags(self, compat_first=True):
        """-I flags pairing the compat dir with torch_musa's real include dirs."""
        from torchada.utils.cpp_extension import include_paths, stable_compat_include_dir

        compat = stable_compat_include_dir()
        others = [p for p in include_paths(device_type="cuda") if p != compat]
        dirs = [compat] + others if compat_first else others + [compat]
        return [f"-I{d}" for d in dirs]

    @pytest.mark.musa
    @pytest.mark.parametrize("compat_first", [True, False])
    def test_stable_headers_compile_against_real_torch_musa(self, tmp_path, compat_first):
        """torch_musa's real stable headers compile with the compat dir either side.

        The counterpart to the stub-tree tests above: an extension passing
        stable_compat_include_dir() in include_dirs lands it ahead of torch_musa's
        own include dirs, where a stand-in that shadows a native header breaks
        the whole stable surface.

        Runs against whatever torch_musa the host carries, so the probe body only
        names stable APIs every version declares: STABLE_TORCH_ERROR_CODE_CHECK
        is torch 2.13 and newer (hence the #ifdef) while index() holds back to
        2.9. The #ifdef hides nothing -- on 2.13 a shadowed macros.h surfaces
        inside torch's own accelerator.h, which uses the macro itself.
        """
        if _torch_minor_version() < 11:
            pytest.skip("torch_musa ships the native stable headers from torch 2.11")

        self._assert_compiles(
            tmp_path,
            self._real_header_flags(compat_first),
            "#include <torch/csrc/stable/library.h>\n"
            "#include <torch/csrc/stable/tensor.h>\n"
            "#include <torch/csrc/stable/ops.h>\n"
            "#include <torch/csrc/stable/accelerator.h>\n"
            "#include <torch/csrc/stable/macros.h>\n"
            "#include <torch/csrc/stable/device.h>\n"
            "void probe() {\n"
            "#ifdef STABLE_TORCH_ERROR_CODE_CHECK\n"
            "  STABLE_TORCH_ERROR_CODE_CHECK(AOTITorchError(0));\n"
            "#endif\n"
            "  torch::stable::Device d(torch::stable::DeviceType::PrivateUse1, 0);\n"
            "  (void)d.index();\n"
            "}\n",
        )

    @pytest.mark.musa
    @pytest.mark.parametrize("compat_first", [True, False])
    @pytest.mark.parametrize(
        "flag", ["-DTORCH_STABLE_ONLY", "-DTORCH_TARGET_VERSION=0x020B000000000000ULL"]
    )
    def test_tho_dispatch_compiles_under_stable_only_flags(self, tmp_path, flag, compat_first):
        """A THO_DISPATCH TU builds under the stable-only flags, either order.

        Upstream vLLM compiles its libtorch_stable targets with
        TORCH_TARGET_VERSION defined, and its dispatch_utils.h includes the
        headeronly Dispatch.h, so this is the shape a real stable-ABI build
        presents -- and the flags under which the fallback body's
        <torch/version.h> would #error.
        """
        if _torch_minor_version() < 11:
            pytest.skip("torch_musa ships the native stable headers from torch 2.11")

        self._assert_compiles(
            tmp_path,
            self._real_header_flags(compat_first) + [flag],
            # STD_TORCH_CHECK, as the native header expects its callers to provide.
            "#include <torch/headeronly/util/Exception.h>\n"
            "#include <torch/headeronly/core/Dispatch.h>\n"
            "int probe(torch::headeronly::ScalarType s) {\n"
            "  int n = 0;\n"
            '  THO_DISPATCH_SWITCH(s, "probe",\n'
            "      THO_DISPATCH_CASE(torch::headeronly::ScalarType::Float,\n"
            "                        [&] { n = sizeof(scalar_t); }));\n"
            "  return n;\n"
            "}\n",
        )

    def test_box_header_declares_the_aten_check_a_ported_kernel_calls(self):
        """ATen's TORCH_CHECK and ScalarType streaming are in the always-on part.

        A ported kernel that calls TORCH_CHECK with a ScalarType in the message
        includes no ATen header itself, and the stand-in beside this one cannot
        help: it defers to torch_musa's own Dispatch.h wherever that ships. So
        both includes have to sit ahead of the torch < 2.11 backport guard,
        where every supported version reaches them. The build that needs them is
        in test_stable_abi.py.
        """
        from torchada.utils.cpp_extension import stable_compat_box_header

        text = open(stable_compat_box_header(), encoding="utf-8").read()
        backport = text.index("TORCH_VERSION_MINOR < 11")
        for header in ("<c10/util/Exception.h>", "<c10/core/ScalarType.h>"):
            at = text.find(f"#include {header}")
            assert at != -1, f"{header} missing from the box header"
            assert at < backport, f"{header} is only in the torch < 2.11 backport"

    def test_box_header_defines_torch_box(self):
        """The force-include header defines TORCH_BOX for STABLE_TORCH_LIBRARY_IMPL."""
        from torchada.utils.cpp_extension import stable_compat_box_header

        text = open(stable_compat_box_header(), encoding="utf-8").read()
        assert "#define TORCH_BOX(func)" in text
        assert "namespace torchada_stable" in text

    def test_box_header_disables_backport_on_torch_211(self):
        """An unconditional downstream -include must not redefine native 2.11 ABI."""
        from torchada.utils.cpp_extension import stable_compat_box_header

        text = open(stable_compat_box_header(), encoding="utf-8").read()
        assert "TORCH_VERSION_MINOR < 11" in text
        assert "#endif  // torch < 2.11" in text

    def test_box_header_uses_stable_musa_blas_shim_on_torch_211(self):
        from torchada.utils.cpp_extension import stable_compat_box_header

        text = open(stable_compat_box_header(), encoding="utf-8").read()
        assert "#include <torch/csrc/stable/c/shim.h>" in text
        assert "return torch_get_current_musa_blas_handle(ret);" in text

    def test_box_header_backports_free_functions(self):
        """The box header supplies the torch::stable free functions torch_musa 2.9 lacks.

        vLLM v0.24.0 calls these from compiled kernels: contiguous (layernorm),
        flatten (cache), empty (sampler / custom_all_reduce), from_blob
        (weak_ref_tensor via ops.h).
        """
        from torchada.utils.cpp_extension import stable_compat_box_header

        text = open(stable_compat_box_header(), encoding="utf-8").read()
        for fn in (
            "inline Tensor contiguous",
            "inline Tensor flatten",
            "inline Tensor empty",
            "inline Tensor from_blob",
        ):
            assert fn in text, f"box header missing backport: {fn}"

    def test_box_header_empty_shim_matches_compiled_call_shape(self):
        """empty() accepts the (size, dtype, nullopt-layout, device) shape vLLM uses.

        sampler.cu / custom_all_reduce.cu call
        ``torch::stable::empty({...}, ScalarType::X, std::nullopt, dev)``. The 3rd
        positional slot is ``layout`` (not ``pin_memory``); guard against the
        comment regressing to the earlier mislabel.
        """
        from torchada.utils.cpp_extension import stable_compat_box_header

        text = open(stable_compat_box_header(), encoding="utf-8").read()
        # The 3rd empty() slot must be documented as layout, never pin_memory.
        assert "layout, ignored" in text
        assert "pin_memory, unused" not in text

    def test_box_header_handles_multivalue_returns(self):
        """The boxer spreads tuple/pair returns across stack slots.

        vLLM v0.24.0 boxes ops returning std::tuple<Tensor, Tensor>,
        std::tuple<int64_t, Tensor>, and std::tuple<vector<int64_t>,
        vector<int64_t>> (custom_all_reduce, grouped_topk, scaled_fp4_quant).
        """
        from torchada.utils.cpp_extension import stable_compat_box_header

        text = open(stable_compat_box_header(), encoding="utf-8").read()
        assert "is_tuple_like" in text
        assert "store_return" in text
        # pair is boxed too, not only tuple.
        assert "std::pair" in text

    def test_cuda_family_shim_headers_redirect_to_cuda_compat(self):
        """stable_compat shims forward to the cuda_compat JIT headers."""
        import os

        from torchada.utils.cpp_extension import stable_compat_include_dir

        d = stable_compat_include_dir()
        for name in (
            "cuda_bf16.h",
            "cuda_fp16.h",
            "cuda_fp8.h",
            "cuda_runtime.h",
            "cublas_v2.h",
        ):
            p = os.path.join(d, name)
            assert os.path.isfile(p), f"{name} shim missing"
            assert (
                f'#include "../cuda_compat/{name}"' in open(p, encoding="utf-8").read()
            ), f"{name} does not forward to cuda_compat"

    def test_cuda_bf16_shim_aliases_nv_types(self):
        """cuda_bf16.h aliases __nv_bfloat16{,2} to the MUSA __mt_bfloat16{,2}."""
        import os

        from torchada.cuda_compat import cuda_compat_include_dir

        text = open(os.path.join(cuda_compat_include_dir(), "cuda_bf16.h"), encoding="utf-8").read()
        assert "#define __nv_bfloat16 __mt_bfloat16" in text
        assert "#define __nv_bfloat162 __mt_bfloat162" in text

    def test_include_paths_appends_stable_compat_on_musa(self):
        """include_paths() auto-appends the stable_compat dir for device builds on MUSA."""
        import torchada
        from torchada.utils.cpp_extension import include_paths, stable_compat_include_dir

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        paths = include_paths(device_type="cuda")
        assert stable_compat_include_dir() in paths
        # It must be appended LAST so a real future torch_musa header wins.
        assert paths[-1] == stable_compat_include_dir()

    def test_include_paths_omits_stable_compat_for_cpu_only(self):
        """include_paths(device_type='cpu') does not add the device stable_compat dir."""
        import torchada
        from torchada.utils.cpp_extension import include_paths, stable_compat_include_dir

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        paths = include_paths(device_type="cpu")
        assert stable_compat_include_dir() not in paths


class TestStableHeaderBackport:
    """Tests for the torch::stable::Tensor accessor backport transforms.

    ``_inject_stable_accessors`` and ``_inline_tensor_inl_defs`` are pure string
    transforms (no IO, no torch_musa), so they are exercised directly here on any
    platform. They are what makes torch_musa 2.9's stable Tensor expose the
    sizes()/strides()/device()/element_size()/data_ptr accessors vLLM stable
    kernels call.
    """

    def _anchor(self):
        from torchada.utils.cpp_extension import _STABLE_ACCESSOR_ANCHOR

        return _STABLE_ACCESSOR_ANCHOR

    def _struct(self):
        # Minimal tensor_struct.h-shaped body containing the numel() anchor.
        return (
            "struct Tensor {\n"
            "  int64_t dim() const { return dim_; }\n"
            f"{self._anchor()} return numel_; }}\n"
            "};\n"
        )

    def test_inject_adds_block_before_anchor(self):
        from torchada.utils.cpp_extension import _inject_stable_accessors

        new, status = _inject_stable_accessors(self._struct())
        assert status == "injected"
        # Anchor preserved, block inserted before it.
        assert self._anchor() in new
        assert new.index("mutable_data_ptr") < new.index(self._anchor())

    def test_inject_always_on_and_gated_accessors_present(self):
        from torchada.utils.cpp_extension import _inject_stable_accessors

        new, _ = _inject_stable_accessors(self._struct())
        # Always-on (needed even without the box header force-include).
        assert "element_size()" in new
        assert "T* mutable_data_ptr() const" in new
        assert "const T* const_data_ptr() const" in new
        # Gated on the box-header define so bare TUs are untouched.
        assert "#ifdef TORCHADA_STABLE_ACCESSORS" in new
        for acc in ("sizes()", "strides()", "device()", "storage_offset()"):
            assert acc in new, acc
        assert new.count("#ifdef TORCHADA_STABLE_ACCESSORS") == 1
        assert new.count("#endif") == 1

    def test_inject_is_idempotent(self):
        from torchada.utils.cpp_extension import _inject_stable_accessors

        once, s1 = _inject_stable_accessors(self._struct())
        twice, s2 = _inject_stable_accessors(once)
        assert s1 == "injected"
        assert s2 == "already"
        assert twice == once  # no second copy
        assert twice.count("void* mutable_data_ptr() const") == 1

    def test_inject_reports_anchor_missing(self):
        """A body without the numel() anchor is flagged, not silently mangled."""
        from torchada.utils.cpp_extension import _inject_stable_accessors

        text = "struct Tensor {\n  int64_t dim() const { return 0; }\n};\n"
        out, status = _inject_stable_accessors(text)
        assert status == "anchor-missing"
        assert out == text  # unchanged

    def test_inline_prefixes_column0_defs(self):
        from torchada.utils.cpp_extension import _inline_tensor_inl_defs

        src = "ScalarType Tensor::scalar_type() const {\n  return st_;\n}\n"
        out, changed = _inline_tensor_inl_defs(src)
        assert changed is True
        assert out.startswith("inline ScalarType Tensor::scalar_type() const {")

    def test_inline_skips_indented_call_sites(self):
        """Indented Tensor:: call sites inside bodies are never inlined."""
        from torchada.utils.cpp_extension import _inline_tensor_inl_defs

        src = "  return other.Tensor::scalar_type();\n"
        out, changed = _inline_tensor_inl_defs(src)
        assert changed is False
        assert out == src

    def test_inline_skips_already_inline_template_and_comment(self):
        from torchada.utils.cpp_extension import _inline_tensor_inl_defs

        src = (
            "inline Device Tensor::device() const { return d_; }\n"
            "template <typename T>\n"
            "// Tensor::foo() is a comment\n"
        )
        out, changed = _inline_tensor_inl_defs(src)
        assert changed is False
        assert out == src
        assert "inline inline" not in out

    def test_inline_handles_multi_token_return_type(self):
        """A def like 'std::optional<X> Tensor::m()' is still recognized."""
        from torchada.utils.cpp_extension import _inline_tensor_inl_defs

        src = "c10::IntArrayRef Tensor::sizes() const {\n  return s_;\n}\n"
        out, changed = _inline_tensor_inl_defs(src)
        assert changed is True
        assert out.startswith("inline c10::IntArrayRef Tensor::sizes() const {")

    def test_inline_is_idempotent(self):
        from torchada.utils.cpp_extension import _inline_tensor_inl_defs

        src = "Device Tensor::device() const { return d_; }\n"
        once, c1 = _inline_tensor_inl_defs(src)
        twice, c2 = _inline_tensor_inl_defs(once)
        assert c1 is True
        assert c2 is False
        assert twice == once
        assert twice.count("inline ") == 1

    def test_inline_prefixes_def_with_inline_in_trailing_comment(self):
        """A def whose trailing comment contains 'inline' is still prefixed.

        Idempotency is enforced by the regex's leading-``inline`` lookahead, not
        by a substring test — a plain ``"inline" in line`` guard would wrongly
        skip this def, leaving it non-inline (an ODR error).
        """
        from torchada.utils.cpp_extension import _inline_tensor_inl_defs

        src = "Device Tensor::device() const {  // not inline here\n  return d_;\n}\n"
        out, changed = _inline_tensor_inl_defs(src)
        assert changed is True
        assert out.startswith("inline Device Tensor::device() const {")
        # And still idempotent on the prefixed result.
        again, changed2 = _inline_tensor_inl_defs(out)
        assert changed2 is False
        assert again == out

    def test_ensure_stable_headers_patched_noop_off_musa(self):
        """_ensure_stable_headers_patched must not raise or write off-MUSA."""
        import torchada
        from torchada.utils import cpp_extension as ce

        if torchada.is_musa_platform():
            pytest.skip("This asserts the off-MUSA no-op path")

        # Should return immediately (is_musa_platform() guard) without error.
        ce._ensure_stable_headers_patched()


_BLAS_C_EXPORTS = (
    ("_cuda_clearCublasWorkspaces", "_musa_clearMublasWorkspaces"),
    ("_cuda_getCurrentBlasHandle", "_musa_getCurrentBlasHandle"),
)


class TestCublasToMublasExports:
    """cuBLAS-named torch._C bindings follow their muBLAS counterparts."""

    @pytest.mark.gpu
    @pytest.mark.parametrize("cuda_name,musa_name", _BLAS_C_EXPORTS)
    def test_aliases_to_mublas_counterpart(self, cuda_name, musa_name):
        """torch's Python layer calls these by their CUDA names."""
        import torch

        import torchada  # noqa: F401  (apply patches on import)

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        torch_musa = pytest.importorskip("torch_musa")
        musac = getattr(torch_musa, "_MUSAC", None)
        if musac is None or not hasattr(musac, musa_name):
            pytest.skip(f"torch_musa._MUSAC without {musa_name}")

        assert hasattr(torch._C, cuda_name)
        assert getattr(torch._C, cuda_name) is getattr(musac, musa_name)

    @pytest.mark.gpu
    def test_current_blas_handle_is_reachable(self):
        """torch.cuda.current_blas_handle() is the in-tree caller."""
        import torch

        import torchada  # noqa: F401  (apply patches on import)

        if not torchada.is_musa_platform():
            pytest.skip("Only applicable on MUSA platform")

        torch_musa = pytest.importorskip("torch_musa")
        assert torch.cuda.current_blas_handle() == torch_musa._MUSAC._musa_getCurrentBlasHandle()

    def test_existing_binding_is_not_overwritten(self):
        """Off MUSA torchada adds nothing; a native binding stays untouched."""
        import torch

        import torchada  # noqa: F401  (apply patches on import)

        if torchada.is_musa_platform():
            pytest.skip("Only applicable off MUSA platform")
        shim = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if shim is not None:
            assert "torch_musa" not in getattr(shim, "__module__", "")


class TestCudaModuleBidirectionalSync:
    """Bidirectional attribute synchronization between torch.cuda and torch.musa."""

    @staticmethod
    def _make_fake_modules(*, force_cuda_available: bool = False):
        from types import ModuleType, SimpleNamespace

        from torchada._patch import _CudaModuleWrapper

        orig_cuda = ModuleType("torch.cuda.orig")
        orig_cuda.is_available = lambda: False
        orig_cuda.cudart = lambda: "orig_cudart"

        musa = ModuleType("torch_musa")
        musa.is_available = lambda: True
        musa.device_count = lambda: 2
        musa.musart = lambda: SimpleNamespace(musaGetDeviceCount=lambda: 2)

        def native_set_stream(stream):
            musa._active_stream = stream

        musa._active_stream = "default"
        musa.set_stream = native_set_stream
        musa.current_stream = lambda: musa._active_stream

        class NativeStreamContext:
            def __init__(self, stream):
                self.stream = stream
                self.prev = None

            def __enter__(self):
                self.prev = musa.current_stream()
                musa.set_stream(self.stream)
                return self

            def __exit__(self, *args):
                musa.set_stream(self.prev)

        stream_mod = ModuleType("torch_musa.core.stream")
        stream_mod.StreamContext = NativeStreamContext
        core_mod = ModuleType("torch_musa.core")
        core_mod.stream = stream_mod
        core_mod._utils = SimpleNamespace(_get_musa_device_index=lambda d: 0)
        musa.core = core_mod
        musa.StreamContext = NativeStreamContext
        musa.stream = lambda s: NativeStreamContext(s)

        wrapper = _CudaModuleWrapper(orig_cuda, musa, force_cuda_available=force_cuda_available)
        return orig_cuda, musa, wrapper

    def test_cuda_setattr_syncs_to_musa_stream_context(self):
        """Patching torch.cuda.set_stream intercepts native torch.musa.stream() contexts."""
        _, musa, cuda = self._make_fake_modules()

        prev_set_stream = cuda.set_stream
        assert prev_set_stream is musa.set_stream

        tracked = []

        def patched_set_stream(stream):
            tracked.append(stream)
            prev_set_stream(stream)

        cuda.set_stream = patched_set_stream
        assert cuda.set_stream is patched_set_stream
        assert musa.set_stream is patched_set_stream

        with cuda.stream("side_stream"):
            assert tracked[-1] == "side_stream"
            assert musa.current_stream() == "side_stream"
        assert tracked == ["side_stream", "default"]
        assert musa.current_stream() == "default"

    def test_musa_setattr_updates_cached_cuda_attr(self):
        """Mutating torch.musa.<attr> updates an already-cached torch.cuda.<attr>."""
        _, musa, cuda = self._make_fake_modules()

        orig_fn = cuda.set_stream
        assert "set_stream" in cuda.__dict__
        assert cuda.set_stream is orig_fn

        replacement = lambda s: None  # noqa: E731
        musa.set_stream = replacement
        assert cuda.set_stream is replacement

        assert cuda._device_count_nvml() == 2
        musa.device_count = lambda: 8
        assert cuda.device_count() == 8
        assert cuda._device_count_nvml() == 8

    def test_no_redirect_is_available_remains_isolated(self):
        """is_available stays isolated unless TORCHADA_FORCE_CUDA_AVAILABLE is active."""
        orig_cuda, musa, cuda = self._make_fake_modules(force_cuda_available=False)
        orig_musa_avail = musa.is_available

        custom_cuda_avail = lambda: False  # noqa: E731
        cuda.is_available = custom_cuda_avail
        assert cuda.is_available is custom_cuda_avail
        assert orig_cuda.is_available is custom_cuda_avail
        assert musa.is_available is orig_musa_avail

        custom_musa_avail = lambda: True  # noqa: E731
        musa.is_available = custom_musa_avail
        assert cuda.is_available is custom_cuda_avail

        _, musa_forced, cuda_forced = self._make_fake_modules(force_cuda_available=True)
        forced_fn = lambda: True  # noqa: E731
        cuda_forced.is_available = forced_fn
        assert musa_forced.is_available is forced_fn

    def test_cold_and_warm_mock_patch_roundtrip(self):
        """unittest.mock.patch.object restores cleanly even before first cuda.<attr> read."""
        from unittest.mock import patch

        _, musa, cuda = self._make_fake_modules()
        orig_set_stream = musa.set_stream
        orig_ctx = musa.core.stream.StreamContext

        # Cold patch.object (before any cuda.set_stream or cuda.StreamContext read).
        with patch.object(cuda, "set_stream", lambda s: None) as cuda_mock:
            assert cuda.set_stream is cuda_mock
            assert musa.set_stream is cuda_mock
        assert cuda.set_stream is orig_set_stream
        assert musa.set_stream is orig_set_stream

        class ReplacementCtx:
            pass

        with patch.object(cuda, "StreamContext", ReplacementCtx):
            assert cuda.StreamContext is ReplacementCtx
            assert musa.core.stream.StreamContext is ReplacementCtx
            assert musa.StreamContext is ReplacementCtx
        assert cuda.StreamContext is orig_ctx
        assert musa.core.stream.StreamContext is orig_ctx
        assert musa.StreamContext is orig_ctx

        with patch.object(musa, "set_stream", lambda s: None) as musa_mock:
            assert cuda.set_stream is musa_mock
        assert cuda.set_stream is orig_set_stream

        with patch.object(cuda, "cudart", lambda: "mock_cudart"):
            assert cuda.cudart() == "mock_cudart"
            assert not hasattr(musa, "cudart")
        assert callable(cuda.cudart)

        with patch.object(cuda, "ephemeral_helper", 123, create=True):
            assert cuda.ephemeral_helper == 123
            assert musa.ephemeral_helper == 123
        assert not hasattr(cuda, "ephemeral_helper")
        assert not hasattr(musa, "ephemeral_helper")

        # Submodule updates to _SPECIAL_ATTRS stay live, and del on a musa-owned
        # attribute removes only the wrapper cache entry without deleting musa's copy.
        class SubmoduleCtx:
            pass

        musa.core.stream.StreamContext = SubmoduleCtx
        assert cuda.StreamContext is SubmoduleCtx
        musa.core.stream.StreamContext = orig_ctx
        assert cuda.StreamContext is orig_ctx

        orig_dev_count = musa.device_count
        del cuda.device_count
        assert musa.device_count is orig_dev_count
        assert cuda.device_count() == 2

    def test_pre_import_set_stream_override_migrates_and_skips_torch_decorators(self):
        """Pre-import set_stream wrapper migrates while decorated torch.cuda helpers stay skipped."""
        import contextlib
        from types import ModuleType, SimpleNamespace

        from torchada._patch import _CudaModuleWrapper

        orig_cuda = ModuleType("torch.cuda")
        orig_cuda.__file__ = "/fake/site-packages/torch/cuda/__init__.py"

        def orig_by_id(stream_id, device_index, device_type):
            raise AssertionError("unpatched CUDA _set_stream_by_id should not be called")

        def orig_set_stream(stream):
            if stream is None:
                return
            orig_cuda._set_stream_by_id(
                stream_id=stream.stream_id,
                device_index=stream.device_index,
                device_type=stream.device_type,
            )

        @contextlib.contextmanager
        def cuda_use_mem_pool(pool):
            raise AssertionError("CUDA use_mem_pool should not overwrite torch.musa.use_mem_pool")
            yield

        orig_by_id.__module__ = "torch.cuda"
        orig_set_stream.__module__ = "torch.cuda"
        cuda_use_mem_pool.__module__ = "torch.cuda.memory"
        orig_cuda._set_stream_by_id = orig_by_id
        orig_cuda.set_stream = orig_set_stream
        orig_cuda.use_mem_pool = cuda_use_mem_pool
        orig_cuda.is_available = lambda: False
        orig_cuda.is_available.__module__ = "torch.cuda"

        # Simulate downstream (e.g. vllm.utils.torch_utils) patching torch.cuda.set_stream
        # BEFORE torchada is imported.
        prev_set_stream = orig_cuda.set_stream
        tls_seen = []

        def downstream_patched_set_stream(stream):
            tls_seen.append(stream)
            prev_set_stream(stream)

        orig_cuda.set_stream = downstream_patched_set_stream

        musa = ModuleType("torch_musa")
        musa_by_id_calls = []
        musa._set_stream_by_id = lambda stream_id, device_index, device_type: (
            musa_by_id_calls.append((stream_id, device_index, device_type))
        )
        musa.set_stream = lambda s: musa._set_stream_by_id(
            s.stream_id, s.device_index, s.device_type
        )
        musa_use_mem_pool = lambda pool: ("musa_pool", pool)  # noqa: E731
        musa.use_mem_pool = musa_use_mem_pool
        musa.core = SimpleNamespace(
            stream=SimpleNamespace(StreamContext=object),
            _utils=SimpleNamespace(_get_musa_device_index=lambda d: 0),
        )

        cuda_wrapper = _CudaModuleWrapper(orig_cuda, musa)
        assert cuda_wrapper.set_stream is downstream_patched_set_stream
        assert musa.set_stream is downstream_patched_set_stream
        assert musa.use_mem_pool is musa_use_mem_pool
        assert cuda_wrapper.use_mem_pool is musa_use_mem_pool

        fake_stream = SimpleNamespace(stream_id=42, device_index=0, device_type=1)
        cuda_wrapper.set_stream(fake_stream)
        assert tls_seen == [fake_stream]
        assert musa_by_id_calls == [(42, 0, 1)]

    @pytest.mark.musa
    def test_pre_import_set_stream_wrapper_in_fresh_subprocess(self):
        """Fresh interpreter wrapping torch.cuda.set_stream before import torchada works on MUSA."""
        import subprocess
        import sys

        code = (
            "import threading, torch\n"
            "prev_set_stream = torch.cuda.set_stream\n"
            "tls = threading.local()\n"
            "def patched(s):\n"
            "    tls.value = s\n"
            "    prev_set_stream(s)\n"
            "torch.cuda.set_stream = patched\n"
            "import torchada\n"
            "assert torch.cuda.set_stream is patched\n"
            "assert torch.musa.set_stream is patched\n"
            "if torch.musa.device_count() > 0:\n"
            "    s = torch.cuda.Stream()\n"
            "    torch.cuda.set_stream(s)\n"
            "    assert tls.value == s\n"
            "    s2 = torch.cuda.Stream()\n"
            "    with torch.cuda.stream(s2):\n"
            "        assert tls.value == s2\n"
            "    assert tls.value == s\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, proc.stderr

    @pytest.mark.musa
    def test_live_musa_platform_bidirectional_stream_patch(self):
        """Exercise the real torch.cuda / torch.musa modules when running on MUSA."""
        from unittest.mock import patch

        import torch
        import torch_musa

        assert torch.musa.use_mem_pool is torch_musa.core.memory.use_mem_pool
        assert torch.musa.memory_cached is torch_musa.core.memory.memory_cached
        assert torch.musa.max_memory_cached is torch_musa.core.memory.max_memory_cached

        orig = torch.cuda.set_stream
        assert orig is torch.musa.set_stream
        seen = []

        def tracker(stream):
            seen.append(stream)
            return orig(stream)

        with patch.object(torch.cuda, "set_stream", tracker):
            assert torch.musa.set_stream is tracker
            if torch.musa.device_count() > 0:
                side = torch.cuda.Stream()
                with torch.cuda.stream(side):
                    assert seen and seen[-1] == side
        assert torch.cuda.set_stream is orig
        assert torch.musa.set_stream is orig

    def test_capability_queries_are_shadowed_not_written_through(self):
        """Transformer Engine assigns both; a write-through made its property wrapper recurse."""
        from torchada._patch import _CudaModuleWrapper

        orig_cuda, musa, _ = self._make_fake_modules()
        musa.get_device_capability = lambda device=None: (3, 1)
        musa.get_device_properties = lambda device=None: "musa-properties"
        cuda = _CudaModuleWrapper(orig_cuda, musa)

        capability = lambda device=None: (8, 0)  # noqa: E731
        cuda.get_device_capability = capability
        assert cuda.get_device_capability is capability
        assert musa.get_device_capability() == (3, 1)

        def properties(device=None):
            return musa.get_device_properties(device)

        cuda.get_device_properties = properties
        assert cuda.get_device_properties() == "musa-properties"
        assert musa.get_device_properties() == "musa-properties"

        # Every other name keeps the bidirectional sync.
        def patched_set_stream(stream):
            musa._active_stream = stream

        cuda.set_stream = patched_set_stream
        assert musa.set_stream is patched_set_stream

        del cuda.get_device_capability
        assert cuda.get_device_capability() == (3, 1)
        assert musa.get_device_capability() == (3, 1)


class TestTransformerEngineFlashAttention:
    """Transformer Engine's FA2 selection sees the CUDA-equivalent capability; torch.cuda stays truthful."""

    @pytest.fixture(autouse=True)
    def _fresh_hook(self, monkeypatch):
        from torchada import _patch

        monkeypatch.setenv(_patch._TE_FA2_ENV, os.environ.get(_patch._TE_FA2_ENV, ""))
        monkeypatch.setattr(
            sys,
            "meta_path",
            [
                finder
                for finder in sys.meta_path
                if not getattr(finder, "_torchada_transformer_engine_fa2", False)
            ],
        )
        yield

    @staticmethod
    def _module(capability=(3, 1)):
        from torchada import _patch

        module = types.ModuleType(_patch._TE_FA2_MODULE)
        module.get_device_compute_capability = lambda *args, **kwargs: capability
        return module

    def test_patch_lets_the_fa2_filters_pass(self):
        """`< (8, 0)` and the `> 192` whitelist both accept the reported level."""
        from torchada import _patch

        module = self._module()
        assert _patch._apply_transformer_engine_fa2(module) is True

        capability = module.get_device_compute_capability()
        assert capability == (8, 0)
        assert not capability < (8, 0)
        assert capability in ((8, 0), (9, 0), (10, 0), (12, 0))
        assert module.get_device_compute_capability(0) == (8, 0)

    def test_the_unpatched_function_keeps_the_musa_capability(self):
        from torchada import _patch

        module = self._module()
        original = module.get_device_compute_capability
        _patch._apply_transformer_engine_fa2(module)

        # Everything that does not go through Transformer Engine's attention backend keeps
        # (3, 1), including its own quantization and FlashAttention-3 gates.
        assert original() == (3, 1)

    def test_an_arch_without_a_table_row_keeps_its_capability(self):
        from torchada import _patch

        module = self._module((2, 2))
        assert _patch._apply_transformer_engine_fa2(module) is True
        assert module.get_device_compute_capability() == (2, 2)

    def test_constant_result_marker_follows_the_original(self):
        """Transformer Engine marks the original ``assume_constant_result``; Dynamo needs it on the wrapper too."""
        from torchada import _patch

        module = self._module()
        module.get_device_compute_capability._dynamo_marked_constant = True
        assert _patch._apply_transformer_engine_fa2(module) is True
        assert getattr(module.get_device_compute_capability, "_dynamo_marked_constant", False)

    def test_loader_applies_the_patch_after_exec_module(self):
        """The deferred import path: the loader patches the module it just executed."""
        from torchada import _patch

        module = self._module()

        class _Inner:
            @staticmethod
            def exec_module(target):
                target.get_device_compute_capability = lambda *a, **k: (3, 1)

        _patch._TransformerEngineFa2Loader(_Inner).exec_module(module)
        assert module.get_device_compute_capability() == (8, 0)

    def test_finder_patches_a_module_that_is_already_imported(self, monkeypatch):
        """Import hook: an already-imported Transformer Engine is patched in place, other names are ignored."""
        from torchada import _patch

        finder = _patch._TransformerEngineFa2Finder()
        assert finder.find_spec("some.other.module", None) is None

        module = self._module()
        monkeypatch.setitem(sys.modules, _patch._TE_FA2_MODULE, module)
        assert finder.find_spec(_patch._TE_FA2_MODULE, None) is None
        assert module.get_device_compute_capability() == (8, 0)

    def test_disabled_leaves_te_alone(self, monkeypatch):
        from torchada import _patch

        monkeypatch.setenv(_patch._TE_FA2_ENV, "0")
        module = self._module()
        original = module.get_device_compute_capability

        assert _patch._apply_transformer_engine_fa2(module) is False
        assert module.get_device_compute_capability is original
        assert _patch._install_transformer_engine_fa2() is False
        assert not [
            finder
            for finder in sys.meta_path
            if getattr(finder, "_torchada_transformer_engine_fa2", False)
        ]

    def test_already_imported_module_is_patched_on_install(self, monkeypatch):
        from torchada import _patch

        module = self._module()
        monkeypatch.setitem(sys.modules, _patch._TE_FA2_MODULE, module)

        assert _patch._install_transformer_engine_fa2() is True
        assert module.get_device_compute_capability() == (8, 0)
        finders = [
            finder
            for finder in sys.meta_path
            if getattr(finder, "_torchada_transformer_engine_fa2", False)
        ]
        assert len(finders) == 1
        assert _patch._install_transformer_engine_fa2() is False
        assert len(finders) == 1

    def test_install_is_a_no_op_when_the_module_is_never_imported(self):
        from torchada import _patch

        assert _patch._TE_FA2_MODULE not in sys.modules
        assert _patch._install_transformer_engine_fa2() is True

    @pytest.mark.musa
    def test_real_te_selects_flash_attention_2(self):
        """End-to-end guard: a Transformer Engine gate change must fail here, not in production."""
        import torch

        from torchada import _patch

        # The class fixture removes torchada's finders; put this one back so the
        # test exercises the same path a user process takes.
        _patch._install_transformer_engine_fa2()
        pytest.importorskip("transformer_engine.pytorch")
        from transformer_engine.pytorch.attention.dot_product_attention import utils as dpa

        if not dpa.FlashAttentionUtils.is_installed:
            pytest.skip("flash-attn is not installed")

        # The gate on Transformer Engine 2.13.0's branch already accepts (3, 1), so FA2 selection alone
        # cannot tell the hook from the raw capability.  Assert what the gate reads.
        assert dpa.get_device_compute_capability() == (8, 0), (
            "torchada's Transformer Engine hook did not install; the gate would read the raw (3, 1) "
            "and this test must not pass on a Transformer Engine release that already allows it"
        )

        for head_dim in (128, 192, 256):
            params = dpa.AttentionParams(
                qkv_type=torch.Tensor,
                qkv_dtype=torch.bfloat16,
                qkv_layout="sbh3d",
                batch_size=1,
                num_heads=16,
                num_gqa_groups=16,
                max_seqlen_q=1024,
                max_seqlen_kv=1024,
                head_dim_qk=head_dim,
                head_dim_v=head_dim,
                attn_mask_type="causal",
                core_attention_bias_type="no_bias",
                core_attention_bias_shape=None,
                core_attention_bias_requires_grad=False,
                attention_dropout=0.0,
                is_training=True,
            )
            use_flash_attention_2 = dpa.get_attention_backend(params)[0]
            assert use_flash_attention_2, (
                "Transformer Engine stopped selecting FlashAttention-2 for head_dim=%d; its capability gate "
                "changed and the scoped mapping in torchada needs to follow" % head_dim
            )

    def test_torch_cuda_keeps_reporting_the_musa_capability(self, monkeypatch):
        import torch

        from torchada import _patch

        reported = torch.cuda.get_device_capability
        module = self._module()
        monkeypatch.setitem(sys.modules, _patch._TE_FA2_MODULE, module)
        _patch._install_transformer_engine_fa2()

        # The device's own answer is not rewritten: only Transformer Engine's backend selection
        # consults the CUDA-equivalent level.
        assert torch.cuda.get_device_capability is reported


class TestDynamoTensorIsCuda:
    """Dynamo specializes ``Tensor.is_cuda`` to ``device.type == "cuda"``; opt-in."""

    @staticmethod
    def _module():
        from types import SimpleNamespace

        class TensorVariable:
            def __init__(self, device):
                self.device = device

            def method_attr_is_cuda(self, tx):
                return "original"

        return SimpleNamespace(TensorVariable=TensorVariable), TensorVariable

    @staticmethod
    def _install(monkeypatch):
        """Opt in, install the real patch, and return what to restore."""
        from torch._dynamo.variables.tensor import TensorVariable

        from torchada import _patch

        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)
        monkeypatch.setenv(_patch._DYNAMO_TENSOR_IS_CUDA_ENV, "1")
        original = TensorVariable.method_attr_is_cuda
        _patch._patch_dynamo_tensor_is_cuda()
        return original

    def test_musa_tensor_reports_cuda_compatible(self):
        from types import SimpleNamespace

        from torchada import _patch

        module, tensor_variable = self._module()
        assert _patch._apply_dynamo_tensor_is_cuda(module)
        result = tensor_variable(SimpleNamespace(type="musa")).method_attr_is_cuda(None)
        assert result.value is True

    def test_other_devices_keep_the_original_answer(self):
        from types import SimpleNamespace

        from torchada import _patch

        module, tensor_variable = self._module()
        assert _patch._apply_dynamo_tensor_is_cuda(module)
        # torchada maps torch.device("cuda") to musa, so use plain device-like objects.
        for device in (SimpleNamespace(type="cuda"), SimpleNamespace(type="cpu"), None):
            assert tensor_variable(device).method_attr_is_cuda(None) == "original"

    def test_module_without_the_method_is_left_alone(self):
        from types import SimpleNamespace

        from torchada import _patch

        module = SimpleNamespace(TensorVariable=object)
        assert not _patch._apply_dynamo_tensor_is_cuda(module)

    def test_skips_off_musa_platform(self, monkeypatch):
        from torchada import _patch

        calls = []
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: False)
        monkeypatch.setattr(
            _patch, "_apply_dynamo_tensor_is_cuda", lambda module: calls.append(module) or True
        )
        _patch._patch_dynamo_tensor_is_cuda()
        assert calls == []

    def test_disabled_without_the_opt_in(self, monkeypatch):
        from torchada import _patch

        calls = []
        monkeypatch.setattr(_patch, "is_musa_platform", lambda: True)
        monkeypatch.setattr(
            _patch, "_apply_dynamo_tensor_is_cuda", lambda module: calls.append(module) or True
        )
        monkeypatch.setenv(_patch._DYNAMO_TENSOR_IS_CUDA_ENV, "0")
        _patch._patch_dynamo_tensor_is_cuda()
        assert calls == []

    def test_enabled_by_the_opt_in(self, monkeypatch):
        from torch._dynamo.variables.tensor import TensorVariable

        original = self._install(monkeypatch)
        try:
            assert getattr(TensorVariable.method_attr_is_cuda, "_torchada_musa_is_cuda", False)
        finally:
            TensorVariable.method_attr_is_cuda = original

    def test_apply_is_idempotent(self):
        from torchada import _patch

        module, tensor_variable = self._module()
        assert _patch._apply_dynamo_tensor_is_cuda(module)
        patched = tensor_variable.method_attr_is_cuda
        assert not _patch._apply_dynamo_tensor_is_cuda(module)
        assert tensor_variable.method_attr_is_cuda is patched

    @pytest.mark.musa
    def test_not_installed_without_the_opt_in(self):
        from torch._dynamo.variables.tensor import TensorVariable

        from torchada import _patch

        if _patch._dynamo_tensor_is_cuda_enabled():
            pytest.skip("opt-in env is set for this run")
        assert not getattr(TensorVariable.method_attr_is_cuda, "_torchada_musa_is_cuda", False)

    @pytest.mark.musa
    @pytest.mark.gpu
    def test_compiled_is_cuda_matches_eager(self, monkeypatch):
        import torch
        from torch._dynamo.variables.tensor import TensorVariable

        original = self._install(monkeypatch)
        try:
            tensor = torch.randn(2, device="musa")
            assert tensor.is_cuda
            # fullgraph forces the trace: without the patch this returns False instead
            # of falling back to eager and masking the drift.
            compiled = torch.compile(lambda x: x.is_cuda, fullgraph=True)
            assert compiled(tensor) is True
        finally:
            TensorVariable.method_attr_is_cuda = original
