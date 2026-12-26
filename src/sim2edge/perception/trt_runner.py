"""Native TensorRT 10 FP16 engine builder and zero-copy CUDA runner.

The module intentionally uses the TensorRT Python API directly (no ``trtexec``
subprocess) so engine compilation and benchmarking are reproducible from Python
and testable with tiny synthetic graphs.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt
import torch
from pydantic import BaseModel, Field

_DEFAULT_TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

_TRT_DTYPE_TO_TORCH: dict[Any, torch.dtype] = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.BF16: torch.bfloat16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT64: torch.int64,
    trt.DataType.INT8: torch.int8,
    trt.DataType.UINT8: torch.uint8,
    trt.DataType.BOOL: torch.bool,
}


class LatencyStats(BaseModel):
    """Latency and memory summary for one inference backend."""

    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)
    mean_ms: float = Field(ge=0.0)
    peak_vram_mb: float = Field(ge=0.0)


def _parse_nvidia_smi_process_memory(pid: int) -> float | None:
    """Return this process's GPU memory in MiB from ``nvidia-smi`` when available."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    best: float | None = None
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            row_pid = int(parts[0])
            used_mb = float(parts[1])
        except ValueError:
            continue
        if row_pid == pid:
            best = used_mb if best is None else max(best, used_mb)
    return best


def current_process_vram_mb(device_index: int | None = None) -> float:
    """Best-effort total GPU memory currently held by this process, in MiB.

    Prefers ``nvidia-smi`` because it includes the CUDA context, TensorRT
    workspaces, and PyTorch's caching allocator. Falls back to PyTorch's
    allocated-memory counter when nvidia-smi is unavailable.
    """
    if torch.cuda.is_available():
        device_index = torch.cuda.current_device() if device_index is None else device_index
        observed = _parse_nvidia_smi_process_memory(os.getpid())
        if observed is not None:
            return float(observed)
        return float(torch.cuda.memory_allocated(device_index) / (1024.0**2))
    return 0.0


def _torch_dtype_for_trt(dtype: Any) -> torch.dtype:
    try:
        return _TRT_DTYPE_TO_TORCH[dtype]
    except KeyError:  # pragma: no cover - depends on TensorRT build
        np_dtype = trt.nptype(dtype)
        return torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype


def build_trt_fp16_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    workspace_gb: float = 2.0,
) -> Path:
    """Compile a static batch-1 ONNX graph into a TensorRT 10 FP16 engine.

    Args:
        onnx_path: Path to the FP32 ONNX graph.
        engine_path: Destination ``.engine`` file.
        workspace_gb: TensorRT tactic workspace budget in GiB.

    Returns:
        The written engine path.
    """
    onnx_file = Path(onnx_path).expanduser().resolve()
    engine_file = Path(engine_path).expanduser().resolve()
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX graph not found: {onnx_file}")
    if workspace_gb <= 0:
        raise ValueError("workspace_gb must be positive")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_file.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT failed to parse {onnx_file}:\n" + "\n".join(errors))

    num_inputs = network.num_inputs
    if num_inputs == 0:
        raise ValueError(f"ONNX graph has no inputs: {onnx_file}")

    profile = builder.create_optimization_profile()
    for idx in range(num_inputs):
        tensor = network.get_input(idx)
        shape = tuple(int(dim) for dim in tensor.shape)
        if len(shape) == 0 or any(dim <= 0 for dim in shape):
            raise ValueError(
                f"Only static ONNX input shapes are supported for the batch-1 engine; "
                f"input {tensor.name!r} has shape {shape}."
            )
        if shape[0] != 1:
            raise ValueError(
                "Only static batch-1 ONNX inputs are supported; "
                f"input {tensor.name!r} has batch {shape[0]}."
            )
        profile.set_shape(tensor.name, shape, shape, shape)
    if not network_has_static_only_inputs(network):
        raise ValueError(f"ONNX graph must have static tensor shapes: {onnx_file}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        int(workspace_gb * (1024**3)),
    )
    config.set_flag(trt.BuilderFlag.FP16)
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build an engine from {onnx_file}")

    engine_file.parent.mkdir(parents=True, exist_ok=True)
    engine_file.write_bytes(bytes(serialized))
    return engine_file


def network_has_static_only_inputs(network: Any) -> bool:
    """Return True when every network input has fully static positive dimensions."""
    for idx in range(network.num_inputs):
        shape = tuple(int(dim) for dim in network.get_input(idx).shape)
        if len(shape) == 0 or any(dim <= 0 for dim in shape):
            return False
    return True


class TRTEngineRunner:
    """Execute a deserialized TensorRT engine with zero-copy PyTorch CUDA bindings."""

    def __init__(
        self,
        engine_path: str | Path,
        device: str | torch.device | int = "cuda:0",
    ) -> None:
        engine_file = Path(engine_path).expanduser().resolve()
        if not engine_file.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {engine_file}")

        if isinstance(device, int):
            self.device = torch.device("cuda", device)
        else:
            parsed = torch.device(device)
            if parsed.type != "cuda":
                raise ValueError(f"TRTEngineRunner requires a CUDA device, got {device!r}")
            self.device = torch.device(
                "cuda", torch.cuda.current_device() if parsed.index is None else parsed.index
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; cannot run a TensorRT engine")

        self._logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self._logger, "")
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(engine_file.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"TensorRT could not deserialize engine: {engine_file}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"TensorRT could not create an execution context for {engine_file}")

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._dtypes: dict[str, torch.dtype] = {}
        for name in self._engine:
            mode = self._engine.get_tensor_mode(name)
            self._shapes[name] = tuple(int(dim) for dim in self._engine.get_tensor_shape(name))
            self._dtypes[name] = _torch_dtype_for_trt(self._engine.get_tensor_dtype(name))
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            elif mode == trt.TensorIOMode.OUTPUT:
                self.output_names.append(name)

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown best effort
        self._context = None
        self._engine = None
        self._runtime = None

    def _run(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        missing = [name for name in self.input_names if name not in inputs]
        if missing:
            raise KeyError(f"Missing engine inputs: {missing}; expected {self.input_names}")

        with torch.cuda.device(self.device):
            for name in self.input_names:
                tensor = inputs[name]
                expected_shape = self._shapes[name]
                expected_dtype = self._dtypes[name]
                if tensor.device.type != "cuda" or tensor.device.index != self.device.index:
                    raise ValueError(
                        f"Input {name!r} must be on {self.device} for zero-copy binding, "
                        f"got {tensor.device}"
                    )
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"Input {name!r} has shape {tuple(tensor.shape)}, expected {expected_shape}"
                    )
                if tensor.dtype != expected_dtype:
                    raise TypeError(
                        f"Input {name!r} has dtype {tensor.dtype}, expected {expected_dtype}"
                    )
                if not tensor.is_contiguous():
                    raise ValueError(f"Input {name!r} must be contiguous for zero-copy binding")
                self._context.set_tensor_address(name, int(tensor.data_ptr()))

            outputs: dict[str, torch.Tensor] = {}
            for name in self.output_names:
                output = torch.empty(
                    self._shapes[name],
                    dtype=self._dtypes[name],
                    device=self.device,
                )
                outputs[name] = output
                self._context.set_tensor_address(name, int(output.data_ptr()))

            stream_handle = int(torch.cuda.current_stream(self.device).cuda_stream)
            if not self._context.execute_async_v3(stream_handle):
                raise RuntimeError("TensorRT execute_async_v3 returned false")
            return outputs

    def infer(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run one asynchronous inference on the current CUDA stream."""
        return self._run(inputs)

    def benchmark(
        self,
        sample_inputs: dict[str, torch.Tensor],
        warmup: int = 20,
        runs: int = 100,
    ) -> LatencyStats:
        """Time engine execution with CUDA events and report process peak VRAM."""
        if warmup < 0 or runs <= 0:
            raise ValueError("warmup must be >= 0 and runs must be > 0")
        with torch.cuda.device(self.device):
            torch.cuda.reset_peak_memory_stats(self.device)
            for _ in range(warmup):
                self._run(sample_inputs)
            torch.cuda.synchronize(self.device)

            starts = [
                torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
                for _ in range(runs)
            ]
            ends = [
                torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
                for _ in range(runs)
            ]
            peak_vram = current_process_vram_mb(self.device.index)
            for idx in range(runs):
                starts[idx].record()
                self._run(sample_inputs)
                ends[idx].record()
            torch.cuda.synchronize(self.device)
            peak_vram = max(peak_vram, current_process_vram_mb(self.device.index))
            if torch.cuda.is_available():
                peak_vram = max(
                    peak_vram,
                    float(torch.cuda.max_memory_allocated(self.device) / (1024.0**2)),
                )
            samples_ms = np.array(
                [starts[idx].elapsed_time(ends[idx]) for idx in range(runs)],
                dtype=np.float64,
            )
        return LatencyStats(
            p50_ms=float(np.percentile(samples_ms, 50)),
            p95_ms=float(np.percentile(samples_ms, 95)),
            mean_ms=float(np.mean(samples_ms)),
            peak_vram_mb=float(peak_vram),
        )
