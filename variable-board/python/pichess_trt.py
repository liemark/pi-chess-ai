"""ONNX export, TensorRT engine compilation, and dynamic-batch inference."""

import argparse
from pathlib import Path

import tensorrt as trt
import torch

from pichess_game import Action, Board, DEFAULT_BOARD_SIZE, validate_board_size
from pichess_model import INPUT_NAME, OUTPUT_NAMES, load_checkpoint
from pichess_onnx import export_onnx, input_shape, output_widths


class TensorRTBackend:
    def __init__(self, path, *, board_size):
        self.input_shape = input_shape(validate_board_size(board_size))
        self.widths = output_widths(board_size)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"无法加载 TensorRT 引擎：{path}")
        names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        if names != {INPUT_NAME, *OUTPUT_NAMES}:
            raise ValueError(f"pi 子棋引擎的输入输出不兼容：{names}")
        minimum, _, maximum = self.engine.get_tensor_profile_shape(INPUT_NAME, 0)
        if tuple(maximum[1:]) != self.input_shape or minimum[0] != 1:
            raise ValueError(f"pi 子棋引擎的输入形状不兼容：{minimum}–{maximum}")
        for name, width in self.widths.items():
            if tuple(self.engine.get_tensor_shape(name)) != (-1, width):
                raise ValueError(f"pi 子棋引擎的 {name} 输出形状不兼容")
        self.max_batch = maximum[0]
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("无法创建 TensorRT 执行上下文")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.stream = torch.cuda.Stream(device=self.device)
        self.dtypes = {}
        for name in names:
            dtype = self.engine.get_tensor_dtype(name)
            self.dtypes[name] = {trt.float32: torch.float32, trt.float16: torch.float16}[dtype]

    @torch.inference_mode()
    def __call__(self, boards):
        if tuple(boards.shape[1:]) != self.input_shape:
            raise ValueError(f"TensorRT 棋盘输入须为 {self.input_shape}")
        count = len(boards)
        if not 1 <= count <= self.max_batch:
            raise ValueError(f"TensorRT 批量必须在 1–{self.max_batch} 之间")
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            inputs = boards.to(device=self.device, dtype=self.dtypes[INPUT_NAME]).contiguous()
            inputs.record_stream(self.stream)
            outputs = tuple(torch.empty((count, self.widths[name]), device=self.device, dtype=self.dtypes[name])
                            for name in OUTPUT_NAMES)
            if not self.context.set_input_shape(INPUT_NAME, inputs.shape):
                raise RuntimeError("TensorRT 无法设置输入形状")
            for name, tensor in zip((INPUT_NAME, *OUTPUT_NAMES), (inputs, *outputs)):
                if not self.context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"TensorRT 无法绑定张量 {name}")
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT 推理失败")
        caller.wait_stream(self.stream)
        for output in outputs:
            output.record_stream(caller)
        return outputs


def build_engine(checkpoint, onnx_path, plan_path, max_batch=512, opt_batch=32, timing_path=None, *, board_size):
    import onnx

    shape = input_shape(validate_board_size(board_size))
    if not torch.cuda.is_available():
        raise RuntimeError("编译 TensorRT 引擎需要 NVIDIA CUDA GPU")
    if not 1 <= opt_batch <= max_batch:
        raise ValueError("TensorRT opt_batch 必须在 1–max_batch 之间")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = load_checkpoint(checkpoint)
    export_onnx(model, onnx_path, board_size=board_size)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    onnx_data = onnx_path.read_bytes()
    if not parser.parse(onnx_data):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT 无法解析 ONNX\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.builder_optimization_level = 2
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    softplus_outputs = {
        output for node in onnx.load_model_from_string(onnx_data).graph.node
        if node.op_type == "Softplus" for output in node.output
    }
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        norm_math = layer.type in (trt.LayerType.ELEMENTWISE, trt.LayerType.REDUCE, trt.LayerType.UNARY) and any(
            scope in layer.name for scope in ("/norm1/", "/norm2/", "/final_norm/")
        )
        # FP16 Softplus can round a small positive error to zero, saturating the search weight.
        softplus = layer.type == trt.LayerType.ACTIVATION and layer.get_output(0).name in softplus_outputs
        if norm_math or softplus:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)
    profile = builder.create_optimization_profile()
    profile.set_shape(INPUT_NAME, (1, *shape), (opt_batch, *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)
    cache_data = timing_path.read_bytes() if timing_path is not None and timing_path.exists() else b""
    cache = config.create_timing_cache(cache_data)
    if not config.set_timing_cache(cache, False):
        config.set_timing_cache(config.create_timing_cache(b""), False)
    print(f"TensorRT {trt.__version__} 编译 {board_size}×{board_size} FP16 引擎，动态批量 1–{max_batch}，优化批量 {opt_batch}", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT 引擎编译失败")
    temporary = plan_path.with_suffix(".plan.tmp")
    try:
        temporary.write_bytes(bytes(serialized))
        verify_engine(model, temporary, max_batch, board_size)
        temporary.replace(plan_path)
    finally:
        temporary.unlink(missing_ok=True)
    if timing_path is not None:
        timing_temp = timing_path.with_suffix(".tmp")
        timing_temp.write_bytes(bytes(config.get_timing_cache().serialize()))
        timing_temp.replace(timing_path)


@torch.inference_mode()
def verify_engine(model, path, max_batch, board_size):
    from pichess_model import encode_boards

    backend = TensorRTBackend(path, board_size=board_size)
    empty = Board.initial(board_size)
    middle = (board_size // 2) * (board_size + 1)
    position = empty.play(Action.PLACE_WHOLE.at(middle, board_size))
    position = position.play(Action.KEEP_LARGE.at(middle, board_size))
    boards = [empty, position, position.play(Action.PLACE_SMALL.at(middle + 1, board_size))]
    largest_error = 0.0
    for count in sorted({1, min(3, max_batch), max_batch}):
        inputs = encode_boards([boards[index % len(boards)] for index in range(count)])
        expected = model(inputs)
        actual = backend(inputs)
        for name, reference, output in zip(OUTPUT_NAMES, expected, actual):
            output = output.float().cpu()
            torch.testing.assert_close(output, reference.float(), atol=0.025, rtol=0.025,
                                       msg=lambda details: f"TensorRT {name}, batch {count}: {details}")
            largest_error = max(largest_error, float((output - reference).abs().max()))
    print(f"TensorRT 与 PyTorch 四个输出核对通过，最大绝对误差 {largest_error:.5f}", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="编译 pi 子棋 TensorRT 引擎")
    args.add_argument("checkpoint", type=Path)
    args.add_argument("--output", type=Path)
    args.add_argument("--max-batch", type=int, default=512)
    args.add_argument("--opt-batch", type=int, default=32)
    args.add_argument("--board-size", type=int, default=DEFAULT_BOARD_SIZE)
    options = args.parse_args()
    output = options.output or options.checkpoint.with_suffix(f".{options.board_size}x{options.board_size}.plan")
    output.parent.mkdir(parents=True, exist_ok=True)
    build_engine(options.checkpoint, output.with_suffix(".onnx"), output, options.max_batch, options.opt_batch, board_size=options.board_size)
