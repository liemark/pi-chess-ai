"""Export pi chess checkpoints to ONNX and run CPU inference."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from pichess_game import Action, DEFAULT_BOARD_SIZE, NUM_INPUT_CHANNELS, validate_board_size
from pichess_model import INPUT_NAME, OUTPUT_NAMES, load_checkpoint


def input_shape(board_size):
    return NUM_INPUT_CHANNELS, board_size, board_size


def output_widths(board_size):
    actions = len(Action) * board_size**2
    return dict(zip(OUTPUT_NAMES, (actions, actions, 1, 1)))


class OnnxBackend:
    def __init__(self, path, threads=2, *, board_size):
        self.board_size = validate_board_size(board_size)
        widths = output_widths(board_size)
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("CPU ONNX 推理需要安装 onnxruntime") from error

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as error:
            raise ValueError(f"无法加载 ONNX 模型 {path}：{error}") from error
        inputs = self.session.get_inputs()
        outputs = {output.name: output for output in self.session.get_outputs()}
        if (len(inputs) != 1 or inputs[0].name != INPUT_NAME or inputs[0].type != "tensor(float)"
                or tuple(inputs[0].shape[1:]) != input_shape(board_size)
                or isinstance(inputs[0].shape[0], int) and inputs[0].shape[0] != 1):
            raise ValueError(f"ONNX 模型须匹配 {board_size}×{board_size} 棋盘并支持单局推理")
        if outputs.keys() != widths.keys() or any(
            output.type != "tensor(float)" or len(output.shape) != 2 for output in outputs.values()
        ):
            raise ValueError("ONNX 模型须包含 policy、softpolicy、value 和 search_weight 输出")
        # The Torch exporter leaves the flattened policy widths symbolic.
        sample = self(torch.zeros(1, *input_shape(board_size)))
        if any(tuple(array.shape) != (1, widths[name]) for name, array in zip(OUTPUT_NAMES, sample)):
            raise ValueError("ONNX 输出尺寸与棋盘不一致")

    def __call__(self, boards):
        arrays = self.session.run(list(OUTPUT_NAMES), {INPUT_NAME: boards.numpy()})
        return tuple(torch.from_numpy(array) for array in arrays)


def export_onnx(model, output, *, board_size, verify=False):
    validate_board_size(board_size)
    output = Path(output)
    if output.suffix.lower() != ".onnx":
        raise ValueError("导出路径须使用 .onnx 后缀")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.stem}-", suffix=".onnx", delete=False) as file:
        temporary = Path(file.name)
    try:
        inputs = torch.zeros(1, *input_shape(board_size))
        with torch.no_grad():
            torch.onnx.export(
                model, inputs, str(temporary), opset_version=17, dynamo=False,
                input_names=[INPUT_NAME], output_names=list(OUTPUT_NAMES),
                dynamic_axes={name: {0: "batch"} for name in (INPUT_NAME, *OUTPUT_NAMES)},
            )
            if verify:
                backend = OnnxBackend(temporary, board_size=board_size)
                # Check a single-board opening and a two-board batch with piece/stock signals.
                positions = torch.zeros(2, *input_shape(board_size))
                middle = board_size // 2
                positions[1, 0, middle, middle] = 1
                positions[1, 3, middle - 1, middle + 1] = 1
                positions[1, 7] = 1 / board_size**2
                for batch in (inputs, positions):
                    for actual, expected in zip(backend(batch), model(batch)):
                        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def export_checkpoint(checkpoint, output=None, *, board_size=DEFAULT_BOARD_SIZE):
    checkpoint = Path(checkpoint)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    destination = output or checkpoint.with_suffix(f".{board_size}x{board_size}.onnx")
    return export_onnx(load_checkpoint(checkpoint), destination, board_size=board_size, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将 pi 子棋 PyTorch 权重导出为 CPU 可用的 ONNX")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--board-size", type=int, default=DEFAULT_BOARD_SIZE, help="导出的棋盘边长")
    args = parser.parse_args()
    path = export_checkpoint(args.checkpoint, args.output, board_size=args.board_size)
    print(f"已导出并校验：{path}")
