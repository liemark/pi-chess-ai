import ctypes as C
from functools import lru_cache
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from pichess_game import Action, Board, validate_board_size
from pichess_model import encode_boards
from pichess_training_config import size_batch_limit


@lru_cache(maxsize=None)
def symmetry_maps(board_size):
    grid = np.arange(board_size**2).reshape(board_size, board_size)
    transforms = [np.rot90(grid, k) for k in range(4)]
    return np.stack([pos.flatten() for pos in transforms + [np.fliplr(pos) for pos in transforms]])


class Muon(torch.optim.Optimizer):
    """The Popucom optimizer for matrix parameters."""

    def __init__(self, params, lr, weight_decay):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, decay = group["lr"], group["weight_decay"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(param)
                moment = state["momentum"].mul_(0.95).add_(param.grad)
                rows, cols = moment.shape
                matrix = moment if rows <= cols else moment.T
                x = matrix.to(torch.bfloat16 if param.is_cuda else torch.float32)
                x = x / (x.norm() + 1e-7)
                for _ in range(5):
                    gram = x @ x.T
                    product = gram @ x
                    x = 3.4445 * x - 4.775 * product + 2.0315 * (gram @ product)
                update = x if rows <= cols else x.T
                param.mul_(1 - lr * decay).add_(update.to(param.dtype), alpha=-lr * 0.2 * max(rows, cols)**0.5)


def training_batches(path, batch_size, random, first_row=0):
    with np.load(path, allow_pickle=False) as data:
        board_size = validate_board_size(int(data["board_size"].item()))
        positions = data["boards"].reshape(-1, C.sizeof(Board))
        offsets, actions, probabilities, values = (
            data[key] for key in ("offsets", "actions", "probabilities", "values")
        )
        short_values = data["short_values"]
        if short_values.shape != values.shape or not np.isfinite(short_values).all():
            raise ValueError(f"短期价值标签不兼容：{path}")
    squares = board_size**2
    action_count = len(Action) * squares
    symmetries = symmetry_maps(board_size)
    batch_size = size_batch_limit(batch_size, board_size, training=True)
    order = random.permutation(len(values) - first_row) + first_row
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        count = len(rows)
        boards = (Board * count).from_buffer_copy(positions[rows])
        if boards[0].size != board_size:
            raise ValueError(f"样本棋盘尺寸与文件记录不一致：{path}")
        inputs = encode_boards(boards).numpy().reshape(count, -1, squares)
        policies = np.zeros((count, action_count), dtype=np.float32)
        for index, row in enumerate(rows):
            items = slice(offsets[row], offsets[row + 1])
            policies[index, actions[items]] = probabilities[items]
        mapping = symmetries[random.integers(8, size=count)][:, None, :]
        inputs = np.take_along_axis(inputs, mapping, axis=2)
        policies = np.take_along_axis(policies.reshape(count, -1, squares), mapping, axis=2)
        yield (
            torch.from_numpy(inputs.reshape(count, -1, board_size, board_size)),
            torch.from_numpy(policies.reshape(count, action_count)),
            torch.from_numpy(values[rows, None].astype(np.float32)),
            torch.from_numpy(short_values[rows, None].astype(np.float32)),
        )


def train(model, shards, options, seed, check_stop, report=None, *, epoch_end=None, lr_schedule=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).train()
    matrices = [param for param in model.parameters() if param.ndim == 2]
    other = [param for param in model.parameters() if param.ndim != 2]
    optimizers = (Muon(matrices, options.lr, options.weight_decay),
                  torch.optim.AdamW(other, lr=options.lr, weight_decay=options.weight_decay))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    random = np.random.default_rng(seed)
    metrics = []
    step = 0
    last_report = 0.0

    def measure(totals, samples):
        if not samples:
            raise RuntimeError("训练样本为空")
        values = (totals / samples).tolist()
        if not all(np.isfinite(values)):
            raise RuntimeError("出现非有限损失")
        return dict(zip(("loss", "policy", "softpolicy", "value", "short_value", "short_error"), values), samples=samples)

    def update(count):
        # Give each position equal weight, including the final partial update.
        correction = options.batch_size / count
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(correction)
        for optimizer in optimizers:
            scaler.step(optimizer)
            optimizer.zero_grad(set_to_none=True)
        scaler.update()

    for epoch in range(options.epochs):
        if lr_schedule is not None:
            rate = lr_schedule(epoch)
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = rate
        totals = torch.zeros(6, device=device)
        samples = 0
        pending = 0
        for index in random.permutation(len(shards)):
            shard, first_row = shards[index]
            for batch in training_batches(shard, options.batch_size, random, first_row):
                check_stop()
                states, target_policy, target_value, short_target = (x.to(device) for x in batch)
                relative = target_policy / target_policy.amax(dim=1, keepdim=True)
                soft_target = relative.pow(1 / options.soft_policy_temperature)
                soft_target /= soft_target.sum(dim=1, keepdim=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    policy, softpolicy, value, short, error = model(states, auxiliary=True)
                    p_loss = F.cross_entropy(policy, target_policy)
                    s_loss = F.cross_entropy(softpolicy, soft_target)
                    v_loss = F.mse_loss(value, target_value)
                    short_loss = F.mse_loss(short, short_target)
                    error_loss = F.smooth_l1_loss(error, (short.detach() - short_target).square())
                    loss = (options.policy_weight * p_loss + options.soft_policy_weight * s_loss
                            + options.value_weight * v_loss + short_loss + error_loss)
                count = len(states)
                scaler.scale(loss * (count / options.batch_size)).backward()
                pending += count
                if pending >= options.batch_size:
                    update(pending)
                    pending = 0
                totals += torch.stack((loss, p_loss, s_loss, v_loss, short_loss, error_loss)).detach() * len(states)
                samples += len(states)
                step += 1
                now = monotonic()
                if report is not None and now - last_report >= 0.8:
                    report(epoch + 1, step, measure(totals, samples))
                    last_report = now
        if pending:
            update(pending)
        stats = measure(totals, samples)
        stats["short_samples"] = samples
        model.uncertainty_ready.fill_(True)
        metrics.append(stats)
        if epoch_end is not None:
            epoch_end(epoch + 1, stats)
        if report is not None:
            report(epoch + 1, step, stats)
            last_report = monotonic()
        print(f"  Epoch {epoch + 1}/{options.epochs}，{samples} 样本，loss {stats['loss']:.4f}，"
              f"policy {stats['policy']:.4f}，softpolicy {stats['softpolicy']:.4f}，value {stats['value']:.4f}，"
              f"短期价值 {stats['short_value']:.4f}，不确定度误差 {stats['short_error']:.4f}",
              flush=True)
    return model.eval(), metrics
