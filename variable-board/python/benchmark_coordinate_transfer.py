"""Compare coordinate scales with one attention layer shared across board sizes."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from benchmark_attention import SingleCoordinateAttention, evaluation_rows, game_dataset, select_waves, validation
from pichess_train import train
from pichess_training_config import read_settings


TRAIN_SIZES = (9, 16, 25)
UNSEEN_SIZES = (4, 8, 13, 20, 24)
SIZES = sorted((*TRAIN_SIZES, *UNSEEN_SIZES))


@torch.inference_mode()
def paired_differences(models, splits, options):
    weights = [options.policy_weight, options.soft_policy_weight, options.value_weight]
    records = {}
    for size, (_, validation_shards, split) in splits.items():
        counts = np.array([game["positions"] for game in split["validation"]["games"]])
        order = np.random.default_rng(options.seed).permutation(counts.sum())
        sums = {}
        for mode, model in models.items():
            rows = torch.cat(list(evaluation_rows(model, validation_shards, options, options.seed))).cpu().numpy()
            losses = np.empty(len(rows))
            losses[order] = rows @ weights
            sums[mode] = np.add.reduceat(losses, np.r_[0, counts.cumsum()[:-1]])
        samples = np.random.default_rng(options.seed + 1).integers(len(counts), size=(4000, len(counts)))
        pairs = [tuple(sums)] if len(sums) == 2 else [("centered", "four"), ("centered", "six"), ("four", "six")]
        contrasts = {}
        for baseline, candidate in pairs:
            delta = sums[candidate] - sums[baseline]
            draws = delta[samples].sum(axis=1) / counts[samples].sum(axis=1)
            contrasts[f"{candidate}_minus_{baseline}"] = dict(
                delta=float(delta.sum() / counts.sum()), ci95=np.quantile(draws, (0.025, 0.975)).tolist())
        records[size] = next(iter(contrasts.values())) if len(pairs) == 1 else contrasts
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--train-games", type=int, default=128)
    parser.add_argument("--validation-games", type=int, default=64)
    coordinates = parser.add_mutually_exclusive_group()
    coordinates.add_argument("--four-directions", action="store_true")
    coordinates.add_argument("--six-directions", action="store_true")
    parser.add_argument("--split-source", type=Path)
    args = parser.parse_args()
    if min(args.train_games, args.validation_games) < 1 or args.epochs < 3:
        parser.error("positive game counts and at least three epochs are required")
    torch.set_num_threads(4)
    options = SimpleNamespace(**(read_settings() | {"epochs": args.epochs, "batch_size": 128}))
    waves = select_waves(args.replay)
    splits = {}
    for size in SIZES:
        directory = (args.split_source or args.output) / f"size-{size}"
        if args.split_source:
            split = json.loads((directory / "game-split.json").read_text(encoding="utf-8"))
            training = [(directory / "games-train.npz", 0)] if size in TRAIN_SIZES else []
            splits[size] = training, [(directory / "games-validation.npz", 0)], split
        else:
            directory.mkdir(parents=True, exist_ok=True)
            splits[size] = game_dataset(waves[size], directory, args.train_games if size in TRAIN_SIZES else 0,
                                        args.validation_games, options.seed)
    training_shards = [shard for training, _, _ in splits.values() for shard in training]
    offset = args.epochs // 2
    report = dict(train_sizes=TRAIN_SIZES, unseen_sizes=UNSEEN_SIZES, epochs=args.epochs, seed=options.seed,
                  splits={size: {name: dict(positions=part["positions"], games=len(part["games"]))
                                 for name, part in split.items()} for size, (_, _, split) in splits.items()})
    models = {}

    def learning_rate(epoch):
        phase = max(0, epoch - offset) / max(1, args.epochs - 1 - offset)
        return options.lr * (0.05 + 0.95 * (1 + math.cos(math.pi * phase)) / 2)

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "results.json"
    with patch("pichess_train.size_batch_limit", new=lambda limit, _size, **_kwargs: limit):
        modes, channels = ("normalized", "centered"), 2
        if args.four_directions:
            modes, channels = ("centered", "four"), 4
        if args.six_directions:
            modes, channels = ("centered", "four", "six"), 6
        for mode in modes:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(options.seed)
                model = SingleCoordinateAttention(TRAIN_SIZES[0], mode,
                                                  coordinate_channels=channels).cuda()
            history = {}

            def evaluate(epoch, _stats):
                if epoch % 10 and epoch != args.epochs:
                    return
                model.eval()
                history[epoch] = {size: validation(model, shards, options, options.seed)
                                  for size, (_, shards, _) in splits.items()}
                model.train()
                print(json.dumps(dict(mode=mode, epoch=epoch,
                                      validation={size: metrics["loss"] for size, metrics in history[epoch].items()})),
                      flush=True)

            model, _ = train(model, training_shards, options, options.seed, lambda: None,
                             epoch_end=evaluate, lr_schedule=learning_rate)
            report[mode] = dict(validation=history, train={size: validation(model, splits[size][0], options, options.seed)
                                                           for size in TRAIN_SIZES})
            models[mode] = model
            torch.save(model.state_dict(), args.output / f"{mode}.pt")
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["paired"] = paired_differences(models, splits, options)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
