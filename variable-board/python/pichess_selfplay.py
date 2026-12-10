from collections import deque
from dataclasses import dataclass, field
from itertools import count, islice
from math import ceil
from time import monotonic

import numpy as np

from pichess_game import Board, Result, coordinate, decode_action
from pichess_replay import write_wave_archive
from pichess_search import SearchBatch
from pichess_training_config import size_batch_limit


@dataclass
class Game:
    game_id: int
    random: np.random.Generator
    board: Board
    moves: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    budget: int = 0
    root_values: list = field(default_factory=list)

    def record(self, simulations, action, policy, deep, root_value):
        self.root_values.append(root_value)
        if simulations == deep:
            support = np.flatnonzero(policy).astype(np.uint16)
            self.samples.append((self.board, support, policy[support], len(self.moves)))
        kind, square = decode_action(action, self.board.size)
        self.moves.append({"at": coordinate(square, self.board.size), "action": kind.name.lower(), "simulations": simulations})
        self.board = self.board.play(action)

    def game_record(self):
        winner = self.board.outcome.winner
        return {
            "board_size": self.board.size,
            "moves": self.moves,
            "result": self.board.outcome.name.lower(),
            "winning_line": (
                [coordinate(square, self.board.size) for square in (self.board.winning_start, self.board.winning_end)]
                if winner is not None else None
            ),
            "stock": {"black": list(self.board.stock[0]), "white": list(self.board.stock[1])},
        }


def selfplay_groups(game_ids, board_sizes, weights, parallel, seed):
    """Group deterministically assigned games using a bounded window of pending IDs."""
    ids = iter(game_ids)
    lookahead = parallel * len(board_sizes)
    limits = {size: size_batch_limit(parallel, size) for size in board_sizes}
    total = sum(weights)
    probabilities = [weight / total for weight in weights] if weights else None
    queues = {}
    buffered = 0

    while True:
        for game_id in islice(ids, lookahead - buffered):
            rng = np.random.default_rng(np.random.SeedSequence([seed, game_id, 1]))
            if probabilities is None:
                index = rng.integers(len(board_sizes))
            else:
                index = rng.choice(len(board_sizes), p=probabilities)
            size = board_sizes[index]
            queues.setdefault(size, deque()).append(game_id)
            buffered += 1
        if not queues:
            return

        # Serve the oldest queued game, with a small reserve to refill freed slots.
        size = min(queues, key=lambda size: queues[size][0])
        queue = queues[size]
        limit = limits[size]
        count = min(len(queue), limit + limit // 4)
        group = [queue.popleft() for _ in range(count)]
        buffered -= count
        if not queue:
            del queues[size]
        yield size, group, min(limit, count)


@dataclass
class SizeHistory:
    positions: int = 0
    games: float = 0
    timed_games: float = 0
    seconds: float = 0

    def add(self, stats, take=None):
        positions = stats["positions"]
        used = positions if take is None else take
        fraction = used / positions if positions else 1.0
        games = len(stats["game_ids"]) * fraction
        self.positions += used
        self.games += games
        if "selfplay_seconds" in stats:
            self.timed_games += games
            self.seconds += stats["selfplay_seconds"] * fraction

    def group_length(self, slots, target):
        # Refill a slot several times before paying the cost of draining it.
        if not self.positions:
            return 6 * slots
        games = target * self.games / self.positions
        if self.seconds > 0:
            games = min(games, 1200 * self.timed_games / self.seconds)
        return min(16 * slots, max(6 * slots, ceil(games)))


def position_groups(sizes, weights, parallel, seed, saved, history, goal):
    """Assign a long stint to the largest deficit in cumulative deep positions."""
    weights = dict(zip(sizes, weights or [1] * len(sizes)))
    order = np.random.default_rng(seed).permutation(sizes).tolist()
    # Disjoint streams let a paused generation reuse the unsaved IDs of each size.
    streams = {size: count(i + 1, len(sizes)) for i, size in enumerate(sizes)}
    while True:
        horizon = sum(history[n].positions for n in sizes) + goal / 3
        deficits = {n: horizon * weights[n] / sum(weights.values()) - history[n].positions for n in sizes}
        size = max(order, key=deficits.get)
        capacity = size_batch_limit(parallel, size)
        target = min(goal, max(goal / 3, deficits[size]))
        length = history[size].group_length(capacity, target)
        ids = (i for i in streams[size] if i not in saved)
        yield size, list(islice(ids, length)), capacity


def selfplay_games(backend, game_ids, board_size, parallel, shallow, deep, seed, inference,
                   opening_moves=10, position_limit=0, deep_probability=0.5, stop=None):
    """Refill each finished search slot and yield completed games to the record writer."""
    queue = iter(game_ids)
    next_game = next(queue, None)
    active = {}
    started = finished = positions = 0
    progress_time = monotonic()
    inference.update({
        "slots": parallel, "batches": 0, "positions": 0, "full_batches": 0,
        "peak_batch": 0, "refills": 0, "queued_batches": 0, "queued_positions": 0,
    })

    def start_ply(search, index, game):
        game.budget = deep if game.random.random() < deep_probability else shallow
        search.start(index, game.board, game.budget, noise=True)

    def schedule(search, index):
        nonlocal started, next_game
        if next_game is None:
            return
        game_id = next_game
        next_game = next(queue, None)
        seeds = np.random.SeedSequence([seed, game_id]).generate_state(2)
        game = Game(game_id, np.random.default_rng(seeds[0]), Board.initial(board_size))
        search.seed(index, int(seeds[1]))
        start_ply(search, index, game)
        active[index] = game
        started += 1

    with SearchBatch(parallel, board_size, seed) as search:
        for index in range(parallel):
            schedule(search, index)
        capacity = len(active)
        inference["slots"] = capacity

        while active and (stop is None or not stop()):
            rows = search.step(backend)
            if rows:
                inference["batches"] += 1
                inference["positions"] += rows
                inference["full_batches"] += int(rows == capacity)
                inference["peak_batch"] = max(inference["peak_batch"], rows)
                if next_game is not None:
                    inference["queued_batches"] += 1
                    inference["queued_positions"] += rows
            completed = []
            moved = False
            for index, game in active.items():
                policy = search.policy(index)
                if policy is None:
                    continue
                moved = True
                if len(game.moves) < opening_moves:
                    probabilities = policy.astype(np.float64)
                    probabilities /= probabilities.sum()
                    action = int(game.random.choice(len(policy), p=probabilities))
                else:
                    action = int(policy.argmax())
                game.record(game.budget, action, policy, deep, search.root_value(index))
                if game.board.outcome != Result.IN_PROGRESS:
                    completed.append(index)
                else:
                    start_ply(search, index, game)

            if not rows and not moved:
                raise RuntimeError("自对弈调度停滞")
            finished_games = []
            if (completed and next_game is not None and position_limit
                    and positions + sum(len(game.samples) for game in active.values()) >= position_limit):
                next_game = None
                inference["stop_positions"] = positions + sum(len(game.samples) for game in active.values())
                inference["in_flight_at_target"] = len(active) - len(completed)
            positions += sum(len(active[index].samples) for index in completed)
            for index in completed:
                game = active.pop(index)
                finished_games.append(game)
                finished += 1
                if next_game is not None:
                    schedule(search, index)
                    inference["refills"] += 1
                else:
                    search.start(index, game.board, 0)
            yield from finished_games
            now = monotonic()
            if now - progress_time >= 20 and active:
                average = inference["positions"] / max(1, inference["batches"])
                print(f"  自对弈已结束 {finished} 局，活跃 {len(active)} 局，"
                      f"已产出 {positions} 个深搜局面，平均推理批量 {average:.1f}", flush=True)
                progress_time = now
    inference.update(started_games=started, finished_games=finished, completed_positions=positions)


def save_wave(path, games, generation, wave, *, selfplay_seconds=None):
    """Publish the complete records and sparse training targets together."""
    board_size = games[0].board.size
    if any(game.board.size != board_size for game in games):
        raise ValueError("每批保存的棋谱须使用同一棋盘边长")
    positions, rows, probabilities, values = [], [], [], []
    short_values = []
    offsets = [0]
    for game in games:
        winner = game.board.outcome.winner
        # Root evaluations alternate perspective. Use the exact terminal result for the tail.
        short_value = 0.0 if winner is None else (1.0 if winner == game.board.turn else -1.0)
        targets = []
        for root_value in reversed(game.root_values):
            short_value = (root_value - 3 * short_value) / 4
            targets.append(short_value)
        for board, actions, policy, ply in game.samples:
            positions.append(bytes(board))
            rows.append(actions)
            probabilities.append(policy)
            offsets.append(offsets[-1] + len(actions))
            values.append(0 if winner is None else (1 if winner == board.turn else -1))
            short_values.append(targets[-1 - ply])
    arrays = dict(
        board_size=np.uint8(board_size),
        boards=np.frombuffer(b"".join(positions), dtype=np.uint8),
        offsets=np.array(offsets, dtype=np.int32),
        actions=np.concatenate(rows) if rows else np.empty(0, dtype=np.uint16),
        probabilities=np.concatenate(probabilities) if probabilities else np.empty(0, dtype=np.float32),
        values=np.array(values, dtype=np.int8),
        short_values=np.array(short_values, dtype=np.float32),
    )
    counts = {outcome.name.lower(): sum(game.board.outcome == outcome for game in games)
              for outcome in (Result.BLACK_WIN, Result.WHITE_WIN, Result.DRAW)}
    counts["board_size"] = board_size
    counts["positions"] = len(positions)
    if selfplay_seconds is not None:
        counts["selfplay_seconds"] = selfplay_seconds
    counts["game_ids"] = [game.game_id for game in games]
    records = (
        dict(game.game_record(), format=3, generation=generation, wave=wave, game=game.game_id)
        for game in games
    )
    write_wave_archive(path, records, arrays, counts)
    return counts
