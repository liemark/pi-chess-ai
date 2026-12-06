from dataclasses import dataclass, field
import gzip
import json
from time import monotonic

import numpy as np

from pichess_game import Board, Result, coordinate, decode_action
from pichess_search import SearchBatch


@dataclass
class Game:
    game_id: int
    random: np.random.Generator
    board: Board
    moves: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    budget: int = 0

    def record(self, simulations, action, policy, deep):
        if simulations == deep:
            support = np.flatnonzero(policy).astype(np.uint16)
            self.samples.append((self.board, support, policy[support]))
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
                game.record(game.budget, action, policy, deep)
                if game.board.outcome != Result.IN_PROGRESS:
                    completed.append(index)
                else:
                    start_ply(search, index, game)

            if not rows and not moved:
                raise RuntimeError("自对弈调度停滞")
            finished_games = []
            positions += sum(len(active[index].samples) for index in completed)
            if next_game is not None and position_limit and positions >= position_limit:
                next_game = None
                inference["stop_positions"] = positions
                inference["in_flight_at_target"] = len(active) - len(completed)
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


def save_wave(directory, games, generation, wave):
    """Publish the complete records and sparse training targets together."""
    board_size = games[0].board.size
    if any(game.board.size != board_size for game in games):
        raise ValueError("每批保存的棋谱须使用同一棋盘边长")
    staged = directory.with_name("." + directory.name + ".tmp")
    staged.mkdir(exist_ok=True)
    with gzip.open(staged / "games.jsonl.gz", "wt", encoding="utf-8") as file:
        for game in games:
            record = game.game_record()
            record.update({"format": 3, "generation": generation, "wave": wave, "game": game.game_id})
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    positions, rows, probabilities, values = [], [], [], []
    offsets = [0]
    for game in games:
        winner = game.board.outcome.winner
        for board, actions, policy in game.samples:
            positions.append(bytes(board))
            rows.append(actions)
            probabilities.append(policy)
            offsets.append(offsets[-1] + len(actions))
            values.append(0 if winner is None else (1 if winner == board.turn else -1))
    np.savez_compressed(
        staged / "samples.npz",
        board_size=np.uint8(board_size),
        boards=np.frombuffer(b"".join(positions), dtype=np.uint8),
        offsets=np.array(offsets, dtype=np.int32),
        actions=np.concatenate(rows) if rows else np.empty(0, dtype=np.uint16),
        probabilities=np.concatenate(probabilities) if probabilities else np.empty(0, dtype=np.float32),
        values=np.array(values, dtype=np.int8),
    )
    counts = {outcome.name.lower(): sum(game.board.outcome == outcome for game in games)
              for outcome in (Result.BLACK_WIN, Result.WHITE_WIN, Result.DRAW)}
    counts["board_size"] = board_size
    counts["positions"] = len(positions)
    counts["game_ids"] = [game.game_id for game in games]
    (staged / "stats.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    staged.replace(directory)
    return counts
