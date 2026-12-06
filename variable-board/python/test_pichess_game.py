import unittest

from pichess_game import Action, Board, DEFAULT_BOARD_SIZE, Piece, Player, Result, boards_to_tensor_data


SQUARES = DEFAULT_BOARD_SIZE**2


class PiChessRulesTest(unittest.TestCase):
    def play(self, board, *moves):
        for kind, square in moves:
            board = board.play(kind.at(square, board.size))
        return board

    def test_initial_moves_and_cut_inventory(self):
        board = Board.initial()
        initial_mask = list(board.legal_mask())
        self.assertEqual(initial_mask[:SQUARES], [1] * SQUARES)
        self.assertFalse(any(initial_mask[SQUARES:]))
        self.assertEqual([list(stock) for stock in board.stock], [[0, 0], [0, 0]])
        with self.assertRaises(ValueError):
            board.play(Action.PLACE_SMALL.at(0, DEFAULT_BOARD_SIZE))
        with self.assertRaises(ValueError):
            board.play(Action.KEEP_LARGE.at(0, DEFAULT_BOARD_SIZE))

        board = self.play(board, (Action.PLACE_WHOLE, 0), (Action.PLACE_WHOLE, 40))
        # Black cuts White's whole piece. White gets the removed small piece.
        after_cut = board.play(Action.KEEP_LARGE.at(40, DEFAULT_BOARD_SIZE))
        self.assertEqual(board.piece_at(40), (Player.WHITE, Piece.WHOLE))
        self.assertEqual(after_cut.piece_at(40), (Player.WHITE, Piece.LARGE))
        self.assertEqual(after_cut.turn, Player.WHITE)
        self.assertEqual([list(stock) for stock in after_cut.stock], [[0, 0], [1, 0]])
        with self.assertRaises(ValueError):
            after_cut.play(Action.KEEP_SMALL.at(40, DEFAULT_BOARD_SIZE))
        with self.assertRaises(ValueError):
            after_cut.play(Action.PLACE_LARGE.at(41, DEFAULT_BOARD_SIZE))

        # White can now spend that small piece, and Black can cut its own whole piece.
        after_place = after_cut.play(Action.PLACE_SMALL.at(41, DEFAULT_BOARD_SIZE))
        self.assertEqual(after_place.piece_at(41), (Player.WHITE, Piece.SMALL))
        self.assertEqual(list(after_place.stock[Player.WHITE]), [0, 0])
        board = after_place.play(Action.KEEP_SMALL.at(0, DEFAULT_BOARD_SIZE))
        self.assertEqual(board.piece_at(0), (Player.BLACK, Piece.SMALL))
        self.assertEqual(list(board.stock[Player.BLACK]), [0, 1])

    def test_self_cut_wins_in_all_four_directions(self):
        black_lines = ((0, 1, 2, 3), (0, 9, 18, 27), (0, 10, 20, 30), (8, 16, 24, 32))
        white_fill = (80, 78, 76, 74)
        for line in black_lines:
            with self.subTest(line=line):
                board = Board.initial()
                for black, white in zip(line, white_fill):
                    board = self.play(board, (Action.PLACE_WHOLE, black), (Action.PLACE_WHOLE, white))
                self.assertEqual(board.outcome, Result.IN_PROGRESS)
                board = board.play(Action.KEEP_SMALL.at(line[1], DEFAULT_BOARD_SIZE))
                self.assertEqual(board.outcome, Result.BLACK_WIN)
                self.assertEqual((board.winning_start, board.winning_end), (line[0], line[-1]))
                self.assertFalse(any(board.legal_mask()))
                with self.assertRaises(ValueError):
                    board.play(Action.PLACE_WHOLE.at(40, DEFAULT_BOARD_SIZE))

    def test_overlong_run_and_mixed_exact_win_after_opponent_cut(self):
        board = Board.initial()
        for black, white in zip(range(4), (80, 78, 76, 74)):
            board = self.play(board, (Action.PLACE_WHOLE, black), (Action.PLACE_WHOLE, white))
        board = self.play(board, (Action.PLACE_WHOLE, 4), (Action.KEEP_SMALL, 0))
        self.assertEqual(board.outcome, Result.IN_PROGRESS)
        # White's next cut creates two small + one large + two whole for Black.
        board = self.play(board, (Action.KEEP_SMALL, 1), (Action.KEEP_LARGE, 2))
        self.assertEqual(board.outcome, Result.BLACK_WIN)
        self.assertEqual((board.winning_start, board.winning_end), (0, 4))

    def test_fragment_placement_wins_with_gap_and_opposing_end(self):
        board = self.play(
            Board.initial(),
            (Action.PLACE_WHOLE, 0), (Action.PLACE_WHOLE, 4),
            (Action.PLACE_WHOLE, 1), (Action.PLACE_WHOLE, 80),
            (Action.PLACE_WHOLE, 3), (Action.PLACE_WHOLE, 78),
            (Action.PLACE_WHOLE, 40), (Action.KEEP_LARGE, 40),
        )
        self.assertEqual(board.outcome, Result.IN_PROGRESS)
        board = board.play(Action.PLACE_SMALL.at(2, DEFAULT_BOARD_SIZE))
        self.assertEqual(board.outcome, Result.BLACK_WIN)
        self.assertEqual((board.winning_start, board.winning_end), (0, 3))

    def test_full_board_remains_playable_until_last_whole_is_cut(self):
        board = Board.initial()
        for square in range(SQUARES):
            board = board.play(Action.PLACE_WHOLE.at(square, DEFAULT_BOARD_SIZE))
        self.assertEqual(board.outcome, Result.IN_PROGRESS)
        self.assertEqual(sum(board.legal_mask()), 2 * SQUARES)
        for square in range(SQUARES):
            board = board.play(Action.KEEP_LARGE.at(square, DEFAULT_BOARD_SIZE))
        self.assertEqual(board.outcome, Result.DRAW)
        self.assertFalse(any(board.legal_mask()))

    def test_minimum_and_maximum_size_win_and_action_encoding(self):
        for size in (4, 25):
            with self.subTest(size=size):
                board = Board.initial(size)
                self.assertEqual(board.open_or_whole, size**2)
                self.assertEqual(len(board.legal_mask()), 5 * size**2)
                self.assertEqual(sum(board.legal_mask()), size**2)
                black_line = range(size**2 - 4, size**2)
                for black, white in zip(black_line, (0, 1, 2, 3)):
                    board = self.play(board, (Action.PLACE_WHOLE, black), (Action.PLACE_WHOLE, white))
                board = self.play(board, (Action.KEEP_SMALL, black_line[-1]))
                self.assertEqual(board.outcome, Result.BLACK_WIN)
                self.assertEqual((board.winning_start, board.winning_end), (black_line[0], black_line[-1]))

    def test_board_tensor_layout_by_size(self):
        for size in (4, 9, 25):
            with self.subTest(size=size):
                board = Board.initial(size)
                last = board.squares - 1
                moved = self.play(board, (Action.PLACE_WHOLE, last))
                data = boards_to_tensor_data([board, moved])
                self.assertEqual(len(data), 20 * board.squares)
                self.assertEqual(data[13 * board.squares + last], 1)
        with self.assertRaises(ValueError):
            boards_to_tensor_data([Board.initial(4), Board.initial(25)])

    def test_batch_tensor_uses_the_current_players_perspective(self):
        board = self.play(
            Board.initial(),
            (Action.PLACE_WHOLE, 0), (Action.PLACE_WHOLE, 40), (Action.KEEP_LARGE, 40),
        )
        data = boards_to_tensor_data([Board.initial(), board])
        self.assertFalse(any(data[:10 * SQUARES]))
        planes = data[10 * SQUARES:]
        self.assertEqual(planes[2 * SQUARES + 40], 1)  # White's large piece
        self.assertEqual(planes[3 * SQUARES], 1)  # Black's whole piece
        self.assertAlmostEqual(planes[6 * SQUARES], 1 / SQUARES)
        self.assertEqual(sum(planes[:6 * SQUARES]), 2)


if __name__ == "__main__":
    unittest.main()
