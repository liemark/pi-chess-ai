"""Tkinter GUI for local and model-based pi chess games."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import filedialog, font, messagebox, simpledialog, ttk

from pichess_game import (
    Action, Board, DEFAULT_BOARD_SIZE, MAX_BOARD_SIZE, MIN_BOARD_SIZE, Piece, Player, Result,
    coordinate, decode_action,
)


BG = "#111a20"
PANEL = "#1d2a31"
PANEL_DIM = "#24343c"
TEXT = "#f4eddf"
MUTED = "#b1bbb8"
GOLD = "#f4c578"
WOOD = "#d8ad78"
GRID = "#795633"
FONT = "Microsoft YaHei UI"
PLAYER_NAMES = {Player.BLACK: "黑方", Player.WHITE: "白方"}
PIECE_LABELS = ("整子", "小片", "大片")
MASS_LABELS = ("1", "π−3", "4−π")
ACTION_LABELS = ("落整子", "落小片", "落大片", "切割留小片", "切割留大片")
ANALYSIS_LABELS = ("落整", "落小", "落大", "留小", "留大")
BOARD_ACTIONS = ("整", "小", "大", "留小", "留大")
MODES = {"双人对弈": None, "人机 · 执黑": Player.WHITE, "人机 · 执白": Player.BLACK}
PLACEMENTS = (Action.PLACE_WHOLE, Action.PLACE_SMALL, Action.PLACE_LARGE)
BACKENDS = {"auto": "自动", "onnx": "CPU ONNX", "trt": "TensorRT", "torch": "PyTorch"}
MAX_SIMULATIONS = 2**31 - 1


def draw_piece(canvas, x, y, radius, owner, piece, tag=None):
    fill, edge, shine = (
        ("#263138", "#10191f", "#536165")
        if owner == Player.BLACK
        else ("#f9eed9", "#b49a75", "#fff9ed")
    )
    extent = 360 * (math.pi - 3)
    shapes = {
        Piece.SMALL: (45 - extent / 2, extent),
        Piece.LARGE: (45 + extent / 2, 360 - extent),
    }
    tags = (tag,) if tag else ()
    for offset, shrink, color, outline in (
        (2, 0, "#aa794b", ""),
        (0, 0, fill, edge),
        (-1, radius * 0.21, shine, ""),
    ):
        size = radius - shrink
        bounds = (x - size, y + offset - size, x + size, y + offset + size)
        if piece == Piece.WHOLE:
            canvas.create_oval(*bounds, fill=color, outline=outline, width=1.25, tags=tags)
        else:
            start, sweep = shapes[piece]
            canvas.create_arc(
                *bounds, start=start, extent=sweep, style=tk.PIESLICE,
                fill=color, outline=outline, width=1.25, tags=tags,
            )


class SearchSettings(simpledialog.Dialog):
    def __init__(self, parent, simulations, analysis, backend, threads):
        self.settings = simulations, analysis, backend, threads
        super().__init__(parent, "思考设置")

    def body(self, master):
        simulations, analysis, backend, threads = self.settings
        self.fields = []
        for row, (label, value) in enumerate((
            ("人机每手模拟次数", simulations), ("分析每手模拟次数", analysis), ("CPU ONNX 线程数", threads)
        )):
            ttk.Label(master, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
            entry = ttk.Entry(master, width=16)
            entry.insert(0, str(value))
            entry.grid(row=row, column=1, sticky="ew", pady=4)
            self.fields.append(entry)
        ttk.Label(master, text="最新模型的推理后端").grid(row=3, column=0, sticky="w", padx=(0, 10), pady=4)
        self.backend = ttk.Combobox(master, values=tuple(BACKENDS.values()), state="readonly", width=14)
        self.backend.set(BACKENDS[backend])
        self.backend.grid(row=3, column=1, sticky="ew", pady=4)
        return self.fields[0]

    def buttonbox(self):
        buttons = ttk.Frame(self, padding=(4, 6))
        buttons.pack()
        ttk.Button(buttons, text="应用", command=self.ok).pack(side="left", padx=5)
        ttk.Button(buttons, text="取消", command=self.cancel).pack(side="left", padx=5)
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def validate(self):
        try:
            simulations, analysis, threads = (int(field.get()) for field in self.fields)
            if not all(1 <= value <= MAX_SIMULATIONS for value in (simulations, analysis, threads)):
                raise ValueError
        except ValueError:
            messagebox.showerror("思考设置", "模拟次数和线程数须为正整数。", parent=self)
            return False
        backend = next(key for key, name in BACKENDS.items() if name == self.backend.get())
        self.result = simulations, analysis, backend, threads
        return True


class PiChessGUI:
    def __init__(self, root, mode, source="auto", simulations=200, analysis_simulations=None,
                 backend="auto", onnx_threads=2, board_size=DEFAULT_BOARD_SIZE, run_dir=None):
        self.root = root
        self.size_selection = tk.IntVar(root, value=board_size)
        self.board = Board.initial(board_size)
        self.run_dir = run_dir
        self.history = []
        self.placement = Piece.WHOLE
        self.geometry = None
        self.model_player = None
        self.model_source = source
        self.model_name = ""
        self.simulations = simulations
        self.analysis_simulations = simulations if analysis_simulations is None else analysis_simulations
        self.model_backend = backend
        self.onnx_threads = onnx_threads
        self.analysis_enabled = False
        self.analysis_result = None
        self.analysis_job = None
        self.analysis_scope = tk.StringVar(root, value="当前格")
        self.analysis_hover = None
        self.analysis_pin = None
        self.analysis_groups = {}
        self.analysis_legal = ()
        self.analysis_fonts = {}
        self.ai_future = None
        self.ai_stop = None
        self.ai_poll = None
        self.export_poll = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.mode = tk.StringVar(value=mode)
        self.cut_menu = tk.Menu(root, tearoff=False, font=(FONT, 10))
        self._build()
        self._refresh()
        self._start_ai()

    def _build(self):
        self.root.title("π 子棋 · 可变棋盘")
        self.root.geometry("1060x755")
        self.root.minsize(820, 630)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Pi.TCombobox", padding=6, font=(FONT, 11))
        style.map("Pi.TCombobox", fieldbackground=[("readonly", PANEL_DIM)],
                  foreground=[("readonly", TEXT)], selectbackground=[("readonly", PANEL_DIM)],
                  selectforeground=[("readonly", TEXT)])

        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=25, pady=(17, 11))
        tk.Label(header, text="π", font=("Georgia", 33, "bold"), fg=GOLD, bg=BG).pack(side="left")
        tk.Label(header, text="可变棋盘", font=(FONT, 22, "bold"), fg=TEXT, bg=BG).pack(side="left", padx=(9, 0))
        self.status = tk.Label(header, font=(FONT, 14, "bold"), fg=GOLD, bg=BG)
        self.status.pack(side="right", pady=(8, 0))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 22))
        sidebar = tk.Frame(body, bg=PANEL, padx=16, pady=15, width=320)
        sidebar.pack(side="right", fill="y", padx=(16, 0))
        sidebar.pack_propagate(False)
        self.canvas = tk.Canvas(body, bg=BG, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self._draw_board())
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Button-3>", self._pin_analysis)
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Leave>", self._leave_board)

        game_options = tk.Frame(sidebar, bg=PANEL)
        game_options.pack(fill="x")
        game_options.columnconfigure(0, weight=1)
        mode_box = ttk.Combobox(game_options, values=tuple(MODES), textvariable=self.mode,
                               state="readonly", style="Pi.TCombobox", width=13, font=(FONT, 11))
        mode_box.grid(row=0, column=0, sticky="ew")
        mode_box.bind("<<ComboboxSelected>>", lambda _: self.new_game())
        tk.Label(game_options, text="边长", bg=PANEL, fg=TEXT, font=(FONT, 9)).grid(row=0, column=1, padx=(8, 4))
        sizes = ttk.Combobox(
            game_options, values=tuple(range(MIN_BOARD_SIZE, MAX_BOARD_SIZE + 1)),
            textvariable=self.size_selection, state="readonly", style="Pi.TCombobox",
            font=(FONT, 11), width=7, justify="center",
        )
        sizes.grid(row=0, column=2)
        sizes.bind("<<ComboboxSelected>>", lambda _: self.new_game())
        self.model_label = tk.Label(sidebar, bg=PANEL, fg=MUTED, font=(FONT, 9), anchor="w")

        self.stock_cards = tk.Frame(sidebar, bg=PANEL)
        self.stock_cards.pack(fill="x", pady=(12, 0))
        self.stocks = {}
        self.compact_stock = tk.Frame(sidebar, bg=PANEL)
        self.stock_lines = {}
        for owner in Player:
            line = tk.Label(self.compact_stock, bg=PANEL, fg=TEXT, font=(FONT, 9), anchor="w")
            line.pack(fill="x")
            self.stock_lines[owner] = line
            card = tk.Frame(self.stock_cards, bg=PANEL_DIM, padx=10, pady=7)
            card.pack(fill="x", pady=(0, 7))
            label = tk.Label(card, text=PLAYER_NAMES[owner], bg=PANEL_DIM, fg=TEXT, font=(FONT, 10, "bold"))
            label.pack(anchor="w")
            tray = tk.Canvas(card, height=42, bg=PANEL_DIM, highlightthickness=0)
            tray.pack(fill="x", pady=(1, 0))
            for piece in Piece:
                x = 15 + int(piece) * 82
                draw_piece(tray, x, 12, 10, owner, piece)
                tray.create_text(x + 15, 12, text=PIECE_LABELS[piece], anchor="w",
                                 fill=TEXT, font=(FONT, 9))
            counts = [tray.create_text(15 + int(piece) * 82, 32, text="", anchor="w",
                                       fill=MUTED, font=(FONT, 9)) for piece in Piece]
            self.stocks[owner] = label, tray, counts

        self.placement_title = tk.Label(sidebar, text="选择落子", font=(FONT, 10, "bold"), fg=TEXT, bg=PANEL)
        self.placement_title.pack(anchor="w", pady=(8, 5))
        choices = self.choices = tk.Frame(sidebar, bg=PANEL)
        choices.pack(fill="x")
        self.placement_buttons = []
        for piece in Piece:
            button = self._button(choices, f"{PIECE_LABELS[piece]}\n{MASS_LABELS[piece]}",
                                  lambda p=piece: self._select_placement(p))
            button.pack(side="left", fill="x", expand=True, padx=(0, 4) if piece != Piece.LARGE else 0)
            self.placement_buttons.append(button)

        self.hint = tk.Label(sidebar, text="", justify="left", wraplength=255, anchor="w",
                             fg=MUTED, bg=PANEL, font=(FONT, 9))
        self.hint.pack(fill="x", pady=(12, 5))
        self.last_move = tk.Label(sidebar, anchor="w", justify="left", wraplength=255,
                                  fg=TEXT, bg=PANEL, font=(FONT, 9))

        controls = self.controls = tk.Frame(sidebar, bg=PANEL)
        controls.pack(side="bottom", fill="x")
        settings = tk.Frame(controls, bg=PANEL)
        settings.pack(fill="x", pady=(0, 5))
        self.model_button = self._button(settings, "模型 ▾", self._open_model_menu)
        self.model_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self._button(settings, "思考设置", self._configure_search).pack(side="left", fill="x", expand=True)
        self.model_menu = tk.Menu(self.root, tearoff=False, font=(FONT, 10))
        self.model_menu.add_command(label="加载模型", command=self._load_model_file)
        self.model_menu.add_command(label="使用最新一代", command=lambda: self._set_model_source("auto"))
        self.model_menu.add_command(label="导出 ONNX", command=self._export_onnx)
        game_buttons = tk.Frame(controls, bg=PANEL)
        game_buttons.pack(fill="x")
        self.undo_button = self._button(game_buttons, "悔棋", self.undo)
        self.undo_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self._button(game_buttons, "新开一局", self.new_game).pack(side="left", fill="x", expand=True)
        self.analysis_button = self._button(game_buttons, "分析局面", self._toggle_analysis)
        self.analysis_button.pack(side="left", fill="x", expand=True, padx=(5, 0))
        self.last_move.pack(fill="x")

        self.analysis_panel = tk.Frame(sidebar, bg=PANEL)
        self.analysis_caption = tk.Label(self.analysis_panel, bg=PANEL, fg=GOLD, anchor="w",
                                         font=(FONT, 9), wraplength=275, justify="left")
        self.analysis_caption.pack(fill="x")
        scope_row = tk.Frame(self.analysis_panel, bg=PANEL)
        scope_row.pack(fill="x", pady=(3, 3))
        scope = ttk.Combobox(scope_row, values=("当前格", "全部候选"), textvariable=self.analysis_scope,
                             state="readonly", width=8, font=(FONT, 9))
        scope.pack(side="left")
        scope.bind("<<ComboboxSelected>>", lambda _: self._show_analysis_rows())
        self.analysis_point = tk.Label(scope_row, bg=PANEL, fg=MUTED, anchor="w", font=(FONT, 9))
        self.analysis_point.pack(side="left", padx=8)
        style.configure("Pi.Treeview", background=PANEL_DIM, fieldbackground=PANEL_DIM,
                        foreground=TEXT, borderwidth=0, rowheight=23, font=(FONT, 9))
        style.configure("Pi.Treeview.Heading", font=(FONT, 9))
        self.analysis_table = ttk.Treeview(self.analysis_panel, columns=("move", "win", "visits"),
                                           show="headings", height=4, style="Pi.Treeview", selectmode="none")
        for key, title, width in (("move", "走法", 104), ("win", "估计胜率", 76), ("visits", "访问", 52)):
            self.analysis_table.heading(key, text=title)
            self.analysis_table.column(key, width=width, minwidth=38, anchor="center")
        scrollbar = ttk.Scrollbar(self.analysis_panel, orient="vertical", command=self.analysis_table.yview)
        scrollbar.pack(side="right", fill="y")
        self.analysis_table.configure(yscrollcommand=scrollbar.set)
        self.analysis_table.pack(side="left", fill="both", expand=True)
        self.analysis_table.tag_configure("recommended", foreground="#ffd176")
        self.analysis_table.tag_configure("unvisited", foreground=MUTED)

    def _button(self, parent, label, command):
        return tk.Button(parent, text=label, command=command, bg=PANEL_DIM, fg=TEXT, bd=0,
                         activebackground="#354c54", activeforeground=TEXT, disabledforeground="#889997",
                         relief="flat", font=(FONT, 10), cursor="hand2", padx=5, pady=6)

    @property
    def ai_color(self):
        return MODES[self.mode.get()]

    def _human_turn(self):
        return self.board.outcome == Result.IN_PROGRESS and self.board.turn != self.ai_color

    def _refresh(self):
        turn, result = self.board.turn, self.board.outcome
        if result.winner is not None:
            self.status.configure(text=f"{PLAYER_NAMES[result.winner]}获胜")
            line = f"{coordinate(self.board.winning_start, self.board.size)}—{coordinate(self.board.winning_end, self.board.size)}"
            self.hint.configure(text=f"{line} 的同色连续棋子之和恰好为 π。")
        elif result == Result.DRAW:
            self.status.configure(text="和棋")
            self.hint.configure(text="棋盘已满，且无整子可切。")
        elif turn == self.ai_color:
            self.status.configure(text=f"{PLAYER_NAMES[turn]} · 模型思考中")
            self.hint.configure(text="模型将从当前合法的落子和切割动作中选择。")
        else:
            self.status.configure(text=f"{PLAYER_NAMES[turn]}行棋")
            self.hint.configure(text="点空位落子，点任意颜色的整子切割。切下的一片归原棋颜色。")
        if self.analysis_enabled:
            self.stock_cards.pack_forget()
            self.placement_title.pack_forget()
            if not self.compact_stock.winfo_manager():
                self.compact_stock.pack(fill="x", pady=(5, 4), before=self.choices)
        elif self.compact_stock.winfo_manager():
            self.compact_stock.pack_forget()
            self.stock_cards.pack(fill="x", pady=(12, 0), before=self.choices)
            self.placement_title.pack(anchor="w", pady=(8, 5), before=self.choices)
        if self.ai_color is None or self.analysis_enabled:
            self.model_label.pack_forget()
        else:
            status = self.model_name or ("自动选择最新模型" if self.model_source == "auto" else "等待模型加载")
            self.model_label.configure(text=status)
            self.model_label.pack(fill="x", pady=(4, 0), before=self.stock_cards)
        for owner, (label, tray, counts) in self.stocks.items():
            color = GOLD if owner == turn and result == Result.IN_PROGRESS else TEXT
            label.configure(fg=color)
            small, large = self.board.stock[owner]
            self.stock_lines[owner].configure(text=f"{PLAYER_NAMES[owner]}    整 ∞    小 {small}    大 {large}", fg=color)
            for item, count in zip(counts, ("∞", *self.board.stock[owner])):
                tray.itemconfigure(item, text=str(count))
        for piece, button in zip(Piece, self.placement_buttons):
            available = piece == Piece.WHOLE or self.board.stock[turn][piece - 1] > 0
            selected = self._human_turn() and available and piece == self.placement
            button.configure(state="normal" if self._human_turn() and available else "disabled",
                             text=PIECE_LABELS[piece] if self.analysis_enabled else f"{PIECE_LABELS[piece]}\n{MASS_LABELS[piece]}",
                             bg=GOLD if selected else PANEL_DIM, fg=BG if selected else TEXT)
        self.undo_button.configure(state="normal" if self.history else "disabled")
        self.analysis_button.configure(text="关闭分析" if self.analysis_enabled else "分析局面",
                                       bg=GOLD if self.analysis_enabled else PANEL_DIM,
                                       fg=BG if self.analysis_enabled else TEXT)
        if self.analysis_enabled and result == Result.IN_PROGRESS:
            self.hint.pack_forget()
            self.last_move.pack_forget()
        elif not self.hint.winfo_manager():
            self.hint.pack(fill="x", pady=(12, 5), before=self.controls)
            self.last_move.pack(fill="x", before=self.controls)
        if self.history:
            previous, action = self.history[-1]
            kind, square = decode_action(action, self.board.size)
            self.last_move.configure(text=f"第 {len(self.history)} 手  ·  {PLAYER_NAMES[previous.turn]} "
                                          f"{ACTION_LABELS[kind]} {coordinate(square, self.board.size)}")
        else:
            self.last_move.configure(text="")
        self._draw_board()

    def _draw_board(self):
        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        size = min(width, height) - 8
        if size < 65:
            self.geometry = None
            return
        left, top = (width - size) / 2, (height - size) / 2
        inset = size * 0.088
        x0, y0 = left + inset, top + inset
        pitch = (size - 2 * inset) / (self.board.size - 1)
        self.geometry = x0, y0, pitch
        canvas.create_rectangle(left + 3, top + 4, left + size + 3, top + size + 4, fill="#090f13", width=0)
        canvas.create_rectangle(left, top, left + size, top + size, fill=WOOD, outline="#ad8054", width=2)
        canvas.create_rectangle(left + 6, top + 6, left + size - 6, top + size - 6, outline="#eac794")
        label_font = (FONT, max(7, min(10, round(pitch * 0.43))))
        span = (self.board.size - 1) * pitch
        for i in range(self.board.size):
            x, y = x0 + i * pitch, y0 + i * pitch
            canvas.create_line(x, y0, x, y0 + span, fill=GRID)
            canvas.create_line(x0, y, x0 + span, y, fill=GRID)
            canvas.create_text(x, y0 - inset * 0.53, text=chr(ord("A") + i), fill=GRID, font=label_font)
            canvas.create_text(x0 - inset * 0.53, y, text=str(i + 1), fill=GRID, font=label_font)
        if self.board.size >= 7 and self.board.size % 2:
            near = self.board.size // 4
            far = self.board.size - 1 - near
            middle = self.board.size // 2
            for row, col in ((near, near), (near, far), (middle, middle), (far, near), (far, far)):
                x, y = x0 + col * pitch, y0 + row * pitch
                canvas.create_oval(x - 2.6, y - 2.6, x + 2.6, y + 2.6, fill=GRID, width=0)
        if self.board.outcome.winner is not None:
            start = self._center(self.board.winning_start)
            end = self._center(self.board.winning_end)
            canvas.create_line(*start, *end, fill="#916224", width=pitch * 0.29, capstyle=tk.ROUND, tags="win")
            canvas.create_line(*start, *end, fill="#ffe08a", width=pitch * 0.17, capstyle=tk.ROUND, tags="win")
        if self.history:
            _, square = decode_action(self.history[-1][1], self.board.size)
            x, y = self._center(square)
            mark = pitch * 0.41
            canvas.create_oval(x - mark, y - mark, x + mark, y + mark, outline="#7c4e26", width=1.6)
        for square in range(self.board.squares):
            if self.board.cells[square]:
                draw_piece(canvas, *self._center(square), pitch * 0.36, *self.board.piece_at(square), tag="piece")
        self._draw_analysis(pitch)

    def _draw_analysis(self, pitch):
        self.canvas.delete("analysis")
        if self.analysis_result is None:
            return
        best = self.analysis_result.recommendation
        focus = self._analysis_focus()
        squares = list(self.analysis_groups)[:11]
        if focus not in squares and focus in self.analysis_groups:
            squares.append(focus)
        for square in squares:
            x, y = self._center(square)
            occupied = bool(self.board.cells[square])
            # A single line in the gap between rows keeps the stone and its color visible.
            if occupied:
                y += pitch * 0.50
            size = max(7, round(pitch * (0.15 if occupied else 0.21)))
            if size not in self.analysis_fonts:
                self.analysis_fonts[size] = font.Font(family=FONT, size=-size, weight="bold")
            display_font = self.analysis_fonts[size]
            marks = sorted(self.analysis_groups[square], key=lambda pair: pair[1].action)
            spacing = pitch * (0.36 if occupied else 0.24)
            for index, (rank, candidate) in enumerate(marks):
                kind, _ = decode_action(candidate.action, self.board.size)
                recommended = candidate.action == best
                color = "#971d18" if recommended else "#15483a" if rank < 5 else "#5f4734"
                mark_x = x + (index - (len(marks) - 1) / 2) * spacing
                tags = ("analysis", "recommended") if recommended else ("analysis",)
                self.canvas.create_text(mark_x, y, text=BOARD_ACTIONS[kind], fill=color, font=display_font,
                                        tags=tags)
                if square == focus:
                    width = display_font.measure(BOARD_ACTIONS[kind]) / 2
                    baseline = y + display_font.metrics("linespace") * 0.49
                    self.canvas.create_line(mark_x - width, baseline, mark_x + width, baseline,
                                            fill=color, tags="analysis")

    def _analysis_focus(self):
        if self.analysis_pin is not None:
            return self.analysis_pin
        if self.analysis_hover is not None:
            return self.analysis_hover
        return decode_action(self.analysis_result.recommendation, self.board.size)[1] if self.analysis_result is not None else None

    def _set_analysis_hover(self, square):
        if square != self.analysis_hover:
            self.analysis_hover = square
            if self.analysis_result is not None and self.analysis_pin is None:
                if self.analysis_scope.get() == "当前格":
                    self._show_analysis_rows()
                if self.geometry is not None:
                    self._draw_analysis(self.geometry[2])

    def _pin_analysis(self, event):
        square = self._square(event)
        if square is not None and self.analysis_result is not None:
            self.analysis_hover = square
            self.analysis_pin = None if self.analysis_pin == square else square
            if self.analysis_scope.get() == "当前格":
                self._show_analysis_rows()
            self._draw_analysis(self.geometry[2])

    def _leave_board(self, _):
        self.canvas.delete("hover")
        self._set_analysis_hover(None)

    def _center(self, square):
        x0, y0, pitch = self.geometry
        row, col = divmod(square, self.board.size)
        return x0 + col * pitch, y0 + row * pitch

    def _square(self, event):
        if self.geometry is None:
            return None
        x0, y0, pitch = self.geometry
        y, x = (event.y - y0) / pitch, (event.x - x0) / pitch
        row, col = round(y), round(x)
        if 0 <= row < self.board.size and 0 <= col < self.board.size and max(abs(row - y), abs(col - x)) <= 0.45:
            return row * self.board.size + col
        return None

    def _hover(self, event):
        self.canvas.delete("hover")
        square = self._square(event)
        if self.analysis_enabled:
            self._set_analysis_hover(square)
        if square is None or not self._human_turn():
            return
        piece = self.board.piece_at(square)
        if piece is None or piece[1] == Piece.WHOLE:
            x, y = self._center(square)
            radius = self.geometry[2] * (0.38 if piece is None else 0.44)
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                    outline="#875424", width=2, dash=(3, 3), tags="hover")

    def _select_placement(self, piece):
        if self._human_turn() and (piece == Piece.WHOLE or self.board.stock[self.board.turn][piece - 1]):
            self.placement = piece
            self._refresh()

    def _click(self, event):
        square = self._square(event)
        if square is None or not self._human_turn():
            return
        piece = self.board.piece_at(square)
        if piece is None:
            self._play(PLACEMENTS[self.placement].at(square, self.board.size))
        elif piece[1] == Piece.WHOLE:
            owner = PLAYER_NAMES[piece[0]]
            self.cut_menu.delete(0, "end")
            self.cut_menu.add_command(label=f"{coordinate(square, self.board.size)}   {owner}整子", state="disabled")
            self.cut_menu.add_separator()
            self.cut_menu.add_command(label=f"留小片（{owner}收回大片）",
                                      command=lambda: self._play(Action.KEEP_SMALL.at(square, self.board.size)))
            self.cut_menu.add_command(label=f"留大片（{owner}收回小片）",
                                      command=lambda: self._play(Action.KEEP_LARGE.at(square, self.board.size)))
            try:
                self.cut_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.cut_menu.grab_release()

    def _play(self, action):
        next_board = self.board.play(action)
        self._cancel_analysis()
        self.history.append((self.board, action))
        self.board = next_board
        self.placement = Piece.WHOLE
        self._refresh()
        self._start_ai()
        self._start_analysis()

    def new_game(self):
        self._cancel_ai()
        self._cancel_analysis()
        self.board = Board.initial(self.size_selection.get())
        self.model_name = ""
        self.history.clear()
        self.placement = Piece.WHOLE
        self._refresh()
        self._start_ai()
        self._start_analysis()

    def undo(self):
        if not self.history:
            return
        self._cancel_ai()
        self._cancel_analysis()
        self.board, _ = self.history.pop()
        if self.ai_color == self.board.turn and self.history:
            self.board, _ = self.history.pop()
        self.placement = Piece.WHOLE
        self._refresh()
        self._start_ai()
        self._start_analysis()

    def _load_model_file(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择 pi 子棋模型",
                                          filetypes=[("pi 子棋模型", "*.onnx *.plan *.pt *.pth")])
        if path:
            self._set_model_source(Path(path))

    def _set_model_source(self, source):
        self.model_source = source
        self._restart_searches()

    def _open_model_menu(self):
        button = self.model_button
        try:
            self.model_menu.tk_popup(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())
        finally:
            self.model_menu.grab_release()

    def _configure_search(self):
        dialog = SearchSettings(self.root, self.simulations, self.analysis_simulations,
                                self.model_backend, self.onnx_threads)
        if dialog.result is not None:
            self.simulations, self.analysis_simulations, self.model_backend, self.onnx_threads = dialog.result
            self._restart_searches()

    def _restart_searches(self):
        self._cancel_ai()
        self._cancel_analysis()
        self.model_name = ""
        self._refresh()
        self._start_ai()
        self._start_analysis()

    def _export_onnx(self):
        if self.export_poll is not None:
            return
        weights = filedialog.askopenfilename(parent=self.root, title="选择要转换的 PyTorch 权重",
                                             filetypes=[("PyTorch 权重", "*.pt *.pth")])
        if not weights:
            return
        weights = Path(weights)
        size = self.board.size
        destination = filedialog.asksaveasfilename(parent=self.root, title=f"保存 {size}×{size} ONNX",
                                                   initialdir=weights.parent,
                                                   initialfile=f"{weights.stem}.{size}x{size}.onnx",
                                                   defaultextension=".onnx", filetypes=[("ONNX 模型", "*.onnx")])
        if destination:
            future = self.executor.submit(self._export_checkpoint, weights, Path(destination), size)
            self.model_button.configure(text="导出中…")
            self.export_poll = self.root.after(80, self._poll_export, future)

    @staticmethod
    def _export_checkpoint(weights, destination, size):
        from pichess_onnx import export_checkpoint

        return export_checkpoint(weights, destination, board_size=size)

    def _poll_export(self, future):
        if not future.done():
            self.export_poll = self.root.after(80, self._poll_export, future)
            return
        self.export_poll = None
        self.model_button.configure(text="模型 ▾")
        try:
            path = future.result()
        except Exception as error:
            messagebox.showerror("ONNX 导出失败", str(error), parent=self.root)
        else:
            messagebox.showinfo("已导出并校验", str(path), parent=self.root)

    def _opponent(self):
        if self.model_player is None:
            from pichess_opponent import ModelOpponent

            self.model_player = ModelOpponent(self.run_dir)
        return self.model_player

    def _choose_ai(self, board, source, simulations, stop, backend, threads):
        return self._opponent().choose(board, source, simulations, stop, backend, threads)

    def _toggle_analysis(self):
        self.analysis_enabled = not self.analysis_enabled
        if self.analysis_enabled:
            self.analysis_panel.pack(fill="both", expand=True, pady=(6, 0))
            self._start_analysis()
        else:
            self._cancel_analysis()
            self.analysis_panel.pack_forget()
        self._refresh()

    def _start_analysis(self):
        if not self.analysis_enabled:
            return
        if self.board.outcome != Result.IN_PROGRESS:
            self.analysis_caption.configure(text="对局已结束")
        elif self.board.turn == self.ai_color:
            self.analysis_caption.configure(text="等待模型落子")
        else:
            self.analysis_caption.configure(text=f"分析中 · {self.analysis_simulations} 次模拟")
            stop = Event()
            future = self.executor.submit(self._analyse, self.board, self.model_source, self.analysis_simulations,
                                          stop, self.model_backend, self.onnx_threads)
            self.analysis_job = stop, future, self.root.after(40, self._poll_analysis)

    def _analyse(self, board, source, simulations, stop, backend, threads):
        if not stop.is_set():
            return self._opponent().analyse(board, source, simulations, stop, backend, threads)
        return None, ""

    def _poll_analysis(self):
        stop, future, _ = self.analysis_job
        if not future.done():
            self.analysis_job = stop, future, self.root.after(40, self._poll_analysis)
            return
        self.analysis_job = None
        try:
            result, name = future.result()
        except Exception as error:
            self.analysis_caption.configure(text="分析失败")
            messagebox.showerror("分析失败", str(error), parent=self.root)
            return
        if result is not None:
            self.analysis_result = result
            self.analysis_legal = self.board.legal_mask()
            for rank, candidate in enumerate(result.candidates):
                _, square = decode_action(candidate.action, self.board.size)
                self.analysis_groups.setdefault(square, []).append((rank, candidate))
            self.analysis_caption.configure(text=f"{PLAYER_NAMES[self.board.turn]}视角 · {result.simulations} 次模拟\n{name}")
            self._show_analysis_rows()
            self._draw_board()

    def _show_analysis_rows(self):
        self.analysis_table.delete(*self.analysis_table.get_children())
        if self.analysis_result is None:
            return
        square = self._analysis_focus()
        all_moves = self.analysis_scope.get() == "全部候选"
        if all_moves:
            self.analysis_point.configure(text="按 MCTS 策略排序")
            rows = [(candidate.action, candidate) for candidate in self.analysis_result.candidates]
        else:
            state = "已锁定" if self.analysis_pin is not None else "右键锁定"
            self.analysis_point.configure(text=f"{coordinate(square, self.board.size)} · {state}")
            rows = [(candidate.action, candidate) for _, candidate in self.analysis_groups.get(square, ())]
            visited = {action for action, _ in rows}
            for move in Action:
                action = move.at(square, self.board.size)
                if action not in visited and self.analysis_legal[action]:
                    rows.append((action, None))
        for action, candidate in rows:
            kind, at = decode_action(action, self.board.size)
            if candidate is not None and candidate.proven is not None:
                proof = {1: "证胜", 0: "证和", -1: "证负"}[candidate.proven]
                win = f"{proof}·{candidate.plies}" if candidate.proven else proof
            else:
                win = "—" if candidate is None or candidate.win_rate is None else f"{candidate.win_rate:.1%}"
            visits = candidate.visits if candidate is not None else 0
            tag = "recommended" if action == self.analysis_result.recommendation else "unvisited" if not visits else ""
            label = f"{coordinate(at, self.board.size)}  {ANALYSIS_LABELS[kind]}" if all_moves else ANALYSIS_LABELS[kind]
            self.analysis_table.insert("", "end", iid=str(action), values=(label, win, visits),
                                       tags=(tag,) if tag else ())
        self.analysis_table.yview_moveto(0)

    def _cancel_analysis(self):
        if self.analysis_job is not None:
            stop, future, callback = self.analysis_job
            stop.set()
            future.cancel()
            self.root.after_cancel(callback)
            self.analysis_job = None
        self.analysis_result = None
        self.analysis_hover = self.analysis_pin = None
        self.analysis_groups.clear()
        self.analysis_legal = ()
        self.analysis_point.configure(text="")
        self.analysis_table.delete(*self.analysis_table.get_children())

    def _start_ai(self):
        if self.board.outcome == Result.IN_PROGRESS and self.board.turn == self.ai_color:
            self.ai_stop = Event()
            self.ai_future = self.executor.submit(self._choose_ai, self.board, self.model_source, self.simulations,
                                                  self.ai_stop, self.model_backend, self.onnx_threads)
            self.ai_poll = self.root.after(35, self._poll_ai)

    def _poll_ai(self):
        self.ai_poll = None
        if not self.ai_future.done():
            self.ai_poll = self.root.after(35, self._poll_ai)
            return
        future, self.ai_future = self.ai_future, None
        self.ai_stop = None
        try:
            action, self.model_name = future.result()
        except Exception as error:
            self.mode.set("双人对弈")
            self._refresh()
            messagebox.showerror("模型调用失败", f"{error}\n已切回双人对弈。", parent=self.root)
            return
        if action is not None:
            self._play(action)

    def _cancel_ai(self):
        if self.ai_stop is not None:
            self.ai_stop.set()
            self.ai_stop = None
        if self.ai_poll is not None:
            self.root.after_cancel(self.ai_poll)
            self.ai_poll = None
        if self.ai_future is not None:
            self.ai_future.cancel()
            self.ai_future = None

    def close(self):
        self._cancel_ai()
        self._cancel_analysis()
        if self.export_poll is not None:
            self.root.after_cancel(self.export_poll)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="π 子棋（可变棋盘）")
    parser.add_argument("--board-size", type=int, choices=range(MIN_BOARD_SIZE, MAX_BOARD_SIZE + 1),
                        default=DEFAULT_BOARD_SIZE, help="棋盘边长 4–25")
    parser.add_argument("--run-dir", type=Path, help="自动选择模型时使用的训练输出目录")
    parser.add_argument("--mode", choices=("local", "black", "white"), default="local",
                        help="local：双人；black/white：人机，玩家执黑/白")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", type=Path, help="指定 .onnx、.plan 或 .pt/.pth 模型")
    model.add_argument("--random", action="store_true", help="使用随机初始化网络")
    parser.add_argument("--simulations", type=int, default=200, help="训练模型每手的 MCTS 模拟数")
    parser.add_argument("--analysis-simulations", type=int, help="分析的 MCTS 模拟数，默认与 --simulations 相同")
    parser.add_argument("--backend", choices=BACKENDS, default="auto", help="最新模型的推理后端")
    parser.add_argument("--onnx-threads", type=int, default=2, help="ONNX Runtime CPU 线程数")
    args = parser.parse_args()
    if (not 1 <= args.simulations <= MAX_SIMULATIONS or not 1 <= args.onnx_threads <= MAX_SIMULATIONS
            or (args.analysis_simulations is not None and not 1 <= args.analysis_simulations <= MAX_SIMULATIONS)):
        parser.error("模拟次数和线程数须为正整数。")
    source = args.model or ("random" if args.random else "auto")
    mode = {"local": "双人对弈", "black": "人机 · 执黑", "white": "人机 · 执白"}[args.mode]
    root = tk.Tk()
    try:
        PiChessGUI(root, mode, source, args.simulations, args.analysis_simulations,
                   args.backend, args.onnx_threads, args.board_size, args.run_dir)
    except RuntimeError as error:
        root.withdraw()
        messagebox.showerror("pi子棋启动失败", str(error), parent=root)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
