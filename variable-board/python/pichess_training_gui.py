"""Edit and run pi chess training profiles on Windows."""

import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from pichess_training_config import (
    CONFIG, FIELDS, PROJECT, SELFPLAY_BACKENDS, parse_board_sizes, parse_board_size_weights,
    position_goal, read_settings, save_settings, validate_settings,
)


GROUPS = {
    "自对弈": (
        ("board_sizes", "棋盘边长（逗号分隔）"),
        ("board_size_weights", "尺寸权重（留空等概率）"),
        ("positions", "每代局面软目标（0 自动）"),
        ("games", "开局上限（0 关闭）"),
        ("parallel", "并行槽位"),
        ("shallow", "浅搜次数"),
        ("deep", "深搜次数"),
        ("deep_probability", "深搜概率"),
        ("opening_moves", "随机开局手数"),
    ),
    "训练": (
        ("replay_positions", "滑窗局面数"),
        ("epochs", "每代训练轮数"),
        ("batch_size", "训练批大小"),
        ("lr", "学习率"),
        ("weight_decay", "权重衰减"),
        ("policy_weight", "策略损失权重"),
        ("soft_policy_weight", "软策略损失权重"),
        ("value_weight", "价值损失权重"),
        ("soft_policy_temperature", "软策略温度"),
    ),
    "模型尺寸": (
        ("num_layers", "模型层数"),
        ("num_filters", "模型宽度"),
        ("num_heads", "注意力头数"),
        ("n_streams", "残差流数"),
    ),
    "运行与推理": (
        ("selfplay_backend", "自对弈推理后端"),
        ("rounds", "训练代数（0 持续）"),
        ("max_batch", "TensorRT 最大批量"),
        ("opt_batch", "优化批量（0 自动）"),
        ("seed", "随机种子"),
    ),
}

LOSS_FIELDS = {
    "总损失": "loss",
    "策略": "policy",
    "软策略": "softpolicy",
    "价值": "value",
    "短期价值": "short_value",
    "不确定度误差": "short_error",
}


class LossPlot(ttk.Frame):
    def __init__(self, parent, open_history):
        super().__init__(parent, padding=(8, 8))
        self.points = []
        self.metric = tk.StringVar(self, value="总损失")
        heading = ttk.Frame(self)
        heading.pack(fill="x")
        picker = ttk.Combobox(heading, textvariable=self.metric, values=tuple(LOSS_FIELDS), width=14, state="readonly")
        picker.pack(side="left")
        picker.bind("<<ComboboxSelected>>", self.draw)
        ttk.Button(heading, text="加载最近一代", command=open_history).pack(side="right")
        self.summary = ttk.Label(self, text="训练开始后显示每轮累计平均损失", justify="left")
        self.summary.pack(fill="x", pady=(8, 4))
        self.canvas = tk.Canvas(self, bg="#17232b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)

    def reset(self):
        self.points.clear()
        self.summary.configure(text="训练开始后显示每轮累计平均损失")
        self.draw()

    def update_points(self, points):
        for data in points:
            if self.points and self.points[-1]["generation"] != data["generation"]:
                self.points.clear()
            if self.points and data["step"] == self.points[-1]["step"]:
                self.points[-1] = data
            else:
                self.points.append(data)
        latest = self.points[-1]
        extra = "  ".join(f"{label} {latest[key]:.4f}" for label, key in LOSS_FIELDS.items()
                          if key in ("short_value", "short_error") and key in latest)
        self.summary.configure(
            text=f"第 {latest['generation']} 代 · 训练轮 {latest['epoch']}/{latest['epochs']} · 步 {latest['step']:,}\n"
                 f"总损失 {latest['loss']:.4f}  策略 {latest['policy']:.4f}\n"
                 f"软策略 {latest['softpolicy']:.4f}  价值 {latest['value']:.4f}"
                 + (f"\n{extra}" if extra else "")
        )
        self.draw()

    def draw(self, _=None):
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if not self.points or width < 160 or height < 120:
            return
        left, right, top, bottom = 65, width - 19, 17, height - 49
        metric = LOSS_FIELDS[self.metric.get()]
        samples = [(point["step"], point[metric]) for point in self.points if metric in point]
        if not samples:
            canvas.create_text(width / 2, height / 2, text="本代没有记录此项损失", fill="#ced8da")
            return
        steps, values = zip(*samples)
        x0, x1 = steps[0], max(steps[0] + 1, steps[-1])
        low, high = min(values), max(values)
        margin = (high - low) * 0.07 if high > low else max(0.005, abs(low) * 0.02)
        low, high = low - margin, high + margin
        for i in range(5):
            y = bottom - i * (bottom - top) / 4
            canvas.create_line(left, y, right, y, fill="#35444b")
            canvas.create_text(left - 8, y, text=f"{low + i * (high - low) / 4:.3f}", anchor="e", fill="#ced8da")
        ticks = {x0, x1, (x0 + x1) // 2} if steps[0] != steps[-1] else {x0}
        for step in sorted(ticks):
            x = left + (step - x0) * (right - left) / (x1 - x0)
            canvas.create_text(x, bottom + 11, text=f"{step:,}", anchor="n", fill="#ced8da")
        canvas.create_text((left + right) / 2, height - 11, text="训练步", fill="#ced8da")
        coordinates = []
        for step, value in zip(steps, values):
            x = left + (step - x0) * (right - left) / (x1 - x0)
            y = bottom - (value - low) * (bottom - top) / (high - low)
            coordinates.extend((x, y))
        if len(coordinates) > 2:
            canvas.create_line(*coordinates, fill="#79d9c4", width=2)
        x, y = coordinates[-2:]
        canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#79d9c4", outline="")


class TrainingGUI:
    def __init__(self, root):
        self.root = root
        self.entries = {key: tk.StringVar(root) for key in FIELDS}
        self.profile = CONFIG
        self.profile_name = tk.StringVar(root)
        self.status = tk.StringVar(root, value="就绪")
        self.process = None
        self.session = None
        self.stop_file = None
        self.closing = False
        self.events = Queue()
        self.first_loss = True
        self._build()
        self._load(CONFIG)

    def _build(self):
        self.root.title("π 子棋 · 可变棋盘训练")
        max_width, max_height = self.root.maxsize()
        width, height = min(1140, max_width), min(715, max_height)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(min(870, width), min(625, height))
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 19, "bold"))
        style.configure("Start.TButton", padding=(18, 8), font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("TNotebook.Tab", padding=(10, 5))

        surface = ttk.Frame(self.root, padding=(20, 15))
        surface.pack(fill="both", expand=True)
        surface.columnconfigure(0, weight=1)
        surface.rowconfigure(2, weight=1)
        ttk.Label(surface, text="可变棋盘训练", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(surface, textvariable=self.profile_name).grid(row=1, column=0, sticky="w", pady=(3, 12))

        body = ttk.Frame(surface)
        body.grid(row=2, column=0, sticky="nsew")
        controls = ttk.Frame(body, width=445)
        controls.pack(side="left", fill="y", padx=(0, 16))
        controls.pack_propagate(False)
        directory = ttk.Frame(controls)
        directory.pack(fill="x", pady=(0, 8))
        ttk.Label(directory, text="输出目录").pack(anchor="w")
        ttk.Button(directory, text="浏览", command=self._pick_directory).pack(side="right", padx=(6, 0))
        ttk.Entry(directory, textvariable=self.entries["run_dir"]).pack(side="left", fill="x", expand=True)

        tabs = ttk.Notebook(controls)
        for title, fields in GROUPS.items():
            page = ttk.Frame(tabs, padding=10)
            page.columnconfigure(1, weight=1)
            tabs.add(page, text=title)
            for row, (key, label) in enumerate(fields):
                ttk.Label(page, text=label).grid(row=row, column=0, sticky="w", pady=3, padx=(0, 10))
                if key == "selfplay_backend":
                    field = ttk.Combobox(page, textvariable=self.entries[key], values=SELFPLAY_BACKENDS,
                                         state="readonly", width=15)
                else:
                    field = ttk.Entry(page, textvariable=self.entries[key], width=15)
                field.grid(row=row, column=1, sticky="ew", pady=3)
            if title == "模型尺寸":
                ttk.Label(page, text="0 表示沿用最近一代。修改结构后可用「仅训练一代」重训。",
                          wraplength=260, justify="left").grid(row=len(fields), columnspan=2, sticky="w", pady=(10, 0))

        profiles = ttk.Frame(controls)
        profiles.pack(side="bottom", fill="x", pady=(10, 0))
        tabs.pack(fill="both", expand=True)
        for label, command in (("打开配置", self.open_profile), ("另存配置", self.save_profile),
                               ("保存为默认", self.save_default)):
            ttk.Button(profiles, text=label, command=command).pack(side="left", padx=(0, 6))

        self.monitor = ttk.Notebook(body)
        self.monitor.pack(side="left", fill="both", expand=True)
        logs = ttk.Frame(self.monitor, padding=(5, 5))
        self.monitor.add(logs, text="训练日志")
        self.loss_plot = LossPlot(self.monitor, self._load_latest_loss)
        self.monitor.add(self.loss_plot, text="损失曲线")
        self.log = ScrolledText(logs, wrap="word", font=("Microsoft YaHei UI", 10), bg="#17232b", fg="#f4eddf",
                                insertbackground="#f4eddf", relief="flat", padx=10, pady=8, state="disabled")
        self.log.pack(fill="both", expand=True)

        footer = ttk.Frame(surface)
        footer.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status).grid(row=0, column=0, sticky="w")
        self.start_button = ttk.Button(footer, text="开始训练", style="Start.TButton", command=self.start)
        self.start_button.grid(row=0, column=3)
        self.train_only_button = ttk.Button(footer, text="仅训练一代（跳过自对弈）",
                                            command=lambda: self.start(train_only=True))
        self.train_only_button.grid(row=0, column=2, padx=8)
        self.stop_button = ttk.Button(footer, text="停止", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=1, padx=(0, 8))

    def _pick_directory(self):
        path = filedialog.askdirectory(parent=self.root, initialdir=self.entries["run_dir"].get())
        if path:
            self.entries["run_dir"].set(path)

    def _load(self, path):
        try:
            settings = read_settings(path)
            validate_settings(settings, train_only=True)
        except (OSError, ValueError) as error:
            messagebox.showerror("无法打开配置", str(error), parent=self.root)
            return
        for key, value in settings.items():
            text = ", ".join(map(str, value)) if FIELDS[key] is list else str(value)
            self.entries[key].set(text)
        self._profile_loaded(path)

    def _profile_loaded(self, path):
        self.profile = Path(path)
        self.profile_name.set(f"配置文件  {self.profile}")

    def _settings(self, *, train_only=False):
        settings = {}
        converters = {
            "board_sizes": parse_board_sizes,
            "board_size_weights": parse_board_size_weights,
        }
        for key, datatype in FIELDS.items():
            try:
                text = self.entries[key].get().strip()
                settings[key] = converters.get(key, datatype)(text)
            except ValueError as error:
                raise ValueError(f"{key} 的格式无效") from error
        validate_settings(settings, train_only=train_only)
        settings["run_dir"] = str((PROJECT / settings["run_dir"]).resolve())
        return settings

    def open_profile(self):
        path = filedialog.askopenfilename(parent=self.root, initialdir=self.profile.parent,
                                          filetypes=[("训练配置", "*.toml")])
        if path:
            self._load(Path(path))

    def _save(self, path):
        try:
            save_settings(path, self._settings(train_only=True), train_only=True)
        except (OSError, ValueError) as error:
            messagebox.showerror("无法保存配置", str(error), parent=self.root)
            return
        self._profile_loaded(path)
        self.status.set("配置已保存")

    def save_profile(self):
        path = filedialog.asksaveasfilename(parent=self.root, initialdir=self.profile.parent,
                                            filetypes=[("训练配置", "*.toml")], defaultextension=".toml")
        if path:
            self._save(Path(path))

    def save_default(self):
        self._save(CONFIG)

    def _append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _load_latest_loss(self):
        if self.process is not None:
            return
        path = (PROJECT / self.entries["run_dir"].get()).resolve()
        generations = sorted(path.glob("gen-*/loss.jsonl"), reverse=True)
        if not generations:
            self.status.set("该目录还没有可查看的损失曲线")
            return
        try:
            points = [json.loads(line) for line in generations[0].read_text(encoding="utf-8").splitlines() if line]
        except (OSError, ValueError) as error:
            messagebox.showerror("无法读取损失", str(error), parent=self.root)
            return
        if points:
            self.loss_plot.reset()
            self.loss_plot.update_points(points)

    def start(self, train_only=False):
        if self.process is not None:
            return
        session = None
        try:
            settings = self._settings(train_only=train_only)
            session = TemporaryDirectory(prefix="pichess-train-")
            config = Path(session.name) / "config.toml"
            save_settings(config, settings, train_only=train_only)
            stop_file = Path(session.name) / "stop"
            interpreter = Path(sys.executable)
            if interpreter.name.lower() == "pythonw.exe":
                interpreter = interpreter.with_name("python.exe")
            command = [str(interpreter), "-u", str(PROJECT / "python" / "run_pipeline.py"),
                       "--config", str(config), "--stop-file", str(stop_file), "--stream-loss"]
            if train_only:
                command.append("--train-only")
            self.process = subprocess.Popen(
                command,
                cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, ValueError) as error:
            if session is not None:
                session.cleanup()
            messagebox.showerror("无法开始训练", str(error), parent=self.root)
            return
        self.session, self.stop_file = session, stop_file
        self.first_loss = True
        self.loss_plot.reset()
        self.monitor.select(0)
        self.status.set("仅训练一代运行中" if train_only else "训练运行中")
        self.start_button.configure(state="disabled")
        self.train_only_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        goal = position_goal(settings["positions"], settings["games"], settings["parallel"], settings["board_sizes"])
        budget = f"每代约 {goal:,} 个深搜局面" if goal else f"每代 {settings['games']:,} 局"
        message = (f"跳过自对弈 · 窗口 {settings['replay_positions']:,} · 训练轮数 {settings['epochs']}\n"
                   if train_only else f"{budget} · "
                   f"窗口 {settings['replay_positions']:,} · {settings['parallel']} 槽\n")
        self._append_log(f"\n输出目录 {settings['run_dir']}\n{message}")
        Thread(target=self._read_output, args=(self.process,), daemon=True).start()
        self.root.after(100, self._poll_output)

    def _read_output(self, process):
        with process.stdout:
            for line in process.stdout:
                if line.startswith("LOSS "):
                    try:
                        self.events.put(("loss", json.loads(line[5:])))
                        continue
                    except ValueError:
                        pass
                self.events.put(("line", line))
        self.events.put(("exit", process.wait()))

    def _poll_output(self):
        lines = []
        losses = []
        exit_code = None
        for _ in range(250):
            try:
                kind, data = self.events.get_nowait()
            except Empty:
                break
            if kind == "exit":
                exit_code = data
                break
            if kind == "loss":
                losses.append(data)
            else:
                lines.append(data)
        if lines:
            self._append_log("".join(lines))
        if losses:
            self.loss_plot.update_points(losses)
            if self.first_loss:
                self.monitor.select(self.loss_plot)
                self.first_loss = False
        if exit_code is None:
            self.root.after(100, self._poll_output)
            return
        stopped = self.stop_file.exists()
        self.session.cleanup()
        self.process = self.session = self.stop_file = None
        self.start_button.configure(state="normal")
        self.train_only_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if exit_code:
            self.status.set(f"训练退出，代码 {exit_code}。请查看日志。")
        else:
            self.status.set("已停止" if stopped else "训练完成")
        if self.closing:
            self.root.destroy()

    def stop(self):
        if self.stop_file is not None:
            self.stop_file.touch()
            self.status.set("正在停止，保留已保存的棋谱")
            self.stop_button.configure(state="disabled")

    def close(self):
        if self.process is None:
            self.root.destroy()
        elif messagebox.askyesno("训练运行中", "停止训练并在退出后关闭窗口？", parent=self.root):
            self.closing = True
            self.stop()


if __name__ == "__main__":
    root = tk.Tk()
    TrainingGUI(root)
    root.mainloop()
