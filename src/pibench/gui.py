import json
import os
import signal
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "models" / "manifest.json"


def load_manifest_entries(path: Path = MANIFEST_PATH) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("models", []) if isinstance(data, dict) else list(data)
    except Exception:
        return []


class PiBenchGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("PiBench Control Panel")
        self.root.geometry("860x660")

        self.proc: subprocess.Popen | None = None
        self.manifest_entries = load_manifest_entries()
        self.entry_by_label = {
            f"{m.get('model_name', m.get('model'))} [{m.get('backend')} | {m.get('precision', 'NA')}]": m
            for m in self.manifest_entries
        }

        self._build_ui()

    def _build_ui(self) -> None:
        # Top quick-actions bar
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")

        ttk.Button(top, text="Check Sensors (person1)", command=self.run_sensor_check).pack(side="left", padx=4)
        ttk.Button(top, text="Smoke Test Models (5s)", command=self.run_smoke_test).pack(side="left", padx=4)
        self.stop_btn = ttk.Button(top, text="Stop Running Task", command=self.stop_process, state="disabled")
        self.stop_btn.pack(side="right", padx=4)

        # Notebook tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="x", padx=8, pady=4)

        self._build_benchmark_tab(notebook)
        self._build_suite_tab(notebook)
        self._build_analyze_tab(notebook)

        # Live output console
        console_frame = ttk.LabelFrame(self.root, text="Live Output", padding=6)
        console_frame.pack(fill="both", expand=True, padx=8, pady=(4, 8))

        self.log_box = scrolledtext.ScrolledText(console_frame, height=16, state="disabled", font=("Courier", 10))
        self.log_box.pack(fill="both", expand=True)

        clear_btn = ttk.Button(console_frame, text="Clear Log", command=self._clear_log)
        clear_btn.pack(anchor="e", pady=(4, 0))

    def _build_benchmark_tab(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=10)
        notebook.add(tab, text="1. Single Benchmark")

        self.bm_preset = tk.StringVar(value="(custom / select from manifest)")
        self.bm_backend = tk.StringVar(value="tflite")
        self.bm_model = tk.StringVar(value="models/mobilenet_v2_fp32.tflite")
        self.bm_model_name = tk.StringVar(value="mobilenet_v2_fp32")
        self.bm_precision = tk.StringVar(value="FP32")
        self.bm_category = tk.StringVar(value="compact_cnn")
        self.bm_duration = tk.StringVar(value="120")
        self.bm_threads = tk.StringVar(value="4")
        self.bm_runs = tk.StringVar(value="3")
        self.bm_cooldown = tk.StringVar(value="48.0")
        self.bm_tag = tk.StringVar(value="active_cooler")
        self.bm_output = tk.StringVar(value="results")

        # Manifest preset selector
        ttk.Label(tab, text="Manifest Preset:").grid(row=0, column=0, sticky="w", pady=3)
        preset_box = ttk.Combobox(
            tab, textvariable=self.bm_preset, values=list(self.entry_by_label.keys()), state="readonly", width=48
        )
        preset_box.grid(row=0, column=1, columnspan=3, sticky="we", padx=4, pady=3)
        preset_box.bind("<<ComboboxSelected>>", self._on_preset_selected)

        # Row 1: Backend & Precision
        ttk.Label(tab, text="Backend:").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Combobox(tab, textvariable=self.bm_backend, values=["idle", "tflite", "ollama"], state="readonly", width=16).grid(
            row=1, column=1, sticky="w", padx=4
        )
        ttk.Label(tab, text="Precision:").grid(row=1, column=2, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_precision, width=18).grid(row=1, column=3, sticky="w", padx=4)

        # Row 2: Model path/tag + Browse
        ttk.Label(tab, text="Model Path / Tag:").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_model, width=38).grid(row=2, column=1, columnspan=2, sticky="we", padx=4)
        ttk.Button(tab, text="Browse .tflite", command=self._browse_tflite).grid(row=2, column=3, sticky="w", padx=4)

        # Row 3: Model Name & Category
        ttk.Label(tab, text="Model Name:").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_model_name, width=22).grid(row=3, column=1, sticky="w", padx=4)
        ttk.Label(tab, text="Category:").grid(row=3, column=2, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_category, width=18).grid(row=3, column=3, sticky="w", padx=4)

        # Row 4: Duration, Threads
        ttk.Label(tab, text="Duration (s):").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_duration, width=12).grid(row=4, column=1, sticky="w", padx=4)
        ttk.Label(tab, text="Threads:").grid(row=4, column=2, sticky="w", pady=3)
        ttk.Combobox(tab, textvariable=self.bm_threads, values=["1", "2", "4"], width=10).grid(
            row=4, column=3, sticky="w", padx=4
        )

        # Row 5: Runs, Cooldown
        ttk.Label(tab, text="Runs:").grid(row=5, column=0, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_runs, width=12).grid(row=5, column=1, sticky="w", padx=4)
        ttk.Label(tab, text="Cooldown (C):").grid(row=5, column=2, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_cooldown, width=12).grid(row=5, column=3, sticky="w", padx=4)

        # Row 6: Tag, Output Root
        ttk.Label(tab, text="Cooling Tag:").grid(row=6, column=0, sticky="w", pady=3)
        ttk.Combobox(tab, textvariable=self.bm_tag, values=["active_cooler", "passive_cooler"], width=18).grid(
            row=6, column=1, sticky="w", padx=4
        )
        ttk.Label(tab, text="Output Dir:").grid(row=6, column=2, sticky="w", pady=3)
        ttk.Entry(tab, textvariable=self.bm_output, width=18).grid(row=6, column=3, sticky="w", padx=4)

        ttk.Button(tab, text="Run Single Benchmark", command=self.run_benchmark).grid(
            row=7, column=0, columnspan=4, pady=(10, 2)
        )

    def _build_suite_tab(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=10)
        notebook.add(tab, text="2. Full Suite")

        self.st_manifest = tk.StringVar(value="models/manifest.json")
        self.st_filter = tk.StringVar(value="")
        self.st_ablation = tk.StringVar(value="none")
        self.st_duration = tk.StringVar(value="120")
        self.st_runs = tk.StringVar(value="3")
        self.st_cooldown = tk.StringVar(value="48.0")
        self.st_tag = tk.StringVar(value="active_cooler")
        self.st_output = tk.StringVar(value="results")

        ttk.Label(tab, text="Manifest:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.st_manifest, width=36).grid(row=0, column=1, columnspan=2, sticky="we", padx=4)

        ttk.Label(tab, text="Filter (optional):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.st_filter, width=22).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(tab, text="Ablation:").grid(row=1, column=2, sticky="w", pady=4)
        ttk.Combobox(tab, textvariable=self.st_ablation, values=["none", "threads", "cooling"], state="readonly", width=14).grid(
            row=1, column=3, sticky="w", padx=4
        )

        ttk.Label(tab, text="Duration (s):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.st_duration, width=12).grid(row=2, column=1, sticky="w", padx=4)
        ttk.Label(tab, text="Runs:").grid(row=2, column=2, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.st_runs, width=12).grid(row=2, column=3, sticky="w", padx=4)

        ttk.Label(tab, text="Cooldown (C):").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.st_cooldown, width=12).grid(row=3, column=1, sticky="w", padx=4)
        ttk.Label(tab, text="Cooling Tag:").grid(row=3, column=2, sticky="w", pady=4)
        ttk.Combobox(tab, textvariable=self.st_tag, values=["active_cooler", "passive_cooler"], width=16).grid(
            row=3, column=3, sticky="w", padx=4
        )

        ttk.Label(tab, text="Output Dir:").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.st_output, width=22).grid(row=4, column=1, sticky="w", padx=4)

        ttk.Button(tab, text="Run Automated Suite", command=self.run_suite).grid(
            row=5, column=0, columnspan=4, pady=(12, 2)
        )

    def _build_analyze_tab(self, notebook: ttk.Notebook) -> None:
        tab = ttk.Frame(notebook, padding=10)
        notebook.add(tab, text="3. Analyze & Plots")

        self.an_results = tk.StringVar(value="results")
        self.an_out = tk.StringVar(value="paper_artifacts")
        self.an_idle_tag = tk.StringVar(value="active_cooler")

        ttk.Label(tab, text="Results Dir:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.an_results, width=32).grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(tab, text="Browse...", command=lambda: self._browse_dir(self.an_results)).grid(row=0, column=2, padx=4)

        ttk.Label(tab, text="Output Dir:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(tab, textvariable=self.an_out, width=32).grid(row=1, column=1, sticky="we", padx=4)
        ttk.Button(tab, text="Browse...", command=lambda: self._browse_dir(self.an_out)).grid(row=1, column=2, padx=4)

        ttk.Label(tab, text="Idle Baseline Tag:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(tab, textvariable=self.an_idle_tag, values=["active_cooler", "passive_cooler"], width=20).grid(
            row=2, column=1, sticky="w", padx=4
        )

        btn_row = ttk.Frame(tab)
        btn_row.grid(row=3, column=0, columnspan=3, pady=(12, 2))
        ttk.Button(btn_row, text="Generate Tables & Figures", command=self.run_analyze).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Open Output Folder", command=self.open_artifacts_dir).pack(side="left", padx=6)

    def _on_preset_selected(self, _event=None) -> None:
        entry = self.entry_by_label.get(self.bm_preset.get())
        if not entry:
            return
        self.bm_backend.set(entry.get("backend", "tflite"))
        self.bm_model.set(entry.get("model", ""))
        self.bm_model_name.set(entry.get("model_name", ""))
        self.bm_precision.set(entry.get("precision", "NA"))
        self.bm_category.set(entry.get("category", "unknown"))

    def _browse_tflite(self) -> None:
        path = filedialog.askopenfilename(initialdir=BASE_DIR / "models", filetypes=[("TFLite models", "*.tflite"), ("All files", "*.*")])
        if path:
            self.bm_model.set(path)
            self.bm_model_name.set(Path(path).stem)

    def _browse_dir(self, var: tk.StringVar) -> None:
        path = filedialog.askdirectory(initialdir=BASE_DIR)
        if path:
            var.set(path)

    def _append_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _launch(self, cmd: list[str]) -> None:
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showwarning("Busy", "A task is already running. Stop it first.")
            return

        self._append_log(f"\n$ {' '.join(cmd)}\n")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        self.stop_btn.configure(state="normal")

        def reader() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                self.root.after(0, self._append_log, line)
            rc = self.proc.wait()
            self.root.after(0, self._on_proc_done, rc)

        threading.Thread(target=reader, daemon=True).start()

    def _on_proc_done(self, rc: int) -> None:
        self._append_log(f"[Process exited with code {rc}]\n")
        self.stop_btn.configure(state="disabled")
        self.proc = None

    def stop_process(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self._append_log("\n[Stopping process...]\n")
            try:
                self.proc.send_signal(signal.SIGINT)
            except Exception:
                self.proc.terminate()

    def run_sensor_check(self) -> None:
        self._launch([sys.executable, "-m", "hardware.person1"])

    def run_smoke_test(self) -> None:
        self._launch([sys.executable, "smoke_test_workload.py", "--duration", "5"])

    def run_benchmark(self) -> None:
        cmd = [
            sys.executable, "benchmark.py",
            "--backend", self.bm_backend.get(),
            "--model-name", self.bm_model_name.get(),
            "--precision", self.bm_precision.get(),
            "--category", self.bm_category.get(),
            "--duration", self.bm_duration.get(),
            "--threads", self.bm_threads.get(),
            "--runs", self.bm_runs.get(),
            "--cooldown-temp", self.bm_cooldown.get(),
            "--tag", self.bm_tag.get(),
            "--output-root", self.bm_output.get(),
        ]
        if self.bm_backend.get() != "idle" and self.bm_model.get().strip():
            cmd.extend(["--model", self.bm_model.get().strip()])
        self._launch(cmd)

    def run_suite(self) -> None:
        cmd = [
            sys.executable, "run_suite.py",
            "--manifest", self.st_manifest.get(),
            "--duration", self.st_duration.get(),
            "--runs", self.st_runs.get(),
            "--cooldown-temp", self.st_cooldown.get(),
            "--tag", self.st_tag.get(),
            "--output-root", self.st_output.get(),
        ]
        if self.st_filter.get().strip():
            cmd.extend(["--filter", self.st_filter.get().strip()])
        if self.st_ablation.get() != "none":
            cmd.extend(["--ablation", self.st_ablation.get()])
        self._launch(cmd)

    def run_analyze(self) -> None:
        cmd = [
            sys.executable, "analyze.py",
            "--results-dir", self.an_results.get(),
            "--out-dir", self.an_out.get(),
            "--idle-tag", self.an_idle_tag.get(),
        ]
        self._launch(cmd)

    def open_artifacts_dir(self) -> None:
        target = Path(self.an_out.get())
        if not target.is_absolute():
            target = BASE_DIR / target
        target.mkdir(parents=True, exist_ok=True)
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([opener, str(target)])


def main() -> None:
    root = tk.Tk()
    PiBenchGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
