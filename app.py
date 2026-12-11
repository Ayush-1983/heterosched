"""
Mission Control Live Web Server (`app.py`).

Zero-dependency (Python standard library `http.server.ThreadingHTTPServer` +
Server-Sent Events) real-time telemetry & interactive control server for the
AI-Driven Heterogeneous CPU-GPU Runtime Scheduler.

Works 100% offline (no external pip web frameworks or CDN links required):
  - GET  /               -> Interactive Mission Control Dashboard (`dashboard/index.html`)
  - GET  /api/status     -> Hardware sensors, C++17 engine stats, drift state, benchmarks
  - GET  /api/events     -> Real-time SSE stream (`text/event-stream`)
  - POST /api/run_stream -> Executes preset or custom CSV task/DAG stream concurrently
  - POST /api/race       -> Live 4-Way Strategy Race (Always-CPU vs Always-GPU vs RR vs Proposed)
  - POST /api/chaos      -> Toggles live multi-thread CPU stress & GPU stream contention
  - POST /api/image_dag  -> Runs real 4-stage Computer Vision DAG on uploaded or sample images

Run:
    python3 app.py --port 8765
"""

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import queue
import random
import threading
import time
import webbrowser
import numpy as np
import pandas as pd

try:
    from PIL import Image
    _PIL_OK = True
except ImportError:
    Image = None
    _PIL_OK = False

from async_runtime import AsyncHeterogeneousRuntime
from device_backend import GPU_MODE, warmup_devices
from execute_compare import BUILTIN_PAIRS, DEFAULT_CUSTOM_SCRIPT, run_execute_compare
from fallback_heuristic import roofline_choice
from project_analyzer import analyze_and_benchmark_zip
from scheduler_engine import SchedulingEngine
from scheduler_sdk import run_image_cv_dag
from telemetry_monitor import ChaosInjector, HardwareTelemetryMonitor
from workloads import (
    SWEEP_SIZES,
    WORKLOAD_KINDS,
    estimate_features,
    generate_dag,
    generate_mixed_stream,
    validate_task_input,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_HTML = os.path.join(BASE_DIR, "dashboard", "index.html")
SAMPLE_REPO_DIR = os.path.join(BASE_DIR, "sample_repos")
SAMPLE_REPOS = (
    "opencv_invisibility_cloak.zip",
    "action_recognition_opencv_cnn.zip",
    "gnn_traffic_predictor.zip",
)
MAX_ZIP_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_REQUEST_BODY_BYTES = 24 * 1024 * 1024  # base64 of a 15 MB archive plus JSON envelope


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


class MissionControlState:
    def __init__(self, cpu_workers: int = 3):
        warmup_devices()
        self.engine = SchedulingEngine(prefer_cpp=True, enable_online_adaptation=True)
        self.monitor = HardwareTelemetryMonitor()
        self.chaos = ChaosInjector()
        self.runtime = AsyncHeterogeneousRuntime(
            cpu_workers=cpu_workers,
            simulate_wallclock_gpu=True,
            wait_fn=self.engine.precise_wait_us,
            feedback_fn=self.engine.record_feedback,
            extra_gpu_delay_fn=lambda: self.chaos.gpu_contention_Delay_us,
        )
        self.cpu_workers = cpu_workers
        # Isolated engine for repo analysis so chaos-induced drift state never skews it
        self.analyzer_engine = SchedulingEngine(prefer_cpp=True, enable_online_adaptation=False)
        self.exec_lock = threading.Lock()
        self.sse_clients: set[queue.Queue] = set()
        self.sse_lock = threading.Lock()
        self.cpp_bench = self._load_csv_records("results/cpp_hotpath_benchmark.csv")
        self.model_comp = self._load_csv_records("results/model_comparison.csv")
        self.bench_summary = self._load_csv_records("results/benchmark_summary.csv")
        self.cpp_source = self._load_text_file("models/fast_tree.cpp")

        # Pre-warm nominal baselines across workload kinds so drift starts cleanly at ~1.0x
        warm_stream = generate_mixed_stream(n_tasks=20, seed=101, dag_probability=0.5)
        _ = self.runtime.execute_stream(warm_stream, self.engine.decide_concurrent)
        self.engine.reset_adaptation()

        # Background telemetry heartbeat publisher (every 750 ms)
        self._bg_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._bg_thread.start()

    @staticmethod
    def _load_text_file(rel_path: str) -> str:
        full = os.path.join(BASE_DIR, rel_path)
        if os.path.exists(full):
            try:
                with open(full, "r", encoding="utf-8") as f:
                    return f.read()
            except Exception:
                return ""
        return ""

    @staticmethod
    def _load_csv_records(rel_path: str) -> list[dict]:
        full = os.path.join(BASE_DIR, rel_path)
        if os.path.exists(full):
            try:
                return pd.read_csv(full).to_dict(orient="records")
            except Exception:
                return []
        return []

    def subscribe_sse(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=128)
        with self.sse_lock:
            self.sse_clients.add(q)
        return q

    def unsubscribe_sse(self, q: queue.Queue) -> None:
        with self.sse_lock:
            self.sse_clients.discard(q)

    def broadcast(self, event_type: str, payload: dict) -> None:
        msg = f"event: {event_type}\ndata: {json.dumps(payload, default=_json_default)}\n\n"
        with self.sse_lock:
            dead = []
            for q in self.sse_clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self.sse_clients.discard(q)

    def _heartbeat_loop(self) -> None:
        while True:
            time.sleep(0.75)
            with self.sse_lock:
                has_clients = bool(self.sse_clients)
            if has_clients:
                self.broadcast("telemetry", self.get_status_snapshot())

    def get_status_snapshot(self) -> dict:
        return {
            "gpu_mode": GPU_MODE,
            "telemetry": self.monitor.snapshot(),
            "scheduler": self.engine.get_stats(),
            "chaos": {
                "cpu_stress_active": self.chaos.cpu_stress_active,
                "gpu_contention_us": self.chaos.gpu_contention_Delay_us,
            },
            "cpp_benchmark": self.cpp_bench,
            "model_comparison": self.model_comp,
            "benchmark_summary": self.bench_summary,
        }

    def build_preset_stream(self, preset: str, n_tasks: int, seed: int = None, custom_tasks: list = None) -> list[dict]:
        rng = random.Random(seed)
        n_tasks = max(4, min(120, int(n_tasks)))

        if preset == "custom_csv" and custom_tasks:
            out = []
            for idx, item in enumerate(custom_tasks[:120], start=1):
                kind = str(item.get("kind", "matmul")).strip()
                size = int(item.get("size", 1024))
                depth = int(item.get("dependency_depth", 1))
                # FF-180 Section 8 Security: strict bounds validation on external inputs
                validate_task_input(kind, size, depth)
                t = estimate_features(kind, size, dependency_depth=depth, data_on_gpu=0, is_sink=1)
                t.update({"task_id": idx, "dag_id": 0, "dag_type": "custom_upload", "parents": []})
                out.append(t)
            if out:
                return out

        if preset == "irregular_graph":
            stream, tid, did = [], 1, 1
            while len(stream) + 4 <= n_tasks:
                nodes = generate_dag("irregular_graph", rng.choice(["small", "medium", "large"]), tid, did, rng)
                stream.extend(nodes)
                tid += len(nodes)
                did += 1
            while len(stream) < n_tasks:
                k = rng.choice(["graph_pagerank", "spmv"])
                t = estimate_features(k, rng.choice(SWEEP_SIZES[k]), 1, 0, 1)
                t.update({"task_id": tid, "dag_id": 0, "dag_type": "standalone", "parents": []})
                stream.append(t)
                tid += 1
            return stream

        if preset == "transformer_burst":
            stream, tid, did = [], 1, 1
            while len(stream) + 4 <= n_tasks:
                nodes = generate_dag("transformer_block", rng.choice(["medium", "large"]), tid, did, rng)
                stream.extend(nodes)
                tid += len(nodes)
                did += 1
            while len(stream) < n_tasks:
                t = estimate_features("matmul", rng.choice([256, 512, 1024]), 1, 0, 1)
                t.update({"task_id": tid, "dag_id": 0, "dag_type": "standalone", "parents": []})
                stream.append(t)
                tid += 1
            return stream

        if preset == "vision_batch":
            stream, tid, did = [], 1, 1
            while len(stream) + 4 <= n_tasks:
                tpl = rng.choice(["vision_pipeline", "diamond_fusion"])
                nodes = generate_dag(tpl, rng.choice(["small", "medium", "large"]), tid, did, rng)
                stream.extend(nodes)
                tid += len(nodes)
                did += 1
            while len(stream) < n_tasks:
                t = estimate_features("conv2d", rng.choice([32, 64, 128]), 1, 0, 1)
                t.update({"task_id": tid, "dag_id": 0, "dag_type": "standalone", "parents": []})
                stream.append(t)
                tid += 1
            return stream

        if preset == "scientific_hpc":
            stream, tid, did = [], 1, 1
            while len(stream) + 3 <= n_tasks:
                if rng.random() < 0.65:
                    nodes = generate_dag("scientific_pde", rng.choice(["small", "medium", "large"]), tid, did, rng)
                    stream.extend(nodes)
                    tid += len(nodes)
                    did += 1
                else:
                    k = rng.choice(["spmv", "fft", "reduction", "vector_add"])
                    t = estimate_features(k, rng.choice(SWEEP_SIZES[k]), 1, 0, 1)
                    t.update({"task_id": tid, "dag_id": 0, "dag_type": "standalone", "parents": []})
                    stream.append(t)
                    tid += 1
            while len(stream) < n_tasks:
                t = estimate_features("spmv", 50_000, 1, 0, 1)
                t.update({"task_id": tid, "dag_id": 0, "dag_type": "standalone", "parents": []})
                stream.append(t)
                tid += 1
            return stream

        return generate_mixed_stream(n_tasks=n_tasks, seed=seed, dag_probability=0.60)

    def run_stream_action(self, body: dict) -> dict:
        preset = body.get("preset", "mixed_datacenter")
        n_tasks = int(body.get("n_tasks", 32))
        seed = body.get("seed")
        custom_tasks = body.get("custom_tasks")

        tasks = self.build_preset_stream(preset, n_tasks, seed=seed, custom_tasks=custom_tasks)
        with self.exec_lock:
            res = self.runtime.execute_stream(tasks, self.engine.decide_concurrent)
            self.monitor.update_runtime_utilization(res["gpu_utilization"], res["cpu_utilization"])

        payload = {
            "preset": preset,
            "n_tasks": len(tasks),
            "makespan_ms": round(res["makespan_ms"], 3),
            "sum_exec_ms": round(res["sum_exec_ms"], 3),
            "parallel_speedup": round(res["parallel_speedup"], 2),
            "gpu_utilization": round(res["gpu_utilization"], 4),
            "cpu_utilization": round(res["cpu_utilization"], 4),
            "events": res["events"],
            "scheduler": self.engine.get_stats(),
        }
        self.broadcast("stream_result", payload)
        return payload

    def run_race_action(self, body: dict) -> dict:
        n_tasks = max(16, min(100, int(body.get("n_tasks", 60))))
        seed = body.get("seed", random.randint(1, 9999))
        preset = body.get("preset", "mixed_datacenter")
        tasks = self.build_preset_stream(preset, n_tasks, seed=seed)

        from benchmark import (
            make_dynamic_policy,
            make_guided_policy,
            make_work_stealing_policy,
        )
        from fallback_heuristic import heuristic_choice

        # Separate non-feedback runtime for static baselines so baselines don't alter engine drift
        baseline_rt = AsyncHeterogeneousRuntime(
            cpu_workers=self.runtime.cpu_workers,
            simulate_wallclock_gpu=True,
            wait_fn=self.engine.precise_wait_us,
            feedback_fn=None,
            extra_gpu_delay_fn=lambda: self.chaos.gpu_contention_Delay_us,
        )

        contenders = [
            ("Static Scheduling", baseline_rt, lambda f, _c, _g: heuristic_choice(f)),
            ("Guided Scheduling", baseline_rt, make_guided_policy(len(tasks))),
            ("Dynamic Scheduling", baseline_rt, make_dynamic_policy()),
            ("Work-Stealing (Classical)", baseline_rt, make_work_stealing_policy(42)),
            ("Always-GPU", baseline_rt, lambda _f, _c, _g: "GPU"),
            ("Proposed (C++17 + Queue-EFT + Drift-Adapt)", self.runtime, self.engine.decide_concurrent),
        ]

        results = []
        proposed_res = None
        with self.exec_lock:
            for name, rt_inst, pol in contenders:
                r = rt_inst.execute_stream(tasks, pol)
                lats = [e["wall_ms"] for e in r["events"]] if r["events"] else [0.0]
                p99 = float(np.percentile(lats, 99))
                tps = len(tasks) / max(r["makespan_ms"] / 1000.0, 1e-6)
                entry = {
                    "strategy": name,
                    "makespan_ms": round(r["makespan_ms"], 3),
                    "throughput_tps": round(tps, 1),
                    "p99_latency_ms": round(p99, 3),
                    "gpu_utilization": round(r["gpu_utilization"], 4),
                    "cpu_utilization": round(r["cpu_utilization"], 4),
                }
                results.append(entry)
                self.broadcast("race_step", entry)
                if name.startswith("Proposed"):
                    proposed_res = r
                    self.monitor.update_runtime_utilization(r["gpu_utilization"], r["cpu_utilization"])

        static_ms = next(r["makespan_ms"] for r in results if r["strategy"] == "Static Scheduling")
        gpu_ms = next(r["makespan_ms"] for r in results if r["strategy"] == "Always-GPU")
        for r in results:
            r["speedup_vs_cpu"] = round(static_ms / max(r["makespan_ms"], 1e-6), 2)
            r["speedup_vs_gpu"] = round(gpu_ms / max(r["makespan_ms"], 1e-6), 2)

        results.sort(key=lambda x: x["makespan_ms"])
        out = {
            "n_tasks": len(tasks),
            "preset": preset,
            "contenders": results,
            "winner": results[0]["strategy"],
            "proposed_events": proposed_res["events"] if proposed_res else [],
            "proposed_makespan_ms": round(proposed_res["makespan_ms"], 3) if proposed_res else 0.0,
            "scheduler": self.engine.get_stats(),
        }
        self.broadcast("race_complete", out)
        return out

    def toggle_chaos_action(self, body: dict) -> dict:
        if "cpu_stress" in body:
            if body["cpu_stress"]:
                threads = max(2, (os.cpu_count() or 6) - 2)
                self.chaos.start_cpu_stress(num_threads=threads)
            else:
                self.chaos.stop_cpu_stress()
        if "gpu_contention_us" in body:
            self.chaos.set_gpu_contention_us(float(body["gpu_contention_us"]))
        if body.get("reset_drift"):
            self.engine.reset_adaptation()
        snap = self.get_status_snapshot()
        self.broadcast("telemetry", snap)
        return snap

    @staticmethod
    def _encode_png_b64(u8_arr: np.ndarray) -> str:
        if not _PIL_OK:
            return ""
        img = Image.fromarray(u8_arr, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def run_image_dag_action(self, body: dict) -> dict:
        b64_str = body.get("image_base64", "")
        sample_kind = body.get("sample", "geometric")

        if b64_str and _PIL_OK:
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            raw = base64.b64decode(b64_str)
            pil_img = Image.open(io.BytesIO(raw)).convert("L")
            # Cap longest edge at 768px for crisp interactive UI turnaround
            max_dim = max(pil_img.size)
            if max_dim > 768:
                scale = 768.0 / max_dim
                pil_img = pil_img.resize(
                    (max(16, int(pil_img.width * scale)), max(16, int(pil_img.height * scale)))
                )
            in_u8 = np.asarray(pil_img, dtype=np.uint8)
            source_label = body.get("filename", "Uploaded Image")
        else:
            # Generate high-contrast 512x512 multi-frequency scientific test target
            yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
            if sample_kind == "rings":
                r = np.sqrt((xx - 256.0) ** 2 + (yy - 256.0) ** 2)
                pat = 127.5 + 127.5 * np.sin(r * 0.18) * np.cos(xx * 0.04)
            else:
                # Concentric Siemens star + checkerboard edge resolution target
                cx, cy = xx - 256.0, yy - 256.0
                ang = np.arctan2(cy, cx)
                rad = np.hypot(cx, cy)
                star = np.sign(np.sin(16.0 * ang)) * (rad < 200.0)
                grid = (((xx // 32).astype(int) ^ (yy // 32).astype(int)) & 1) * 2.0 - 1.0
                pat = np.where(rad < 200.0, (star + 1.0) * 115.0 + 12.0, (grid + 1.0) * 90.0 + 35.0)
            in_u8 = np.clip(pat, 0, 255).astype(np.uint8)
            source_label = f"Built-in {sample_kind.title()} Test Target (512x512)"

        with self.exec_lock:
            cv_res = run_image_cv_dag(in_u8, engine=self.engine)

        out_u8 = cv_res.pop("processed_image_u8")
        # Build synthetic Gantt-compatible events for the 4 CV stages so UI charts update too
        cursor_ms = 0.0
        stage_events = []
        for st in cv_res["stages"]:
            dur = st["elapsed_ms"]
            stage_events.append({
                "task_id": st["stage"],
                "dag_id": 1,
                "dag_type": "image_cv",
                "dependency_depth": st["stage"],
                "kind": st["kind"],
                "size": st["size"],
                "est_flops": st["est_flops"],
                "est_memory_bytes": st["est_memory_bytes"],
                "compute_intensity": st["compute_intensity"],
                "data_on_gpu": st["data_on_gpu"],
                "predicted_device": st["device"],
                "lane": "GPU-0" if st["device"] == "GPU" else "CPU-0",
                "confidence": st["confidence"],
                "tax_bypassed": st["tax_bypassed"],
                "queue_redirected": False,
                "adaptive_override": False,
                "rule_id": st["rule_id"],
                "rule_summary": st["rule_summary"],
                "decision_latency_us": st["decision_latency_us"],
                "roofline_class": st["roofline_class"],
                "start_ms": round(cursor_ms, 3),
                "end_ms": round(cursor_ms + dur, 3),
                "elapsed_ms": dur,
                "wall_ms": dur,
            })
            cursor_ms += dur

        resp = {
            **cv_res,
            "source_label": source_label,
            "original_png": self._encode_png_b64(in_u8),
            "processed_png": self._encode_png_b64(out_u8),
            "events": stage_events,
            "scheduler": self.engine.get_stats(),
        }
        self.broadcast("image_dag_result", resp)
        return resp

    def run_analyze_zip_action(self, body: dict) -> dict:
        """Static AST analysis + live 4-policy benchmark of a project `.zip`.
        Accepts either a bundled `sample_repo` name or an uploaded `zip_base64`."""
        sample = body.get("sample_repo")
        if sample:
            if sample not in SAMPLE_REPOS:
                raise ValueError(f"Unknown sample repo: {sample!r}")
            path = os.path.join(SAMPLE_REPO_DIR, sample)
            if not os.path.isfile(path):
                raise ValueError(f"Sample archive missing: run `python3 generate_sample_repos.py` ({sample})")
            with open(path, "rb") as fh:
                zip_bytes = fh.read()
            archive_name = sample
            source = "sample"
        else:
            b64_str = body.get("zip_base64", "")
            if not b64_str:
                raise ValueError("Provide `sample_repo` or `zip_base64`.")
            if "," in b64_str[:128]:
                b64_str = b64_str.split(",", 1)[1]
            if len(b64_str) > (MAX_ZIP_UPLOAD_BYTES * 4) // 3 + 8:
                raise ValueError(f"Archive exceeds {MAX_ZIP_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
            try:
                zip_bytes = base64.b64decode(b64_str, validate=True)
            except (ValueError, TypeError) as exc:
                raise ValueError("Upload is not valid base64.") from exc
            if zip_bytes[:4] not in (b"PK\x03\x04", b"PK\x05\x06"):
                raise ValueError("Upload is not a .zip archive (missing PK signature).")
            archive_name = os.path.basename(str(body.get("filename", "uploaded_repo.zip")))[:120] or "uploaded_repo.zip"
            source = "upload"

        with self.exec_lock:
            result = analyze_and_benchmark_zip(
                zip_bytes, archive_name, engine=self.analyzer_engine, cpu_workers=self.cpu_workers
            )
        result["source"] = source
        result["archive_bytes"] = len(zip_bytes)
        result["engine_backend"] = self.analyzer_engine.backend_name
        self.broadcast("repo_analysis", result)
        return result

    def run_execute_compare_action(self, body: dict) -> dict:
        """Isolated Before vs. After execution + regression guardrail benchmark."""
        mode = str(body.get("mode", "mnist_cnn_sync"))
        script_source = body.get("script_source")
        filename = os.path.basename(str(body.get("filename", "custom_script.py")))[:120] or "custom_script.py"
        if script_source is not None and len(str(script_source).encode("utf-8")) > 512 * 1024:
            raise ValueError("Custom script exceeds 512 KB size limit.")
        with self.exec_lock:
            result = run_execute_compare(mode=mode, script_source=script_source, filename=filename)
        self.broadcast("execute_compare", result)
        return result


def make_handler(state: MissionControlState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep terminal output clean during rapid SSE/API polling
            pass

        def _send_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, default=_json_default).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            if length > MAX_REQUEST_BODY_BYTES:
                # Drain nothing; refuse oversized bodies before reading them into memory
                self.close_connection = True
                raise ValueError(f"Request body too large ({length} bytes).")
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw else {}

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                with open(DASHBOARD_HTML, "rb") as f:
                    content = f.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if path == "/api/status":
                self._send_json(state.get_status_snapshot())
                return

            if path == "/api/source":
                self._send_json({
                    "cpp_path": "models/fast_tree.cpp",
                    "engine_backend": state.engine.backend_name,
                    "rules_count": len(state.engine.rules_map),
                    "cpp_source": state.cpp_source,
                })
                return

            if path == "/api/execute_compare_defaults":
                presets = [
                    {"id": k, "title": v["title"], "subtitle": v["subtitle"]}
                    for k, v in BUILTIN_PAIRS.items()
                ]
                self._send_json({
                    "default_custom_script": DEFAULT_CUSTOM_SCRIPT,
                    "presets": presets,
                })
                return

            if path == "/api/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                client_q = state.subscribe_sse()
                try:
                    init_msg = (
                        "event: telemetry\ndata: "
                        + json.dumps(state.get_status_snapshot(), default=_json_default)
                        + "\n\n"
                    )
                    self.wfile.write(init_msg.encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = client_q.get(timeout=10.0)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    state.unsubscribe_sse(client_q)
                return

            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                if path == "/api/run_stream":
                    self._send_json(state.run_stream_action(body))
                elif path == "/api/race":
                    self._send_json(state.run_race_action(body))
                elif path == "/api/chaos":
                    self._send_json(state.toggle_chaos_action(body))
                elif path == "/api/image_dag":
                    self._send_json(state.run_image_dag_action(body))
                elif path == "/api/analyze_zip":
                    self._send_json(state.run_analyze_zip_action(body))
                elif path == "/api/execute_compare":
                    self._send_json(state.run_execute_compare_action(body))
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return Handler


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1] if "sys" in globals() else None
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def main():
    import sys as _sys
    globals()["sys"] = _sys
    parser = argparse.ArgumentParser(description="Heterogeneous AI Scheduler — Live Mission Control")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--port_file", default="")
    parser.add_argument("--cpu_workers", type=int, default=3)
    parser.add_argument("--open_browser", action="store_true")
    args = parser.parse_args()

    state = MissionControlState(cpu_workers=args.cpu_workers)
    server = QuietThreadingHTTPServer((args.host, args.port), make_handler(state))
    actual_port = server.server_address[1]
    if args.port_file:
        with open(args.port_file, "w", encoding="utf-8") as pf:
            pf.write(str(actual_port))
    url = f"http://{args.host}:{actual_port}"

    print("=" * 72)
    print("  AI-DRIVEN HETEROGENEOUS SCHEDULER — MISSION CONTROL LIVE SERVER")
    print(f"  URL:             {url}")
    print(f"  Policy Engine:   {state.engine.backend_name}")
    print(f"  GPU Execution:   {GPU_MODE}")
    print(f"  Sensor Backend:  {state.monitor.gpu_sensor_source}")
    print("=" * 72)

    if args.open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[app] Shutting down Mission Control cleanly...")
    finally:
        state.chaos.stop_all()
        server.server_close()


if __name__ == "__main__":
    main()
