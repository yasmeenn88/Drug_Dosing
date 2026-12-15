"""Dashboard server (stdlib only, no installs). Run from the project root:  uv run app/server.py"""
import json, math, os, sys, webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = (ROOT / "app" / "static").resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # models/ paths are relative to the project root

from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.nn_controller import NNController
from src.controllers.pid_controller import PID
from src.controllers.rl_controller import RLController
from src.controllers.safety_layer import SafetyLayer
from src.evaluation.metrics import compute_metrics
from src.patient.patient_variability import scaled_params
from src.utils.config import FUZZY_TUNED, PID_TUNED, SafetyConfig, SensorConfig, SimConfig
from src.utils.simulation import simulate

CONTROLLERS = ["PID", "Fuzzy", "NN", "RL"]


def build_controller(name, sim):
    if name == "PID":
        return PID(PID_TUNED.Kp, PID_TUNED.Ki, PID_TUNED.Kd, sim.u_min, sim.u_max, sim.dt)
    if name == "Fuzzy":
        f = FUZZY_TUNED
        return FuzzyPI(sim.u_min, sim.u_max, sim.dt, f.e_max, f.de_max, f.u_step, f.y_filter)
    if name == "NN":
        return NNController.from_file("models/nn_controller.npz", sim.u_min, sim.u_max, sim.dt)
    return RLController.from_file("models/rl_ppo.npz", sim.u_min, sim.u_max, sim.dt)


def run_once(name, use_layer, setpoint, V1, k10, noise, delay, freeze, u_max, seed):
    sim = replace(SimConfig(), u_max=u_max)
    ctrl = build_controller(name, sim)
    if use_layer:
        ctrl = SafetyLayer(ctrl, sim, SafetyConfig())
    sensor = SensorConfig(noise_std=noise, delay=delay,
                          dropout_start=freeze[0] if freeze else -1.0,
                          dropout_end=freeze[1] if freeze else -1.0)
    r = simulate(ctrl, scaled_params(V1=V1, k10=k10), setpoint, sim, sensor, seed)
    return r, compute_metrics(r, sim), ctrl


lst = lambda a: [round(float(v), 3) for v in a]
num = lambda v: None if math.isnan(float(v)) else round(float(v), 3)


def simulate_all(p):
    freeze = (3.0, 13.0) if p.get("freeze") else None
    kw = dict(use_layer=bool(p["use_layer"]), setpoint=float(p["setpoint"]), V1=float(p["V1"]),
              k10=float(p["k10"]), noise=float(p["noise"]), delay=float(p["delay"]),
              freeze=freeze, u_max=float(p["u_max"]), seed=1)
    r, m, c = run_once(p["controller"], **kw)
    log = getattr(c, "log", None)  # requested vs delivered (needs the SafetyLayer.log patch)
    compare = {}
    for name in CONTROLLERS:
        try:
            compare[name] = lst(run_once(name, **kw)[0].c_true)
        except FileNotFoundError:
            pass
    warn = []
    if p["controller"] in ("NN", "RL"):
        if kw["u_max"] != 10:
            warn.append("NN/RL were trained with pump max = 10 mg/min.")
        if not 2 <= kw["setpoint"] <= 4.5:
            warn.append("NN/RL were trained with targets 2-4.5.")
        if not (0.6 <= kw["V1"] <= 1.4 and 0.6 <= kw["k10"] <= 1.4):
            warn.append("NN/RL were trained with patients within +-40%.")
    return {"t": lst(r.t), "setpoint": lst(r.setpoint), "c_true": lst(r.c_true), "c_meas": lst(r.c_meas),
            "u": lst(r.u), "u_cmd": lst(log["u_cmd"]) if log else None,
            "faulty": log["faulty"] if log else None,
            "metrics": {k: num(v) for k, v in m.items()},
            "interventions": getattr(c, "n_interventions", 0) * 0.1,
            "compare": compare, "controller": p["controller"], "use_layer": kw["use_layer"],
            "cap": SafetyConfig().c_cap, "u_max": kw["u_max"], "freeze": freeze, "warnings": warn}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        rel = self.path.split("?")[0].lstrip("/") or "index.html"
        f = (STATIC / rel).resolve()
        if not f.is_file() or STATIC not in f.parents:
            return self._send(404, b"not found", "text/plain")
        ctype = {".html": "text/html; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml",
                 ".jpg": "image/jpeg"}.get(f.suffix, "application/octet-stream")
        self._send(200, f.read_bytes(), ctype)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send(200, json.dumps(simulate_all(body)).encode(), "application/json")
        except Exception as e:  # shown in the UI
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)  # لو البورت مشغول الإيرور بيظهر هنا قبل ما المتصفح يفتح
    print(f"Dashboard running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    server.serve_forever()