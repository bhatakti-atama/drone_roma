"""Phase 4 A3: Live Kreo Owl Lite real-room arrow visualizer (local 4-bit vLLM + Web HUD).

Captures 16:9 frames from the Kreo Owl Lite webcam (/dev/video0), resizes to the
exact 336x196 training resolution, queries the local RTX 3080 vLLM engine (~7.8 Hz),
overlays the predicted (vx, vy, vz) velocity vector arrow, <think>, and Memory:,
and streams a zero-lag live MJPEG HUD to http://127.0.0.1:8765 with clickable
task buttons, custom instruction box, and keyboard shortcuts (1-6, r, s).
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel
from vllm import LLM, SamplingParams

from data.tokenizer import SYSTEM_PROMPT, MuLawActionTokenizer, load_tokenizer_config
from data.window_dataset import extract_memory_milestone
from eval.parser import parse_generated_step

PRESET_TASKS: dict[str, str] = {
    "1": "Go to the red pad and hold hover.",
    "2": "Go to the blue pad and hold hover.",
    "3": "Go to the green pad and hold hover.",
    "4": "Go to the yellow pad and hold hover.",
    "5": "Detour around the obstacle to reach the red pad.",
    "6": "First hover over the red pad, then fly to the blue pad.",
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Drone ROMA — Kreo Owl Lite Live VLA Arrow Check</title>
<style>
  body { background: #101318; color: #eef2f7; font-family: system-ui, sans-serif; margin: 0; padding: 16px; display: flex; flex-direction: column; align-items: center; }
  h2 { margin: 0 0 10px 0; font-weight: 600; font-size: 18px; color: #7ee7ff; }
  #stream { width: 960px; max-width: 96vw; border-radius: 10px; border: 2px solid #263040; background: #000; }
  .bar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; justify-content: center; max-width: 960px; }
  button { background: #1d2633; color: #eef2f7; border: 1px solid #35455c; border-radius: 6px; padding: 8px 14px; font-size: 14px; cursor: pointer; }
  button:hover { background: #29364a; }
  button.active { border-color: #38bdf8; background: #16324f; color: #7ee7ff; }
  input[type=text] { background: #161c26; color: #fff; border: 1px solid #35455c; border-radius: 6px; padding: 8px 12px; width: 420px; max-width: 75vw; font-size: 14px; }
  .hint { margin-top: 8px; color: #8c9bb0; font-size: 13px; }
</style>
</head>
<body>
  <h2>Drone ROMA — Kreo Owl Lite Live VLA Arrow Check (RTX 3080 W4A16 vLLM)</h2>
  <img id="stream" src="/stream.mjpg" alt="Live VLA Stream" />
  <div class="bar">
    <button onclick="setTask('Go to the red pad and hold hover.')">[1] Red Pad</button>
    <button onclick="setTask('Go to the blue pad and hold hover.')">[2] Blue Pad</button>
    <button onclick="setTask('Go to the green pad and hold hover.')">[3] Green Pad</button>
    <button onclick="setTask('Go to the yellow pad and hold hover.')">[4] Yellow Pad</button>
    <button onclick="setTask('Detour around the obstacle to reach the red pad.')">[5] Obstacle → Red</button>
    <button onclick="setTask('First hover over the red pad, then fly to the blue pad.')">[6] Red → Blue</button>
    <button onclick="resetMem()">[r] Reset Memory</button>
    <button onclick="saveSnap()">[s] Save Snapshot</button>
  </div>
  <div class="bar">
    <input id="customTask" type="text" placeholder="Type any custom instruction and press Enter..." />
    <button onclick="submitCustom()">Send Task</button>
  </div>
  <div class="hint" id="status">Keyboard shortcuts: 1-6 switch task, r reset memory, s save snapshot.</div>
<script>
const presets = {
  '1': 'Go to the red pad and hold hover.',
  '2': 'Go to the blue pad and hold hover.',
  '3': 'Go to the green pad and hold hover.',
  '4': 'Go to the yellow pad and hold hover.',
  '5': 'Detour around the obstacle to reach the red pad.',
  '6': 'First hover over the red pad, then fly to the blue pad.'
};
async function setTask(instr) {
  await fetch('/task', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({instruction: instr})});
  document.getElementById('status').textContent = 'Active task: ' + instr;
}
async function resetMem() {
  await fetch('/reset', {method:'POST'});
  document.getElementById('status').textContent = 'Memory reset.';
}
async function saveSnap() {
  const r = await fetch('/snap', {method:'POST'});
  const d = await r.json();
  document.getElementById('status').textContent = 'Saved snapshot: ' + d.path;
}
function submitCustom() {
  const v = document.getElementById('customTask').value.trim();
  if (v) setTask(v);
}
document.getElementById('customTask').addEventListener('keydown', e => {
  if (e.key === 'Enter') submitCustom();
  e.stopPropagation();
});
document.addEventListener('keydown', e => {
  if (presets[e.key]) setTask(presets[e.key]);
  else if (e.key === 'r') resetMem();
  else if (e.key === 's') saveSnap();
});
</script>
</body>
</html>
"""


class _LatestFrameGrabber:
    """Background 30 Hz webcam capture thread so inference always sees the newest frame."""

    def __init__(self, camera_idx: int, width: int = 1280, height: int = 720) -> None:
        self.cap = cv2.VideoCapture(camera_idx, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(camera_idx)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {camera_idx} (/dev/video{camera_idx})")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.005)

    def read(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def close(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)
        self.cap.release()


def _draw_hud(
    bgr: np.ndarray,
    instruction: str,
    vel: np.ndarray,
    think: str | None,
    milestones: list[str],
    latency_ms: float,
    malformed: bool,
) -> np.ndarray:
    disp = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)
    h, w = disp.shape[:2]
    cx, cy = w // 2, h // 2

    overlay = disp.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (15, 18, 22), -1)
    cv2.rectangle(overlay, (0, h - 42), (w, h), (15, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, disp, 0.28, 0, disp)

    vx, vy, vz, vyaw = float(vel[0]), float(vel[1]), float(vel[2]), float(vel[3])
    speed_xy = math.hypot(vx, vy)
    hz = 1000.0 / max(latency_ms, 1.0)

    cv2.putText(
        disp,
        f"Task: {instruction}",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    mem_str = " | ".join(milestones[-3:]) if milestones else "None"
    status_color = (80, 110, 255) if malformed else (140, 235, 255)
    cv2.putText(
        disp,
        f"v=[{vx:+.2f}, {vy:+.2f}, {vz:+.2f}] m/s | yaw={vyaw:+.2f} | {latency_ms:.0f}ms ({hz:.1f}Hz) | Mem: {mem_str}",
        (14, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        1,
        cv2.LINE_AA,
    )

    # Center XY compass (+vx = right, +vy = forward/up in image)
    cv2.circle(disp, (cx, cy), 120, (70, 70, 70), 1, cv2.LINE_AA)
    cv2.line(disp, (cx - 12, cy), (cx + 12, cy), (90, 90, 90), 1)
    cv2.line(disp, (cx, cy - 12), (cx, cy + 12), (90, 90, 90), 1)

    if speed_xy < 0.08:
        cv2.circle(disp, (cx, cy), 22, (60, 230, 90), 3, cv2.LINE_AA)
        cv2.putText(
            disp,
            "HOVER / ON PAD",
            (cx - 82, cy - 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 255, 110),
            2,
            cv2.LINE_AA,
        )
    else:
        scale_px = 240.0
        ex = int(cx + vx * scale_px)
        ey = int(cy - vy * scale_px)
        cv2.arrowedLine(disp, (cx, cy), (ex, ey), (0, 235, 255), 5, cv2.LINE_AA, tipLength=0.22)

    # Right-side vertical Vz gauge
    gx = w - 42
    gy_top, gy_bot = 110, h - 80
    gy_mid = (gy_top + gy_bot) // 2
    cv2.rectangle(disp, (gx - 8, gy_top), (gx + 8, gy_bot), (50, 50, 50), -1)
    cv2.line(disp, (gx - 14, gy_mid), (gx + 14, gy_mid), (180, 180, 180), 1)
    bar_h = int(np.clip(vz / 0.30, -1.0, 1.0) * ((gy_bot - gy_top) // 2))
    bar_col = (70, 230, 100) if vz >= 0 else (60, 150, 255)
    cv2.rectangle(disp, (gx - 6, min(gy_mid, gy_mid - bar_h)), (gx + 6, max(gy_mid, gy_mid - bar_h)), bar_col, -1)
    cv2.putText(disp, "Vz", (gx - 12, gy_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    if think:
        cv2.putText(
            disp,
            f"<think>{think}</think>",
            (14, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (130, 255, 150),
            1,
            cv2.LINE_AA,
        )
    return disp


class TaskPayload(BaseModel):
    instruction: str


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Kreo Owl Lite real-room arrow visualizer.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (/dev/videoN)")
    parser.add_argument("--model-dir", type=str, default="checkpoints/local_awq_v4/merged_awq_w4a16_v4")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.68)
    parser.add_argument("--dtype", type=str, default="half")
    parser.add_argument("--think-logit-bias", type=float, default=1.0)
    parser.add_argument("--train-width", type=int, default=336)
    parser.add_argument("--train-height", type=int, default=196)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--snap-dir", type=str, default="outputs/webcam_snaps")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    tok_cfg = model_dir / "tokenizer.yaml"
    action_tok = MuLawActionTokenizer(load_tokenizer_config(tok_cfg) if tok_cfg.exists() else None)

    print(f"Loading local W4A16 vLLM model from {model_dir}...")
    llm = LLM(
        model=str(model_dir),
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=512,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 2},
        mm_processor_kwargs={"min_pixels": 28 * 28, "max_pixels": args.train_width * args.train_height},
        trust_remote_code=False,
    )
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=56,
        stop=["</act>"],
        include_stop_str_in_output=True,
        logit_bias={13708: args.think_logit_bias} if args.think_logit_bias != 0.0 else None,
    )

    print(f"Opening Kreo Owl Lite webcam (/dev/video{args.camera})...")
    grabber = _LatestFrameGrabber(args.camera)

    state_lock = threading.Lock()
    state: dict[str, Any] = {
        "instruction": PRESET_TASKS["1"],
        "milestones": [],
        "last_think": None,
        "latest_jpeg": None,
        "latest_hud": None,
        "snap_idx": 0,
        "running": True,
    }

    def _infer_loop() -> None:
        prev_pil: Image.Image | None = None
        while state["running"]:
            bgr = grabber.read()
            if bgr is None:
                time.sleep(0.01)
                continue

            with state_lock:
                instr = str(state["instruction"])
                milestones = list(state["milestones"])
                last_think = state["last_think"]

            t0 = time.perf_counter()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_im = Image.fromarray(rgb).resize((args.train_width, args.train_height), Image.Resampling.BILINEAR)
            frames_pair = [prev_pil if prev_pil is not None else pil_im, pil_im]
            prev_pil = pil_im

            mem_str = " | ".join(milestones[-3:]) if milestones else "None"
            prompt = (
                f"{SYSTEM_PROMPT}\nTask: {instr}\nMemory: {mem_str}\n"
                "<|vision_start|><|image_pad|><|vision_end|>"
                "<|vision_start|><|image_pad|><|vision_end|>"
            )
            out = llm.generate(
                {"prompt": prompt, "multi_modal_data": {"image": frames_pair}},
                sampling_params=sampling,
                use_tqdm=False,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = list(out[0].outputs[0].token_ids)
            parsed = parse_generated_step(
                gen_ids,
                decode_text=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
                action_tok=action_tok,
            )

            with state_lock:
                if parsed.think:
                    state["last_think"] = parsed.think
                    last_think = parsed.think
                    ms = extract_memory_milestone(parsed.think)
                    if ms and (not state["milestones"] or state["milestones"][-1] != ms):
                        state["milestones"].append(ms)
                cur_ms = list(state["milestones"])

            hud = _draw_hud(
                bgr=bgr,
                instruction=instr,
                vel=parsed.chunk[0],
                think=last_think,
                milestones=cur_ms,
                latency_ms=latency_ms,
                malformed=parsed.malformed,
            )
            ok, buf = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                with state_lock:
                    state["latest_jpeg"] = buf.tobytes()
                    state["latest_hud"] = hud

    worker = threading.Thread(target=_infer_loop, daemon=True)
    worker.start()

    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/stream.mjpg")
    def stream_mjpg() -> StreamingResponse:
        def gen():
            while state["running"]:
                with state_lock:
                    jpg = state["latest_jpeg"]
                if jpg is None:
                    time.sleep(0.05)
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
                time.sleep(0.08)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/task")
    def set_task(payload: TaskPayload) -> JSONResponse:
        with state_lock:
            state["instruction"] = payload.instruction.strip()
            state["milestones"] = []
            state["last_think"] = None
        return JSONResponse({"ok": True, "instruction": payload.instruction})

    @app.post("/reset")
    def reset_mem() -> JSONResponse:
        with state_lock:
            state["milestones"] = []
            state["last_think"] = None
        return JSONResponse({"ok": True})

    @app.post("/snap")
    def save_snap() -> JSONResponse:
        snap_dir = Path(args.snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)
        with state_lock:
            hud = state["latest_hud"]
            idx = int(state["snap_idx"])
            state["snap_idx"] = idx + 1
        if hud is None:
            return JSONResponse({"ok": False, "path": ""})
        p = snap_dir / f"snap_{idx:03d}.png"
        cv2.imwrite(str(p), hud)
        return JSONResponse({"ok": True, "path": str(p)})

    print(f"\n>>> Live VLA Arrow HUD ready at: http://{args.host}:{args.port} <<<\n")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        state["running"] = False
        worker.join(timeout=2.0)
        grabber.close()


if __name__ == "__main__":
    main()
