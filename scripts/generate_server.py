# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""generate_server.py -- resident ARDY motion-generation HTTP server for the board.

WHY
---
scripts/generate.py pays the ~4-6s model load on every invocation (~12.2s fresh /
7.3s repeat per 2s clip). Anything that wants to *use* motion generation repeatedly
therefore wants the load paid ONCE, in a resident process -- the same shape as the
bc250 engine_server.py wrapper: stdlib HTTP over a loaded model, one generation at
a time. The 8B-scale text encoder lives in a separate resident service
(bc250-ardy-encoder.service, TEXT_ENCODER_URL); this process only holds the client
plus the denoiser, so its RSS stays small.

WHAT IT DOES
------------
1. At startup: load_text_encoder(mode="api") client, load_model(..., device="cpu",
   text_encoder=...), then one small warmup generation to prove the encoder wiring
   and pay torch's lazy per-process init. The HTTP port opens only after the warmup,
   so a /health 200 means ready.
2. POST /generate {"prompt", "duration"=2.0, "seed"=1234, "diffusion_steps"=null,
   "model"="ARDY-Core-RP-20FPS-Horizon40"} -> {"npz_path", "timings", "joints_md5"}.
   Deterministic per seed: random/np/torch seeded before each generation (same as
   scripts/bench_board.py's seed_everything_local). One generation at a time
   (threading.Lock; the gradio_client encoder call happens inside the request thread
   under that lock).
3. Single-slot MRU model cache: a request naming a model other than the resident one
   releases the resident denoiser, loads the requested checkpoint, generates, and
   keeps it resident. The load cost is reported as timings.model_load_s on those
   requests only.
4. GET /health -> {"status", "model", "generations_served", "busy"}.

Timings split: encode_s is the wall time of the remote encode (measured by wrapping
model.text_encoder, the model's only entry into _encode_text); denoise_s is the
model()+inverse wall minus that encode; post_s covers post_process_motion (Core;
skipped for g1 like scripts/generate.py), the SOMA-77 conversion if applicable,
to_numpy and the npz write; total_s is the whole request under the lock. Model
switches add model_load_s on top of total_s.

USAGE
-----
  # on the board (systemd unit bc250-ardy-generate.service)
  python scripts/generate_server.py

  # from the Mac
  curl -s http://127.0.0.1:9560/health   # via ssh
  curl -s -X POST http://127.0.0.1:9560/generate -d '{"prompt": "A person waves hello.", "duration": 2.0, "seed": 7}'
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

# The board runs this as /home/user/ardy/scripts/generate_server.py with
# WorkingDirectory=/home/user/ardy; script execution puts scripts/ (not the repo
# root) on sys.path, so make the repo root importable explicitly.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ardy.model.registry import resolve_model_name  # noqa: E402
from ardy.motion_rep.tools import length_to_mask  # noqa: E402
from ardy.postprocess import post_process_motion  # noqa: E402
from ardy.skeleton import SOMASkeleton30  # noqa: E402
from ardy.tools import to_numpy  # noqa: E402

HOST = os.environ.get("GENERATE_HOST", "127.0.0.1")
PORT = int(os.environ.get("GENERATE_PORT", "9560"))
DEFAULT_MODEL_NAME = os.environ.get("ARDY_MODEL", "ARDY-Core-RP-20FPS-Horizon40")
TEXT_ENCODER_URL = os.environ.get("TEXT_ENCODER_URL", "http://127.0.0.1:9550/")
TEXT_ENCODER_MODE = os.environ.get("TEXT_ENCODER_MODE", "api")
CHECKPOINTS_DIR = os.environ.get("CHECKPOINTS_DIR")
OUTPUT_DIR = os.environ.get("ARDY_OUT_DIR", "/home/user/ardy-out")
CFG_WEIGHT = 2.0  # scripts/generate.py default text CFG weight

STATE = {"model": None, "resolved": None, "served": 0, "counter": 0}
GEN_LOCK = threading.Lock()  # one generation at a time; encoder call happens under it
MODEL_LOCK = threading.Lock()  # guards resident-model load/swap


class TimedTextEncoder:
    """Passthrough proxy recording the wall time of the last encode call.

    ardy_model._encode_text uses model.text_encoder(texts) and nothing else, so
    forwarding every other attribute (client/device/dtype/.to) to the inner
    encoder keeps load_model's attachment contract unchanged.
    """

    def __init__(self, inner):
        self._inner = inner
        self.last_encode_s = 0.0

    def __call__(self, texts):
        t0 = time.perf_counter()
        out = self._inner(texts)
        self.last_encode_s = time.perf_counter() - t0
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def seed_everything(seed: int) -> None:
    """Same seeding as scripts/bench_board.py's seed_everything_local."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_text_encoder():
    from ardy.model.load_model import load_text_encoder

    return load_text_encoder(mode=TEXT_ENCODER_MODE, url=TEXT_ENCODER_URL)


def _load_resident_model(resolved: str, text_encoder):
    from ardy.model.load_model import load_model

    model = load_model(
        resolved,
        device="cpu",
        checkpoints_dir=CHECKPOINTS_DIR,
        text_encoder=text_encoder,
    )
    model.text_encoder = TimedTextEncoder(model.text_encoder)
    return model


def get_resident_model(resolved: str, text_encoder):
    """Single-slot MRU cache. Returns (model, model_load_s or None).

    The previous denoiser is released BEFORE the new load so peak RAM stays at
    text-encoder service (separate process) + one denoiser; a failed load simply
    leaves the slot empty and the next request retries it.
    """
    with MODEL_LOCK:
        if STATE["resolved"] == resolved and STATE["model"] is not None:
            return STATE["model"], None
        if STATE["model"] is not None:
            print(f"[model] switch {STATE['resolved']} -> {resolved}; releasing resident denoiser", flush=True)
            STATE["model"] = None
            STATE["resolved"] = None
            gc.collect()
        print(f"[model] loading {resolved} ...", flush=True)
        t0 = time.perf_counter()
        model = _load_resident_model(resolved, text_encoder)
        load_s = time.perf_counter() - t0
        STATE["model"] = model
        STATE["resolved"] = resolved
        print(f"[model] loaded {resolved} in {load_s:.1f}s", flush=True)
        return model, load_s


def _select_sample(output: dict, index: int, n_samples: int) -> dict:
    """Extract sample ``index`` from a batched output dict (mirrors generate.py)."""
    return {
        k: (v[index] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == n_samples else v)
        for k, v in output.items()
    }


def _npz_stem(resolved: str, seed: int, text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "gen"
    ts = time.strftime("%Y%m%d-%H%M%S")
    return f"gen{STATE['counter']:04d}_{ts}_{resolved.lower()}_seed{seed:05d}_{slug}"


def save_motion_npz(path: str, motion_dict: dict, fps: float, text: str) -> None:
    """Same npz layout as scripts/generate.py.save_motion_npz."""
    arrays = {k: np.asarray(v) for k, v in motion_dict.items()}
    arrays["fps"] = np.asarray(fps)
    arrays["text"] = np.asarray(text)
    np.savez(path, **arrays)


def generate_one(model, resolved: str, prompt: str, duration: float, seed: int,
                 diffusion_steps) -> dict:
    """One deterministic generation on the resident model (caller holds GEN_LOCK)."""
    fps = model.motion_rep.fps
    num_frames = int(duration * fps)
    if num_frames < 1:
        raise ValueError(f"duration={duration}s gives <1 frame at {fps} fps; increase it.")
    num_base_steps = int(model.diffusion.num_base_steps)
    steps = num_base_steps if diffusion_steps is None else int(diffusion_steps)
    if not 1 <= steps <= num_base_steps:
        raise ValueError(f"diffusion_steps must be in [1, {num_base_steps}], got {steps}.")

    text = prompt.strip()
    t_total = time.perf_counter()

    seed_everything(seed)
    texts = [text]
    lengths = torch.tensor([num_frames], device="cpu")
    pad_mask = length_to_mask(lengths)
    first_heading_angle = torch.zeros(len(texts), device="cpu")  # facing +Z, as generate.py

    t_model = time.perf_counter()
    with torch.no_grad():
        motion = model(
            texts,
            num_frames,
            num_denoising_steps=steps,
            pad_mask=pad_mask,
            first_heading_angle=first_heading_angle,
            motion_mask=None,
            observed_motion=None,
            cfg_weight=CFG_WEIGHT,
        )
        output = model.motion_rep.inverse(motion, is_normalized=True)
    encode_s = float(getattr(model.text_encoder, "last_encode_s", 0.0) or 0.0)
    denoise_s = (time.perf_counter() - t_model) - encode_s

    t_post = time.perf_counter()
    # G1 postprocessing is disabled (does not work well for this model), exactly
    # like scripts/generate.py.
    if "g1" not in resolved.lower():
        corrected = post_process_motion(
            output["local_rot_mats"],
            output["root_positions"],
            output["foot_contacts"],
            model.skeleton,
            constraint_lst=None,
        )
        output.update(corrected)
    if isinstance(model.skeleton, SOMASkeleton30):
        output = model.skeleton.output_to_SOMASkeleton77(output)
    output = to_numpy(output)
    sample = _select_sample(output, 0, 1)  # batch of one -> unbatched arrays

    joints_md5 = hashlib.md5(np.ascontiguousarray(sample["posed_joints"]).tobytes()).hexdigest()

    STATE["counter"] += 1
    npz_path = os.path.join(OUTPUT_DIR, _npz_stem(resolved, seed, text) + ".npz")
    save_motion_npz(npz_path, sample, fps, text)
    post_s = time.perf_counter() - t_post
    total_s = time.perf_counter() - t_total

    return {
        "npz_path": npz_path,
        "timings": {
            "encode_s": round(encode_s, 3),
            "denoise_s": round(denoise_s, 3),
            "post_s": round(post_s, 3),
            "total_s": round(total_s, 3),
        },
        "joints_md5": joints_md5,
        "model": resolved,
        "num_frames": num_frames,
        "denoising_steps": steps,
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the board's journal readable
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def _send(self, obj: dict, code: int = 200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send({
                "status": "ok",
                "model": STATE["resolved"],
                "generations_served": STATE["served"],
                "busy": GEN_LOCK.locked(),
            })
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.startswith("/generate"):
            self._send({"error": "only /generate"}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send({"error": f"bad json: {e}"}, 400)
            return
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            self._send({"error": "missing prompt (string)"}, 400)
            return
        try:
            duration = float(req.get("duration", 2.0))
            seed = int(req.get("seed", 1234))
            diffusion_steps = req.get("diffusion_steps")
            if diffusion_steps is not None:
                diffusion_steps = int(diffusion_steps)
            requested = req.get("model") or DEFAULT_MODEL_NAME
            resolved = resolve_model_name(requested, checkpoints_dir=CHECKPOINTS_DIR)
        except (TypeError, ValueError) as e:
            self._send({"error": f"bad request: {e}"}, 400)
            return

        t0 = time.perf_counter()
        with GEN_LOCK:
            try:
                model, load_s = get_resident_model(resolved, SHARED_TEXT_ENCODER)
                result = generate_one(model, resolved, prompt, duration, seed, diffusion_steps)
            except Exception as e:
                self._send({"error": f"generation failed: {type(e).__name__}: {e}"}, 500)
                return
        if load_s is not None:
            result["timings"]["model_load_s"] = round(load_s, 2)
        STATE["served"] += 1
        print(f"[gen #{STATE['served']}] {resolved} '{prompt[:60]}' seed={seed} "
              f"wall={time.perf_counter() - t0:.2f}s md5={result['joints_md5'][:12]}", flush=True)
        self._send(result)


SHARED_TEXT_ENCODER = None


def warmup(model, resolved: str, attempts: int = 3) -> None:
    """Tiny generation through the full path; proves the encoder wiring and pays
    torch's lazy per-process init so the first real request is clean."""
    last = None
    for i in range(attempts):
        try:
            r = generate_one(model, resolved, "warmup", 1.0, 1234, None)
            print(f"[startup] warmup ok md5={r['joints_md5'][:12]} "
                  f"({r['timings']})", flush=True)
            return
        except Exception as e:  # encoder may still be prewarming
            last = e
            print(f"[startup] warmup attempt {i + 1}/{attempts} failed: {e}", flush=True)
            time.sleep(15)
    raise RuntimeError(f"warmup failed after {attempts} attempts: {last}")


def main() -> int:
    if os.environ.get("ARDY_TORCH_THREADS"):
        torch.set_num_threads(int(os.environ["ARDY_TORCH_THREADS"]))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    resolved = resolve_model_name(DEFAULT_MODEL_NAME, checkpoints_dir=CHECKPOINTS_DIR)
    print(f"[startup] checkpoints_dir={CHECKPOINTS_DIR} model={resolved}", flush=True)

    t0 = time.perf_counter()
    global SHARED_TEXT_ENCODER
    SHARED_TEXT_ENCODER = _build_text_encoder()
    print(f"[startup] text-encoder client ready (mode={TEXT_ENCODER_MODE} "
          f"url={TEXT_ENCODER_URL}) {time.perf_counter() - t0:.1f}s", flush=True)

    model, _ = get_resident_model(resolved, SHARED_TEXT_ENCODER)
    print(f"[startup] resident model ready "
          f"(fps={model.motion_rep.fps} num_base_steps={model.diffusion.num_base_steps} "
          f"num_frames_per_token={model.num_frames_per_token})", flush=True)
    warmup(model, resolved)

    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"generate_server: {resolved} on {HOST}:{PORT} "
          f"(out={OUTPUT_DIR}, one generation at a time)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
