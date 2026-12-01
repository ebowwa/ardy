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
2. Denoiser backend: if ARDY_ORT_DIR is set and
   <ARDY_ORT_DIR>/<resolved_model>/denoiser_fp32.onnx exists, the CFG-wrapped
   denoiser is swapped for an ORTDenoiser ONNX-Runtime session right after
   load_model (one graph serves every denoising step; the 3x separated-CFG batch
   is inside the graph), logged as "denoiser: ORT fp32 (<path>)". When
   denoiser_fp32_2pass.onnx sits next to it (export_denoiser_ort.py
   --skip-constraint-pass), a second session is built and every w_cstr == 0
   step routes there instead: the separated-CFG combine's constraint term
   cfg_weight_cstr * (out_cstr - out_uncond) (ardy/model/cfg.py:149) is exactly
   zero for w_cstr == 0, so the constraint pass is dead compute for the
   text-only workload this server serves. ARDY_ORT_ONE_SESSION=1 skips the
   3-pass build (2-pass-only resident config, ~0.6 GB lighter). Missing graph
   falls back to the checkpoint's torch denoiser. /health and every response's
   timings record "denoiser_backend": "ort-fp32" | "torch", plus
   "denoiser_2pass" (health) and per-request "denoiser_2pass_calls" (timings)
   as routing proof.
3. Streaming (better-than-real-time continuous motion): POST /stream/start
   {"prompt", "model"?, "seed"?, "crop_history_frames"?, "diffusion_steps"?,
   "constraints"?, "cfg_weight_cstr"=2.0, "total_chunks"=12} encodes
   the prompt ONCE (the encoder service caches embeddings), seeds the session, and
   returns {"session_id", "fps", "chunk_frames" (= gen_horizon_len),
   "num_frames_per_token", "crop_history_frames", "total_chunks", "total_frames"}
   (crop defaults to generate.py's trained-10s-window logic; chunks are bounded so
   constraint conditioning can be prebuilt for the WHOLE duration -- constraint
   frames outside 0 < f < total_frames are rejected with the cap listed). With
   "constraints" (same dict schema as /generate, see CONSTRAINT SCHEMA below) the
   session builds load_constraints_lst + full-duration
   create_conditions_from_constraints_batched(to_normalize=True) ONCE and every
   chunk's _generate_window receives them with the SESSION TOTAL as the window
   total -- __call__-faithful (lines 447-463 do the per-window slicing, history
   masking and -global_transl root translation internally; the fixed total keeps
   later constraints visible in the earlier windows' future regions, exactly like
   the one-shot loop, so a waypoint lands on its frame). Plain sessions keep the
   growing-total loop (future_len == 0, "no declared end") and pass None/None --
   their output is bit-identical to the pre-constraint server. Constraint
   sessions swap in the torch CFG wrapper per chunk (ARDY_ORT_KEEP_TORCH=1, same
   as /generate) and record the chunk's real backend in timings.
   POST /stream/next {"session_id"} advances ONE
   autoregressive chunk -- replicating ardy_model.__call__'s loop exactly:
   _generate_window with the growing total ((k+1)*chunk_frames, so future_len is 0
   every call), the recenter + heading update (lines 655-674 verbatim), then a tail
   decode of the fresh chunk -> {"chunk_npz_path", "chunk_index", "chunk_frames",
   "timings": {"window_s", "decode_s", "total_s", "denoiser_backend"}, "real_time_factor",
   "cumulative_frames", "total_chunks", "chunk_frames_covered"}. /stream/next past
   the total_chunks cap fails with 409. POST /stream/stop {"session_id"} drops the
   session. Chunk decoding skips post_process_motion (per-chunk foot-skate
   correction risks boundary discontinuities) and is TAIL-ONLY: chunk k decodes
   exactly the window the one-shot's get_explicit_motion_from_hybrid_autoregressive
   would use for those frames (the fresh gen_horizon_len frames plus up to
   crop_history_length frames of hybrid history -- the FSQ decoder's temporal
   context -- never the whole session history), so decode_s and memory stay flat
   as the stream grows. Sessions and /generate share GEN_LOCK.
4. POST /generate {"prompt", "duration"=2.0, "seed"=1234, "diffusion_steps"=null,
   "crop_history_frames"=null, "model"="ARDY-Core-RP-20FPS-Horizon40",
   "constraints"=null, "cfg_weight_cstr"=2.0, "postprocess"=true} ->
   {"npz_path", "timings", "joints_md5", "constraints"?, "cfg_weight_cstr"?}.
   crop_history_frames forwards to the
   model's crop_history_length, enabling the same cropped AR loop a stream uses
   (null keeps the historical uncropped loop).
   "constraints" (optional list of dicts, schema at the end of this header) mirrors
   scripts/generate.py's constraint branch exactly: load_constraints_lst ->
   motion_rep.create_conditions_from_constraints_batched(to_normalize=True) ->
   motion_mask/observed_motion passed into model(...) with a (text, constraint)
   cfg tuple; post_process_motion receives the constraint list too. "cfg_weight"
   stays the single text-CFG weight (2.0); "cfg_weight_cstr" (default 2.0) is the
   constraint CFG weight used only when constraints are present. Frames outside
   history_end_idx < frame < num_frames are dropped like the interactive demo
   (from-scratch one-shots have history_end_idx == 0); a constraint left with no
   valid frames is skipped. With constraints the run needs the TORCH denoiser:
   the resident ORT graphs were exported from the text-only workload, so their
   motion_mask/observed_motion inputs are baked out (constraint values would be
   silently zeroed) -- set ARDY_ORT_KEEP_TORCH=1 so the shim retains the torch
   weights and the server can swap them in per request (timings record
   "denoiser_backend": "torch" for those runs). Without that env the request is
   refused with a clear error instead of dropping constraints silently.
   "postprocess"=false skips post_process_motion (generate.py --no-postprocess
   semantics) -- constrained frames are otherwise warped onto the constraint pose
   by the corrector, so false exposes the raw denoiser honoring for measurement.
   Deterministic per seed: random/np/torch seeded before each generation (same as
   scripts/bench_board.py's seed_everything_local). One generation at a time
   (threading.Lock; the gradio_client encoder call happens inside the request thread
   under that lock).

   CONSTRAINT SCHEMA (accepted by ardy.constraints.load_constraints_lst; positions
   are GLOBAL METERS in the generation world frame -- x/z ground plane, y up; the
   conditioning path normalizes internally (to_normalize=True). `frame_indices`
   are generation-frame ints; every per-frame value array must have one entry per
   frame index):

     root2d:        {"type": "root2d", "frame_indices": [f, ...],
                     "root_2d": [[x, z], ...],              # smoothed-root global XZ, meters
                     "global_root_heading": [rad, ...]?}    # optional, radians (cos/sin applied internally)
     fullbody:      {"type": "fullbody", "frame_indices": [f, ...],
                     "local_joints_rot": [[[..[3]] x J] x F],  # LOCAL axis-angle in model-skeleton joint order (Core: 30 joints)
                     "root_positions": [[x, y, z], ...],       # root (pelvis) global positions, meters
                     "root_2d": [[x, z], ...]?}                # optional; defaults to the xz of root_positions
     end-effector:  fullbody fields + "joint_names": ["LeftHand", ...]  (skeleton-resolvable names)
     left-hand | right-hand | left-foot | right-foot:
                    fullbody fields; the joint set is fixed per type (no "joint_names" key)
5. Single-slot MRU model cache: a request naming a model other than the resident one
   releases the resident denoiser, loads the requested checkpoint, generates, and
   keeps it resident. The load cost is reported as timings.model_load_s on those
   requests only.
6. GET /health -> {"status", "model", "generations_served", "busy",
   "denoiser_backend", "denoiser_2pass", "streams_active"}.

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

import collections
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

from ardy.constraints import load_constraints_lst  # noqa: E402
from ardy.model.ardy_model import translate_normalized_root_motion  # noqa: E402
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
ORT_DIR = os.environ.get("ARDY_ORT_DIR")  # holds <model>/denoiser_fp32.onnx (optional)
# ARDY_ORT_ONE_SESSION=1 keeps only the 2-pass no-constraint session resident (saves
# ~0.6 GB); a w_cstr != 0 step then raises instead of silently dropping the guidance term.
ORT_ONE_SESSION = os.environ.get("ARDY_ORT_ONE_SESSION", "") not in ("", "0")
# 2-pass routing is OFF by default: the 2x-batch graph is cosine-identical but NOT
# bit-exact end-to-end (full-generation md5 changes at ULP scale; the ORT batch-2 vs
# batch-3 kernels round differently somewhere along the 10-step loop even though the
# step-0 parity probe is bitwise equal). Set ARDY_ORT_TWOPASS=1 to trade the exact
# md5 contract for the ~1.3x denoiser speedup.
ORT_TWOPASS_ENABLED = os.environ.get("ARDY_ORT_TWOPASS", "") not in ("", "0")
# Constraints need the TORCH CFG wrapper: the exported ORT graphs come from the
# text-only workload, so motion_mask/observed_motion were traced out of the graph
# (the inner denoiser's concat-mode infill would see hardwired zeros). With
# ARDY_ORT_KEEP_TORCH=1 the shim holds a reference to the torch module (~0.6 GB
# stays resident per model) and constraint requests swap it in under GEN_LOCK.
ORT_KEEP_TORCH = os.environ.get("ARDY_ORT_KEEP_TORCH", "") not in ("", "0")
# scripts/generate.py's constraint CFG weight (second float of its two-float default).
CFG_WEIGHT_CSTR = 2.0
# Stream sessions are bounded so constraint conditioning can be prebuilt for the
# whole duration (full-duration motion_mask/observed_motion, like __call__ passes
# to every window). total_chunks default/cap.
DEFAULT_STREAM_TOTAL_CHUNKS = 12
# Cap bounds a session's total chunks. Constraint sessions build full-duration
# conditioning, so the default stays modest; raise via env for long-session soaks
# (state is bounded by the history crop, so chunk cost stays flat — verified).
MAX_STREAM_TOTAL_CHUNKS = int(os.environ.get("ARDY_MAX_TOTAL_CHUNKS", "60"))

STATE = {"model": None, "resolved": None, "backend": "torch", "served": 0, "counter": 0}
SESSIONS: dict = {}  # session_id -> stream state (mutated under GEN_LOCK)
GEN_LOCK = threading.Lock()  # one generation at a time; encoder call happens under it
MODEL_LOCK = threading.Lock()  # guards resident-model load/swap


class HttpError(Exception):
    """Carries an HTTP status code from a handler back to do_POST."""

    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code


def _default_history_frames(fps: float, gen_horizon_len: int, num_frames_per_token: int) -> int:
    """Longest history that, with the generation horizon, fits the trained 10s window.

    Verbatim logic from scripts/generate.py._default_history_frames: without history
    cropping, attention grows with output length and long generations degrade into jitter.
    """
    max_window_len = (int(10 * fps) // num_frames_per_token) * num_frames_per_token
    return ((max_window_len - gen_horizon_len) // num_frames_per_token) * num_frames_per_token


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


class ORTDenoiser:
    """Drop-in replacement for model.denoiser (the CFG wrapper): forwards to ONNX Runtime.

    Copied from scripts/experiments/bench_ort_board.py (the trial that passed the
    identity gate: cosine >= 0.9999999999998 vs torch). The torch module is captured
    only long enough to read the light runtime attributes (motion_rep, token/frame
    dims), then released — UNLESS ARDY_ORT_KEEP_TORCH=1 keeps it as self.torch_denoiser
    for constraint requests, whose observed_motion/motion_mask inputs the exported
    graphs do not carry (see generate_one). One graph serves every denoising step
    because ``timesteps`` stayed a runtime input.

    2-PASS ROUTING: when <ARDY_ORT_DIR>/<model>/denoiser_fp32_2pass.onnx exists (exported
    with export_denoiser_ort.py --skip-constraint-pass), a second session is built and used
    for every step whose cfg_weight_cstr == 0.0. The separated-CFG combine
    (ardy/model/cfg.py:149) is

        out_uncond + w_text*(out_text - out_uncond) + w_cstr*(out_cstr - out_uncond)

    so with w_cstr == 0 the constraint pass (batch element 1) contributes exactly zero and
    the 2x-batch graph is equivalent; w_cstr != 0 steps route to the full 3-pass session.
    Both graphs share the same input names (batch is doubled/tripled inside the graph), so
    the feed logic is unchanged.
    """

    def __init__(self, onnx_path, inner, threads=8, twopass_path=None, threepass=True,
                 cstrcap_path=None):
        import onnxruntime as ort

        # Capture the light runtime attributes (ardy_model.py
        # and latent_utils.py: motion_rep / num_frames_per_token / nframe_root_dim /
        # latent_embedding_dim; train/eval via the eval/train methods below). With
        # ARDY_ORT_KEEP_TORCH=1 the torch module is ALSO retained as
        # self.torch_denoiser so constraint requests can run the real CFG wrapper
        # (the ORT graphs bake out motion_mask/observed_motion); that keeps ~0.6 GB
        # of fp32 weights per resident model alive. The only
        # runtime access that would otherwise need the torch module is denoiser.model inside
        # ArdyModel.warmup() — a torch.compile warm-up utility that ORT replaces.
        self.torch_denoiser = inner if ORT_KEEP_TORCH else None
        for name in ("motion_rep", "num_frames_per_token", "nframe_root_dim", "latent_embedding_dim"):
            setattr(self, name, getattr(inner, name))
        del inner
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.twopass_path = twopass_path
        self.session = None
        self.session_2pass = None
        if onnx_path and threepass:
            self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        if twopass_path:
            try:
                self.session_2pass = ort.InferenceSession(twopass_path, so, providers=["CPUExecutionProvider"])
            except Exception as e:  # keep serving on the 3-pass session if the 2nd build fails
                print(f"[denoiser] 2-pass session unavailable ({type(e).__name__}: {e}); "
                      f"every step uses the 3-pass graph", flush=True)
                self.twopass_path = None
        # CONSTRAINT-CAPABLE session (export_denoiser_ort_constraintcap.py): the same
        # CFG wrapper with motion_mask/observed_motion traced as RUNTIME inputs. When
        # present, constraint requests run ORT directly instead of swapping the torch
        # CFG wrapper in per request. Safe for plain requests too (gate 0:
        # scripts/experiments/gate0_zeros_vs_none.py — zero masks are bit-identical
        # to None in torch), but plain traffic keeps the existing 2/3-pass sessions
        # and md5 contract; only requests that actually carry constraint tensors
        # route here.
        self.session_cstrcap = None
        self.cstrcap_calls = 0
        if cstrcap_path:
            try:
                self.session_cstrcap = ort.InferenceSession(cstrcap_path, so, providers=["CPUExecutionProvider"])
                print(f"[denoiser] constraint-capable session ready: {cstrcap_path}", flush=True)
            except Exception as e:  # constraint requests fall back to the torch swap
                print(f"[denoiser] constraint-capable session unavailable ({type(e).__name__}: {e}); "
                      f"constraint requests keep the torch swap", flush=True)
                self.session_cstrcap = None
        if self.session is None and self.session_2pass is None:
            raise RuntimeError("no ONNX session could be built")
        # NOTE: the graphs intentionally differ in input sets -- the traced 3-pass graph
        # constant-folded the w_cstr==0 combine term away (no cfg_weight_cstr input), the
        # 2-pass graph keeps it as an unused optional. Each session is fed by its OWN
        # input names at call time, so no equality assert here.
        self.calls = 0
        self.twopass_calls = 0

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def parameters(self, recurse=True):
        return iter(())

    def children(self):
        return iter(())

    def __getattr__(self, name):
        raise AttributeError(
            f"ORTDenoiser released the torch denoiser after building the session "
            f"(ARDY_ORT_KEEP_TORCH unset); '{name}' is not available (captured: "
            f"motion_rep, num_frames_per_token, nframe_root_dim, latent_embedding_dim, "
            f"torch_denoiser when kept; __call__/eval/train/parameters)."
        )

    def __call__(
        self,
        cfg_weight_text, cfg_weight_cstr, x, history_len, generation_len, future_len,
        history_mask, generation_mask, future_mask, history_token_mask,
        generation_token_mask, future_token_mask, text_feat, text_feat_pad_mask,
        timesteps, first_heading_angle, motion_mask=None, observed_motion=None,
    ):
        values = {
            "cfg_weight_text": cfg_weight_text, "cfg_weight_cstr": cfg_weight_cstr,
            "x": x, "history_len": history_len, "generation_len": generation_len,
            "future_len": future_len, "history_mask": history_mask,
            "generation_mask": generation_mask, "future_mask": future_mask,
            "history_token_mask": history_token_mask, "generation_token_mask": generation_token_mask,
            "future_token_mask": future_token_mask, "text_feat": text_feat,
            "text_pad_mask": text_feat_pad_mask, "timesteps": timesteps,
            "first_heading_angle": first_heading_angle, "motion_mask": motion_mask,
            "observed_motion": observed_motion,
        }
        # Route on the constraint guidance weight (cfg.py:149): exactly zero -> the
        # constraint pass cannot change the output, run the 2x-batch graph. Anything
        # else -> the full 3x-batch separated-CFG graph.
        session = self.session
        if self.session_2pass is not None and float(cfg_weight_cstr.flatten()[0]) == 0.0:
            session = self.session_2pass
            self.twopass_calls += 1
        elif self.session is None:
            raise ValueError(
                "cfg_weight_cstr != 0 requires the 3-pass session, which is not resident "
                "(2-pass-only configuration); refusing to silently drop the guidance term."
            )
        if (motion_mask is not None or observed_motion is not None) and self.session_cstrcap is not None:
            # Constraint tensors present: the constraint-capable session takes them as
            # runtime inputs, replacing the torch swap entirely for this call.
            session = self.session_cstrcap
            self.cstrcap_calls += 1
        feed = {}
        for name in (i.name for i in session.get_inputs()):
            t = values[name]
            if t is None:
                raise ValueError(f"session input {name} got None at runtime")
            if t.dtype == torch.bfloat16:
                # numpy has no bfloat16 (the API text encoder serves bf16 features;
                # the bench's zero-stub encoder was fp32 so the trial never saw
                # this). The exported graph runs fp32 and the torch denoiser's
                # first arithmetic promotes bf16->fp32 anyway, so this cast is
                # value-exact.
                t = t.to(torch.float32)
            feed[name] = t.numpy()
        out = session.run(None, feed)[0]
        self.calls += 1
        return torch.from_numpy(out)


def _build_text_encoder():
    from ardy.model.load_model import load_text_encoder

    return load_text_encoder(mode=TEXT_ENCODER_MODE, url=TEXT_ENCODER_URL)


def _maybe_apply_ort(model, resolved: str, onnx_path=None):
    """Swap the CFG-wrapped denoiser for ORT fp32 session(s) when the model's exported
    graph(s) exist under ARDY_ORT_DIR. Returns (backend, onnx_path|None).

    The swap goes through model._modules: assigning a non-nn.Module object to
    model.denoiser directly raises TypeError, while _modules keeps
    denoising_step/sampler/decode 100% PyTorch with only the per-step CFG-wrapped
    forward running in ORT. A missing graph file falls back to torch silently; a
    failed session build falls back with one logged line, so a resident server
    never crash-loops on a bad export.

    When <dir>/denoiser_fp32_2pass.onnx also exists AND ARDY_ORT_TWOPASS=1, it is built as
    the second session and serves every w_cstr == 0 step (see the ORTDenoiser docstring for
    the identity argument and its current limit: cosine-exact, not bit-exact). Default OFF
    keeps the served md5 identical to the 3-pass graph. ARDY_ORT_ONE_SESSION=1 skips the
    3-pass build to save ~0.6 GB, making 2-pass the resident default.
    """
    if not ORT_DIR and not onnx_path:
        return "torch", None
    onnx_path = onnx_path or os.path.join(ORT_DIR, resolved, "denoiser_fp32.onnx")
    twopass_path = os.path.join(os.path.dirname(onnx_path), "denoiser_fp32_2pass.onnx")
    cstrcap_path = os.path.join(os.path.dirname(onnx_path), "denoiser_fp32_constraintcap.onnx")
    has_3pass = os.path.exists(onnx_path)
    has_2pass = os.path.exists(twopass_path) and ORT_TWOPASS_ENABLED
    has_cstrcap = os.path.exists(cstrcap_path)
    if not has_3pass and not has_2pass:
        return "torch", None
    try:
        shim = ORTDenoiser(
            onnx_path if has_3pass else None,
            model.denoiser,
            threads=torch.get_num_threads(),
            twopass_path=twopass_path if has_2pass else None,
            threepass=not ORT_ONE_SESSION,
            cstrcap_path=cstrcap_path if has_cstrcap else None,
        )
        model._modules["denoiser"] = shim
        # HybridMotionConverter.from_model() kept its own reference to the torch
        # wrapper, which alone would keep the ~0.6 GB of fp32 weights resident.
        # The hybrid only reads light attributes off denoiser (motion_rep,
        # num_frames_per_token, nframe_root_dim — all carried by the shim), so
        # point it at the shim too and let the torch weights free.
        if getattr(model, "hybrid", None) is not None:
            model.hybrid.denoiser = shim
    except Exception as e:
        print(f"[model] ORT denoiser unavailable ({type(e).__name__}: {e}); using torch", flush=True)
        return "torch", None
    sessions = "3-pass" if shim.session is not None else ""
    if shim.session_2pass is not None:
        sessions = (sessions + "+2-pass" if sessions else "2-pass")
    if shim.session_cstrcap is not None:
        sessions = (sessions + "+constraintcap" if sessions else "constraintcap")
    print(f"[model] denoiser sessions: {sessions or 'none'}", flush=True)
    return "ort-fp32", shim.twopass_path or onnx_path


def _load_resident_model(resolved: str, text_encoder):
    from ardy.model.load_model import load_model

    model = load_model(
        resolved,
        device="cpu",
        checkpoints_dir=CHECKPOINTS_DIR,
        text_encoder=text_encoder,
    )
    model.text_encoder = TimedTextEncoder(model.text_encoder)
    backend, onnx_path = _maybe_apply_ort(model, resolved)
    if onnx_path is not None:
        print(f"denoiser: ORT fp32 ({onnx_path})", flush=True)
    return model, backend


MODEL_SLOTS = int(os.environ.get("ARDY_MODEL_SLOTS", "2"))  # LRU cap; 1 = old behavior
MODEL_LRU: "collections.OrderedDict[str, dict]" = collections.OrderedDict()


def get_resident_model(resolved: str, text_encoder):
    """LRU model cache (default 2 slots: Core + G1 resident simultaneously).

    Returns (model, model_load_s or None). A hit costs nothing; a miss loads and
    evicts the oldest slot beyond the cap (the previous denoiser is released
    BEFORE the new load so peak RAM stays bounded). ARDY_MODEL_SLOTS=1 restores
    the old single-slot behavior (a switch releases and reloads).
    """
    with MODEL_LOCK:
        slot = MODEL_LRU.get(resolved)
        if slot is not None:
            MODEL_LRU.move_to_end(resolved)
            STATE["resolved"] = resolved
            STATE["model"] = slot["model"]
            STATE["backend"] = slot["backend"]
            return slot["model"], None
        if resolved in MODEL_LRU:
            del MODEL_LRU[resolved]
        while len(MODEL_LRU) >= max(1, MODEL_SLOTS):
            oldest, _slot = MODEL_LRU.popitem(last=False)
            print(f"[model] evicting {oldest} (LRU cap {MODEL_SLOTS}); releasing resident denoiser", flush=True)
            gc.collect()
        print(f"[model] loading {resolved} ...", flush=True)
        t0 = time.perf_counter()
        model, backend = _load_resident_model(resolved, text_encoder)
        load_s = time.perf_counter() - t0
        MODEL_LRU[resolved] = {"model": model, "backend": backend}
        STATE["model"] = model
        STATE["resolved"] = resolved
        STATE["backend"] = backend
        print(f"[model] loaded {resolved} in {load_s:.1f}s (denoiser: {backend})", flush=True)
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


# Keys that are NOT per-frame value arrays inside a constraint dict (everything else
# whose list length equals len(frame_indices) is sliced with the kept frames).
_CONSTRAINT_NON_FRAME_KEYS = {"type", "joint_names"}


def _filter_constraint_frames(constraints: list, num_frames: int, history_end_idx: int = 0) -> list:
    """Drop per-frame constraint entries outside the generation window, demo-style.

    scripts/interactive_demo/gen_constraints.py.compute_model_constraints_lst keeps
    only frames with history_end_idx < frame_idx < num_frames (a from-scratch one-shot
    has history_end_idx == 0, so frame 0 and the nonexistent future are dropped);
    constraints left without any valid frame are skipped entirely. Applied to the raw
    dicts so every per-frame value array stays aligned with frame_indices.
    """
    filtered = []
    for c in constraints:
        if not isinstance(c, dict):
            raise ValueError(f"each constraint must be a dict, got {type(c).__name__}")
        ctype = c.get("type")
        if ctype not in ("root2d", "fullbody", "end-effector",
                         "left-hand", "right-hand", "left-foot", "right-foot"):
            raise ValueError(f"unknown constraint type {ctype!r} (accepted: "
                             f"root2d, fullbody, end-effector, left-hand, right-hand, left-foot, right-foot)")
        fi = c.get("frame_indices")
        if not isinstance(fi, list) or not fi:
            raise ValueError(f"constraint {ctype!r} needs a non-empty 'frame_indices' list")
        keep = [i for i, f in enumerate(fi) if history_end_idx < int(f) < num_frames]
        if len(keep) < len(fi):
            print(f"[constraints] {ctype}: dropping {len(fi) - len(keep)} frame(s) "
                  f"outside ({history_end_idx}, {num_frames})", flush=True)
        if not keep:
            print(f"[constraints] {ctype}: no frames left in range; skipped", flush=True)
            continue

        def _slice(v):
            if isinstance(v, list) and len(v) == len(fi):
                return [v[i] for i in keep]
            return v

        filtered.append({k: (v if k in _CONSTRAINT_NON_FRAME_KEYS else _slice(v)) for k, v in c.items()})
    return filtered


def _swap_in_torch_denoiser(model) -> object:
    """Point the model at the torch CFG wrapper for a constraint generation.

    Returns the token to restore (the ORT shim) or None when the model already runs
    torch. Raises with a clear operator action when the shim exists but the torch
    weights were released (ARDY_ORT_KEEP_TORCH unset): running constraints on the
    exported graphs would silently zero the constraint values.
    """
    shim = model._modules.get("denoiser")
    torch_denoiser = getattr(shim, "torch_denoiser", None)
    if torch_denoiser is None:
        if isinstance(shim, ORTDenoiser):
            raise ValueError(
                "constraints require the torch denoiser but this resident model's ORT "
                "shim released it (the exported graphs bake out motion_mask/"
                "observed_motion). Set ARDY_ORT_KEEP_TORCH=1 on the service and restart."
            )
        return None  # already torch
    model._modules["denoiser"] = torch_denoiser
    if getattr(model, "hybrid", None) is not None:
        # The hybrid only reads light attributes off denoiser; keep it consistent
        # with whatever module denoising_step will actually call.
        model.hybrid.denoiser = torch_denoiser
    return shim


def _restore_denoiser(model, token) -> None:
    if token is None:
        return
    model._modules["denoiser"] = token
    if getattr(model, "hybrid", None) is not None:
        model.hybrid.denoiser = token


def generate_one(model, resolved: str, prompt: str, duration: float, seed: int,
                 diffusion_steps, backend: str = "torch",
                 crop_history_frames=None, constraints=None,
                 cfg_weight_cstr=None, postprocess=True) -> dict:
    """One deterministic generation on the resident model (caller holds GEN_LOCK).

    crop_history_frames forwards to ArdyModel.__call__'s crop_history_length so a
    one-shot can run the SAME cropped autoregressive loop as a stream session
    (None keeps the default uncropped loop -- the historical /generate behavior).
    Without it, a long one-shot denoises against the full growing history while
    the stream crops, which is not an apples-to-apples equivalence comparison.

    constraints (list of load_constraints_lst dicts) mirrors scripts/generate.py's
    constraint branch: out-of-range frames are dropped demo-style (0 < f < num_frames
    for a from-scratch one-shot), load_constraints_lst builds the constraint objects,
    create_conditions_from_constraints_batched(to_normalize=True) produces
    observed_motion/motion_mask, and model() gets cfg_weight=(text, cstr). Constraint
    runs swap the ORT shim for the retained torch CFG wrapper (the exported graphs
    bake out the constraint inputs) and restore it before returning. cfg_weight_cstr
    defaults to CFG_WEIGHT_CSTR (2.0) and is only used with constraints; the text-only
    path keeps the single-float cfg_weight so its md5 contract is untouched.
    """
    fps = model.motion_rep.fps
    npt = model.num_frames_per_token
    num_frames = int(duration * fps)
    if num_frames < 1:
        raise ValueError(f"duration={duration}s gives <1 frame at {fps} fps; increase it.")
    num_base_steps = int(model.diffusion.num_base_steps)
    steps = num_base_steps if diffusion_steps is None else int(diffusion_steps)
    if not 1 <= steps <= num_base_steps:
        raise ValueError(f"diffusion_steps must be in [1, {num_base_steps}], got {steps}.")
    if crop_history_frames is not None:
        crop_history_frames = int(crop_history_frames)
        if crop_history_frames < npt or crop_history_frames % npt != 0:
            raise ValueError(
                f"crop_history_frames must be a positive multiple of {npt}, got {crop_history_frames}")

    # Load constraints (scripts/generate.py lines ~215-249). From-scratch one-shots
    # have history_end_idx == 0, so only 0 < frame < num_frames survive the filter.
    constraint_lst = []
    if constraints:
        if not isinstance(constraints, list):
            raise ValueError("constraints must be a list of constraint dicts")
        filtered = _filter_constraint_frames(constraints, num_frames)
        if filtered:
            constraint_lst = load_constraints_lst(filtered, model.skeleton)
    w_cstr = CFG_WEIGHT_CSTR if cfg_weight_cstr is None else float(cfg_weight_cstr)
    cfg_weight = (CFG_WEIGHT, w_cstr) if constraint_lst else CFG_WEIGHT

    text = prompt.strip()
    t_total = time.perf_counter()

    seed_everything(seed)
    texts = [text]
    lengths = torch.tensor([num_frames], device="cpu")
    pad_mask = length_to_mask(lengths)
    first_heading_angle = torch.zeros(len(texts), device="cpu")  # facing +Z, as generate.py

    observed_motion, motion_mask = None, None
    if constraint_lst:
        for constraint in constraint_lst:
            print(f"[constraints] {type(constraint).__name__} on frames "
                  f"{constraint.frame_indices.tolist()}", flush=True)
        observed_motion, motion_mask = model.motion_rep.create_conditions_from_constraints_batched(
            constraint_lst,
            lengths,
            to_normalize=True,
            device="cpu",
        )

    shim = model._modules.get("denoiser")
    twopass_before = getattr(shim, "twopass_calls", 0)
    # Constraint requests run the torch CFG wrapper (the plain graphs bake out the
    # constraint inputs) UNLESS the constraint-capable session is resident, in which
    # case the ORT shim takes the real motion_mask/observed_motion directly.
    cstrcap_ready = (
        constraint_lst and isinstance(shim, ORTDenoiser)
        and getattr(shim, "session_cstrcap", None) is not None
    )
    restore_token = _swap_in_torch_denoiser(model) if (constraint_lst and not cstrcap_ready) else None
    ran_torch = restore_token is not None

    def _generate_and_decode():
        with torch.no_grad():
            motion = model(
                texts,
                num_frames,
                num_denoising_steps=steps,
                pad_mask=pad_mask,
                first_heading_angle=first_heading_angle,
                motion_mask=motion_mask,
                observed_motion=observed_motion,
                cfg_weight=cfg_weight,
                crop_history_length=crop_history_frames,
            )
            return model.motion_rep.inverse(motion, is_normalized=True)

    t_model = time.perf_counter()
    try:
        output = _generate_and_decode()
    except Exception:
        if not (constraint_lst and not ran_torch):
            raise
        # constraint-capable session failed mid-request: fall back to the torch CFG
        # wrapper (pre-change behavior). Seeding is reset so the retry replays the
        # exact noise sequence; the failed ORT attempt leaves no model state behind.
        print("[constraints] constraint-capable ORT failed; falling back to the torch CFG wrapper",
              flush=True)
        seed_everything(seed)
        restore_token = _swap_in_torch_denoiser(model)
        ran_torch = restore_token is not None
        try:
            output = _generate_and_decode()
        finally:
            _restore_denoiser(model, restore_token)
            restore_token = None
    finally:
        _restore_denoiser(model, restore_token)
    encode_s = float(getattr(model.text_encoder, "last_encode_s", 0.0) or 0.0)
    denoise_s = (time.perf_counter() - t_model) - encode_s

    t_post = time.perf_counter()
    # G1 postprocessing is disabled (does not work well for this model), exactly
    # like scripts/generate.py, which also forwards the constraint list so
    # constrained frames are protected -- in fact warped onto the constraint pose
    # -- by the foot-skate corrector. postprocess=False skips it entirely so the
    # raw model honoring can be measured (generate.py --no-postprocess semantics).
    if "g1" not in resolved.lower() and postprocess:
        corrected = post_process_motion(
            output["local_rot_mats"],
            output["root_positions"],
            output["foot_contacts"],
            model.skeleton,
            constraint_lst=constraint_lst or None,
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

    result = {
        "npz_path": npz_path,
        "timings": {
            "encode_s": round(encode_s, 3),
            "denoise_s": round(denoise_s, 3),
            "post_s": round(post_s, 3),
            "total_s": round(total_s, 3),
            # The backend that actually ran this generation: constraint runs execute
            # the torch CFG wrapper even when an ORT shim is resident.
            "denoiser_backend": "torch" if ran_torch else backend,
            # Proof of routing: a text-only request (w_cstr==0) must run every denoising
            # step through the 2-pass graph when that session is resident.
            "denoiser_2pass_calls": max(0, getattr(shim, "twopass_calls", 0) - twopass_before)
            if shim is not None else 0,
        },
        "joints_md5": joints_md5,
        "model": resolved,
        "num_frames": num_frames,
        "denoising_steps": steps,
    }
    if constraint_lst:
        result["constraints"] = [
            {"type": type(c).__name__, "name": c.name, "frame_indices": c.frame_indices.tolist()}
            for c in constraint_lst
        ]
        result["cfg_weight_cstr"] = w_cstr
    if not postprocess:
        result["postprocess"] = False
    return result


# --- streaming sessions ------------------------------------------------------
#
# Replicates ardy_model.__call__'s autoregressive loop (ardy_model.py lines
# ~614-699) one chunk per /stream/next call: the prompt is encoded once at
# /stream/start, each call generates the next gen_horizon_len-frame window via
# model._generate_window, recenters (lines 655-674 verbatim, including the
# heading update when history cropping is on), and decodes just the fresh
# chunk to an npz. total_frames for the masks is the growing number the loop
# would see after this many chunks ((k+1)*chunk_frames), so future_len is 0 on
# every call -- i.e. each chunk is generated as the final chunk of its own
# generation, the honest semantic for a stream with no declared end (the
# future region is zeros in forward too). Chunk decoding deliberately skips
# post_process_motion: per-chunk foot-skate correction risks boundary
# discontinuities, and continuity across chunk boundaries is the point of a
# stream. Decoding is tail-only: chunk k decodes exactly the window
# get_explicit_motion_from_hybrid_autoregressive decodes for its k-th generation
# window in the one-shot -- up to crop_history_length frames of hybrid history
# before the fresh gen_horizon_len frames -- so decode cost is O(chunk + crop),
# flat across the stream length instead of growing with it (the v1 decode
# re-decoded the whole session history every chunk).


def _stream_encode_once(model, prompt: str):
    """Encode the session prompt once (the encoder service caches embeddings)."""
    with torch.no_grad():
        return model._encode_text([prompt.strip()])


def stream_start(model, resolved: str, prompt: str, seed: int, diffusion_steps,
                 crop_history_frames, constraints=None, cfg_weight_cstr=None,
                 total_chunks=None) -> dict:
    fps = model.motion_rep.fps
    npt = model.num_frames_per_token
    chunk_frames = model.gen_horizon_len
    num_base_steps = int(model.diffusion.num_base_steps)
    steps = num_base_steps if diffusion_steps is None else int(diffusion_steps)
    if not 1 <= steps <= num_base_steps:
        raise HttpError(f"diffusion_steps must be in [1, {num_base_steps}], got {steps}", 400)
    if crop_history_frames is None:
        crop = _default_history_frames(fps, chunk_frames, npt)
    else:
        crop = int(crop_history_frames)
        if crop < npt or crop % npt != 0:
            raise HttpError(f"crop_history_frames must be a positive multiple of {npt}, got {crop}", 400)

    # Session length cap (chunks are bounded so constraint arrays can be prebuilt
    # for the WHOLE duration, like __call__ passes one full-duration mask to every
    # window). Defaults to 12 chunks.
    chunks = DEFAULT_STREAM_TOTAL_CHUNKS if total_chunks is None else int(total_chunks)
    if not 1 <= chunks <= MAX_STREAM_TOTAL_CHUNKS:
        raise HttpError(f"total_chunks must be in [1, {MAX_STREAM_TOTAL_CHUNKS}], got {chunks}", 400)
    total_frames = chunks * chunk_frames

    # Constraints (same dict schema as /generate): rejected -- not dropped -- when
    # any frame falls outside the bounded session, so a typo'd absolute frame
    # cannot silently no-op a persistent session. Build the constraint list and
    # the full-duration observed_motion/motion_mask ONCE here; every chunk's
    # _generate_window slices them internally (history_start_frame onward, history
    # frames masked out, roots translated by -global_transl) exactly like
    # __call__ lines 447-463 do for the one-shot loop.
    constraint_lst = []
    if constraints:
        if not isinstance(constraints, list) or not all(isinstance(c, dict) for c in constraints):
            raise HttpError("constraints must be a list of constraint dicts", 400)
        for c in constraints:
            for f in c.get("frame_indices", []):
                if not 0 < int(f) < total_frames:
                    raise HttpError(
                        f"constraint frame {f} outside the bounded session: total_chunks={chunks} "
                        f"x chunk_frames={chunk_frames} = {total_frames} frames "
                        f"({total_frames / fps:.1f}s at {fps} fps); raise total_chunks or move the frame", 400)
        constraint_lst = load_constraints_lst(constraints, model.skeleton)
    w_cstr = CFG_WEIGHT_CSTR if cfg_weight_cstr is None else float(cfg_weight_cstr)
    cfg_weight = (CFG_WEIGHT, w_cstr) if constraint_lst else CFG_WEIGHT

    seed_everything(seed)
    text_feat, text_pad_mask = _stream_encode_once(model, prompt)
    # Same per-session diffusion init as __call__ lines 622-628 (denoising_step
    # re-derives it per call; this mirrors the loop's entry state).
    steps_tensor = torch.tensor([steps], device=model.device)
    indices = list(range(steps))[::-1]
    use_timesteps = model.diffusion.space_timesteps(steps_tensor[0])[0]
    model.diffusion.calc_diffusion_vars(use_timesteps)

    observed_motion, motion_mask = None, None
    if constraint_lst:
        lengths = torch.tensor([total_frames], device="cpu")
        observed_motion, motion_mask = model.motion_rep.create_conditions_from_constraints_batched(
            constraint_lst,
            lengths,
            to_normalize=True,
            device="cpu",
        )

    STATE["counter"] += 1
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.strip().lower()).strip("-")[:30] or "stream"
    session_id = f"stream{STATE['counter']:04d}_{time.strftime('%Y%m%d-%H%M%S')}_{slug}"
    session_dir = os.path.join(OUTPUT_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    SESSIONS[session_id] = {
        "session_id": session_id,
        "session_dir": session_dir,
        "resolved": resolved,
        "prompt": prompt.strip(),
        "seed": seed,
        "history_sequence": None,
        "global_transl": torch.zeros(
            (1, model.motion_rep.nfeats_dict["root_pos"]), device=model.device),
        # generate.py passes zeros here for from-scratch generations; None is
        # only used by the init-history path (ardy_model.py line 607).
        "first_heading_angle": torch.zeros(1, device=model.device),
        "auto_step": 0,
        "text_feat": text_feat,
        "text_pad_mask": text_pad_mask,
        "steps": steps,
        "steps_tensor": steps_tensor,
        "indices": indices,
        "cfg_weight": cfg_weight,
        "crop_history_length": crop,
        "chunk_frames": chunk_frames,
        "total_chunks": chunks,
        "total_frames": total_frames,
        "motion_mask": motion_mask,
        "observed_motion": observed_motion,
        "cfg_weight_cstr": w_cstr if constraint_lst else None,
    }
    print(f"[stream {session_id}] started '{prompt.strip()[:50]}' model={resolved} "
          f"seed={seed} steps={steps} crop={crop} chunk={chunk_frames} "
          f"chunks={chunks} cstr={len(constraint_lst)}", flush=True)
    out = {
        "session_id": session_id,
        "fps": fps,
        "chunk_frames": chunk_frames,
        "num_frames_per_token": npt,
        "crop_history_frames": crop,
        "denoising_steps": steps,
        "seed": seed,
        "model": resolved,
        "total_chunks": chunks,
        "total_frames": total_frames,
    }
    if constraint_lst:
        out["constraints"] = [
            {"type": type(c).__name__, "name": c.name, "frame_indices": c.frame_indices.tolist()}
            for c in constraint_lst
        ]
        out["cfg_weight_cstr"] = w_cstr
    return out


def stream_next(session: dict) -> dict:
    model = STATE["model"]
    npt = model.num_frames_per_token
    H = session["chunk_frames"]
    crop = session["crop_history_length"]
    k = session["auto_step"]
    if k >= session["total_chunks"]:
        raise HttpError(
            f"stream session cap reached: total_chunks={session['total_chunks']} "
            f"({session['total_frames']} frames); start a new session to continue", 409)

    constrained = session["motion_mask"] is not None
    shim = model._modules.get("denoiser")
    cstrcap_ready = (
        constrained and isinstance(shim, ORTDenoiser)
        and getattr(shim, "session_cstrcap", None) is not None
    )
    restore_token = None
    ran_torch = False
    if constrained and not cstrcap_ready:
        # Constraint sessions run the torch CFG wrapper per chunk (the plain graphs
        # bake out motion_mask/observed_motion); the shim is restored right after
        # the window so plain work keeps its backend and md5 contract.
        restore_token = _swap_in_torch_denoiser(model)
        ran_torch = restore_token is not None

    t0 = time.perf_counter()
    history_end_frame = k * H  # init_history_len is 0 for from-scratch streams
    history_start_frame = 0 if crop is None else max(0, history_end_frame - crop)
    total_frames = (k + 1) * H  # the growing total the fixed-length loop would see

    def _run_window(motion_mask, observed_motion, window_total_frames):
        # The window body only reads session state and returns fresh tensors, so a
        # failed constraint-capable ORT window can be retried on the torch wrapper
        # without leaving partial state behind (session updates happen after this
        # function succeeds).
        return model._generate_window(
            session["history_sequence"],
            session["global_transl"],
            history_start_frame,
            history_end_frame,
            window_total_frames,
            session["text_feat"],
            session["text_pad_mask"],
            session["first_heading_angle"],
            motion_mask,
            observed_motion,
            session["steps_tensor"],
            session["cfg_weight"],
            session["indices"],
            progress_bar=lambda it: it,  # no tqdm inside a server
        )

    try:
        with torch.no_grad():
            # __call__ lines 630-653 (window) and 655-674 (recenter + heading), verbatim.
            # Constraint sessions pass the FULL-DURATION conditioning built at
            # /stream/start and use the SESSION TOTAL as the window total, so
            # _generate_window does the per-window slicing itself (from
            # history_start_frame, drops history-covered frames, translates the
            # roots by -global_transl) and later constraints stay visible in the
            # future region of earlier windows -- the exact semantics of __call__,
            # which hands one full-duration mask to every window of a fixed
            # num_gen_frames loop (this is what makes a waypoint at frame 45 land
            # on the frame instead of 1-2 frames late). Plain sessions keep the
            # growing-total loop (future_len == 0, no declared end) and pass
            # None/None so their output stays bit-identical.
            if constrained:
                window_total_frames = session["total_frames"]
                motion_mask = session["motion_mask"]
                observed_motion = session["observed_motion"]
            else:
                window_total_frames = total_frames
                motion_mask = None
                observed_motion = None
            try:
                history_sequence = _run_window(motion_mask, observed_motion, window_total_frames)
            except Exception:
                if not (constrained and not ran_torch):
                    raise
                # constraint-capable session failed on this window: one retry on the
                # torch CFG wrapper (session state untouched on failure).
                print(f"[stream {session['session_id']}] constraint-capable ORT failed; "
                      f"falling back to the torch CFG wrapper", flush=True)
                restore_token = _swap_in_torch_denoiser(model)
                ran_torch = restore_token is not None
                history_sequence = _run_window(motion_mask, observed_motion, window_total_frames)
            generation_len = torch.ones(1, device=model.device, dtype=torch.long) * H
            center_frame_index = (history_end_frame + generation_len - 1).clamp(min=0)
            history_sequence, center_pos, new_root_motion = model._recenter_history(
                history_sequence, center_frame_index, requantize=True)
            global_transl = session["global_transl"] + center_pos
            if crop is not None:
                heading_angles = model.motion_rep.get_root_heading_angle(
                    model.motion_rep.global_root_stats.unnormalize(new_root_motion))
                cropped_start = max(0, new_root_motion.shape[1] - crop)
                first_heading_angle = heading_angles[:, cropped_start]
            else:
                first_heading_angle = session["first_heading_angle"]
    finally:
        if constrained:
            _restore_denoiser(model, restore_token)
    window_s = time.perf_counter() - t0

    t_dec = time.perf_counter()
    with torch.no_grad():
        # __call__ lines 676-699 (final decode), TAIL-ONLY: decode exactly the
        # window get_explicit_motion_from_hybrid_autoregressive (the one-shot
        # cropped-decode path) decodes for this chunk's generation window --
        # the fresh gen_horizon_len frames plus up to crop_history_length frames
        # of hybrid history prefix (the FSQ decoder's temporal context) -- and
        # keep only the fresh frames. Never the whole session history, so decode
        # cost is O(chunk + crop) and flat across the stream. chunk k covers
        # frames [k*H, (k+1)*H); translate_normalized_root_motion is per-frame
        # elementwise, so translating the sliced window equals the one-shot's
        # translate-then-slice bit for bit.
        end_token = ((k + 1) * H) // npt
        start_token = 0 if crop is None else max(0, end_token - H // npt - crop // npt)
        window_hybrid = history_sequence[:, start_token:end_token]
        root_motion, latent_body_motion = model.hybrid.get_root_and_latent_body_motion_from_hybrid(
            window_hybrid)
        new_root_motion = translate_normalized_root_motion(
            root_motion, global_transl, model.motion_rep)
        window_hybrid = model.hybrid.get_hybrid_motion_from_root_and_latent_body_motion(
            new_root_motion, latent_body_motion)
        window_frames = (end_token - start_token) * npt
        pad_mask = torch.ones(1, window_frames, device=model.device, dtype=torch.bool)
        motion = model.hybrid.get_explicit_motion_from_hybrid(
            window_hybrid, pad_mask, torch.tensor([window_frames], device=model.device))
        chunk_motion = motion[:, -H:]
        output = model.motion_rep.inverse(chunk_motion, is_normalized=True)
        output = to_numpy(output)
        sample = _select_sample(output, 0, 1)
    chunk_index = k + 1
    npz_path = os.path.join(session["session_dir"], f"chunk_{chunk_index:04d}.npz")
    save_motion_npz(npz_path, sample, model.motion_rep.fps, session["prompt"])
    decode_s = time.perf_counter() - t_dec
    total_s = time.perf_counter() - t0

    session["history_sequence"] = history_sequence
    session["global_transl"] = global_transl
    session["first_heading_angle"] = first_heading_angle
    session["auto_step"] = chunk_index
    fps = model.motion_rep.fps
    return {
        "chunk_npz_path": npz_path,
        "chunk_index": chunk_index,
        "chunk_frames": H,
        "cumulative_frames": chunk_index * H,
        "decode_window_frames": window_frames,
        "timings": {
            "window_s": round(window_s, 3),
            "decode_s": round(decode_s, 3),
            "total_s": round(total_s, 3),
            # The backend that actually ran THIS chunk: constraint sessions execute
            # the torch CFG wrapper even while the ORT shim is resident.
            "denoiser_backend": "torch" if constrained and ran_torch else STATE["backend"],
        },
        "real_time_factor": round((H / fps) / max(total_s, 1e-9), 3),
        "session_id": session["session_id"],
        "model": session["resolved"],
        "total_chunks": session["total_chunks"],
        "chunk_frames_covered": [k * H, (k + 1) * H],
    }


def stream_stop(session_id: str) -> dict:
    session = SESSIONS.pop(session_id, None)
    if session is None:
        raise HttpError(f"unknown session_id {session_id!r}", 404)
    print(f"[stream {session_id}] stopped after {session['auto_step']} chunks", flush=True)
    return {"stopped": session_id, "chunks_generated": session["auto_step"]}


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
            shim = getattr(STATE["model"], "_modules", {}).get("denoiser") if STATE["model"] else None
            # Constraint requests run the torch CFG wrapper (the plain graphs bake out
            # the constraint inputs) OR the constraint-capable ORT session when it is
            # resident; report both.
            torch_held = shim is None or bool(getattr(shim, "torch_denoiser", None) is not None)
            cstrcap_ready = bool(getattr(shim, "session_cstrcap", None) is not None)
            self._send({
                "status": "ok",
                "model": STATE["resolved"],
                "generations_served": STATE["served"],
                "busy": GEN_LOCK.locked(),
                "denoiser_backend": STATE["backend"],
                "denoiser_2pass": bool(getattr(shim, "session_2pass", None) is not None),
                "constraintcap_ort": cstrcap_ready,
                "constraints_ready": bool(torch_held or cstrcap_ready),
                "streams_active": len(SESSIONS),
            })
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        routes = {"/generate": self._handle_generate,
                  "/stream/start": self._handle_stream_start,
                  "/stream/next": self._handle_stream_next,
                  "/stream/stop": self._handle_stream_stop}
        handler = routes.get(path)
        if handler is None:
            self._send({"error": f"only {', '.join(routes)}"}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send({"error": f"bad json: {e}"}, 400)
            return
        try:
            handler(req)
        except HttpError as e:
            self._send({"error": str(e)}, e.code)
        except Exception as e:
            self._send({"error": f"{handler.__name__} failed: {type(e).__name__}: {e}"}, 500)

    def _handle_generate(self, req: dict):
        """POST /generate.

        Constraint dicts ("constraints") follow the schema documented in the module
        header (types root2d / fullbody / end-effector / left-hand / right-hand /
        left-foot / right-foot; positions in global meters; one value-array entry per
        frame index). cfg_weight stays the text-only CFG weight; cfg_weight_cstr
        (default 2.0) applies only when constraints are present. postprocess=false
        skips the foot-skate corrector (--no-postprocess semantics).
        """
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            self._send({"error": "missing prompt (string)"}, 400)
            return
        constraints = req.get("constraints")
        if constraints is not None and (
            not isinstance(constraints, list) or not all(isinstance(c, dict) for c in constraints)
        ):
            self._send({"error": "constraints must be a list of constraint dicts"}, 400)
            return
        try:
            duration = float(req.get("duration", 2.0))
            seed = int(req.get("seed", 1234))
            diffusion_steps = req.get("diffusion_steps")
            if diffusion_steps is not None:
                diffusion_steps = int(diffusion_steps)
            crop_history_frames = req.get("crop_history_frames")
            if crop_history_frames is not None:
                crop_history_frames = int(crop_history_frames)
            cfg_weight_cstr = req.get("cfg_weight_cstr")
            if cfg_weight_cstr is not None:
                cfg_weight_cstr = float(cfg_weight_cstr)
            postprocess = req.get("postprocess", True)
            if not isinstance(postprocess, bool):
                postprocess = bool(postprocess)
            requested = req.get("model") or DEFAULT_MODEL_NAME
            resolved = resolve_model_name(requested, checkpoints_dir=CHECKPOINTS_DIR)
        except (TypeError, ValueError) as e:
            self._send({"error": f"bad request: {e}"}, 400)
            return

        t0 = time.perf_counter()
        with GEN_LOCK:
            try:
                model, load_s = get_resident_model(resolved, SHARED_TEXT_ENCODER)
                # The backend that applies to THIS generation is the one resident
                # after get_resident_model (a switch request may have changed it).
                backend = STATE["backend"]
                result = generate_one(model, resolved, prompt, duration, seed,
                                      diffusion_steps, backend, crop_history_frames,
                                      constraints=constraints,
                                      cfg_weight_cstr=cfg_weight_cstr,
                                      postprocess=postprocess)
            except Exception as e:
                self._send({"error": f"generation failed: {type(e).__name__}: {e}"}, 500)
                return
        if load_s is not None:
            result["timings"]["model_load_s"] = round(load_s, 2)
        STATE["served"] += 1
        n_cstr = len(result.get("constraints", []))
        print(f"[gen #{STATE['served']}] {resolved} '{prompt[:60]}' seed={seed} "
              f"cstr={n_cstr} wall={time.perf_counter() - t0:.2f}s "
              f"md5={result['joints_md5'][:12]}", flush=True)
        self._send(result)

    def _handle_stream_start(self, req: dict):
        prompt = req.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            self._send({"error": "missing prompt (string)"}, 400)
            return
        constraints = req.get("constraints")
        if constraints is not None and (
            not isinstance(constraints, list) or not all(isinstance(c, dict) for c in constraints)
        ):
            self._send({"error": "constraints must be a list of constraint dicts"}, 400)
            return
        try:
            seed = int(req.get("seed", 1234))
            diffusion_steps = req.get("diffusion_steps")
            if diffusion_steps is not None:
                diffusion_steps = int(diffusion_steps)
            requested = req.get("model") or DEFAULT_MODEL_NAME
            resolved = resolve_model_name(requested, checkpoints_dir=CHECKPOINTS_DIR)
            crop = req.get("crop_history_frames")
            cfg_weight_cstr = req.get("cfg_weight_cstr")
            if cfg_weight_cstr is not None:
                cfg_weight_cstr = float(cfg_weight_cstr)
            total_chunks = req.get("total_chunks")
            if total_chunks is not None:
                total_chunks = int(total_chunks)
        except (TypeError, ValueError) as e:
            self._send({"error": f"bad request: {e}"}, 400)
            return
        with GEN_LOCK:
            try:
                get_resident_model(resolved, SHARED_TEXT_ENCODER)
                payload = stream_start(STATE["model"], resolved, prompt, seed, diffusion_steps,
                                       crop, constraints=constraints,
                                       cfg_weight_cstr=cfg_weight_cstr,
                                       total_chunks=total_chunks)
            except HttpError:
                raise
            except Exception as e:
                self._send({"error": f"stream start failed: {type(e).__name__}: {e}"}, 500)
                return
        self._send(payload)

    def _handle_stream_next(self, req: dict):
        session_id = req.get("session_id")
        if not isinstance(session_id, str):
            raise HttpError("missing session_id (string)", 400)
        session = SESSIONS.get(session_id)
        if session is None:
            raise HttpError(f"unknown session_id {session_id!r}", 404)
        t0 = time.perf_counter()
        with GEN_LOCK:
            try:
                # Re-acquire the session's model if a /generate switched the slot.
                _, load_s = get_resident_model(session["resolved"], SHARED_TEXT_ENCODER)
                result = stream_next(session)
            except HttpError:
                raise
            except Exception as e:
                self._send({"error": f"stream next failed: {type(e).__name__}: {e}"}, 500)
                return
        if load_s is not None:
            result["timings"]["model_load_s"] = round(load_s, 2)
        print(f"[stream {session_id}] chunk {result['chunk_index']} "
              f"wall={time.perf_counter() - t0:.2f}s rtf={result['real_time_factor']}", flush=True)
        self._send(result)

    def _handle_stream_stop(self, req: dict):
        session_id = req.get("session_id")
        if not isinstance(session_id, str):
            raise HttpError("missing session_id (string)", 400)
        with GEN_LOCK:
            payload = stream_stop(session_id)
        self._send(payload)


SHARED_TEXT_ENCODER = None


def warmup(model, resolved: str, attempts: int = 3) -> None:
    """Tiny generation through the full path; proves the encoder wiring and pays
    torch's lazy per-process init so the first real request is clean."""
    last = None
    for i in range(attempts):
        try:
            r = generate_one(model, resolved, "warmup", 1.0, 1234, None, STATE["backend"])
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
