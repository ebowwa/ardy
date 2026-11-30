# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive browser demo for the board-only ARDY stack (viser GUI over the resident engine).

The board runs two systemd services: the text encoder (127.0.0.1:9550) and the resident
generation engine (127.0.0.1:9560). This app adds the third piece — a viser web GUI on
0.0.0.0:8080 that any browser on Tailscale can open: type a motion prompt, hit Generate,
and watch the generated skeleton animate. NO model is loaded here — every generation is
one HTTP call to the resident engine, so this process stays lightweight (~200 MB) and the
GPU/CPU budget stays where the services put it.

Run on the board:
    cd ~/ardy && ~/ardy-venv/bin/python scripts/board_demo.py --port 8080
(or enable systemd/bc250-ardy-demo.service)

Requires: `pip install viser` in the venv; the skeleton for the loaded model resolves via
the ardy package (run from ~/ardy so the editable install resolves ardy.assets).
"""

import argparse
import json
import threading
import time
import urllib.request

import numpy as np

ENGINE = "http://127.0.0.1:9560"


def http_json(url, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def build_skeleton(name):
    """Return (parents list, joint names list) for the resolved model's skeleton.

    bone_parents holds parent JOINT NAMES (root self-parents); map them to indices
    and drop self-parented roots so no degenerate bone is drawn.
    """
    from ardy.model.registry import resolve_model_name

    resolved = resolve_model_name(name)
    if "g1" in resolved.lower():
        from ardy.skeleton import G1Skeleton34 as Skel
    else:
        from ardy.skeleton import CoreSkeleton27 as Skel
    s = Skel()
    names = list(s.bone_order_names)
    index = {n: i for i, n in enumerate(names)}
    parents = [index.get(str(p), -1) for p in s.bone_parents]
    parents = [p if p != i else -1 for i, p in enumerate(parents)]
    return resolved, parents, names


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--engine", default="http://127.0.0.1:9560")
    parser.add_argument("--model", default="ARDY-Core-RP-20FPS-Horizon40")
    args = parser.parse_args()
    globals()["ENGINE"] = args.engine

    import viser

    model_resolved, parents, names = build_skeleton(args.model)
    bones = [(p, i) for i, p in enumerate(parents) if p >= 0]

    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    print(f"viser demo on http://0.0.0.0:{args.port} (engine {args.engine}, model {model_resolved})")

    state = {
        "joints": None,  # [T, J, 3]
        "fps": 20.0,
        "frame": 0,
        "npz_path": None,
        "lock": threading.Lock(),
    }

    gui_prompt = server.gui.add_text("Prompt", "A person walks in a circle.")
    gui_model = server.gui.add_dropdown(
        "Model", ("ARDY-Core-RP-20FPS-Horizon40", "ARDY-G1-RP-25FPS-Horizon52"), initial_value=args.model
    )
    gui_duration = server.gui.add_slider("Duration (s)", 1.0, 6.0, step=0.5, initial_value=2.0)
    gui_seed = server.gui.add_number("Seed", 7)
    gui_generate = server.gui.add_button("Generate")
    gui_status = server.gui.add_text("Status", "idle")
    gui_autoplay = server.gui.add_checkbox("Autoplay", initial_value=True)
    gui_frame = server.gui.add_slider("Frame", 0, 0, step=1, initial_value=0)
    gui_info = server.gui.add_text("Info", "")

    # Scene handles (created on first motion; updated in place afterwards)
    scene_handles = {"joints": None, "bones": None, "njoints": None}

    def render_frame(frame_index):
        joints = state["joints"]
        if joints is None:
            return
        frame = joints[frame_index % joints.shape[0]]
        nj = frame.shape[0]
        if scene_handles["njoints"] != nj:
            # Model changed joint count — rebuild handles.
            for handle in ("joints", "bones"):
                if scene_handles[handle] is not None:
                    try:
                        scene_handles[handle].remove()
                    except Exception:
                        pass
            scene_handles["joints"] = server.scene.add_point_cloud(
                "/ardy/joints", points=frame, colors=np.full((nj, 3), 0.3), point_size=0.035
            )
            bone_pts = np.zeros((len(bones) * 2, 3))
            scene_handles["bones"] = server.scene.add_line_segments(
                "/ardy/bones", points=bone_pts, colors=np.full((len(bones) * 2, 3), 0.1), line_width=2.5
            )
            scene_handles["njoints"] = nj
        scene_handles["joints"].points = frame
        bone_pts = np.zeros((len(bones) * 2, 3))
        for bi, (p, c) in enumerate(bones):
            bone_pts[2 * bi] = frame[p]
            bone_pts[2 * bi + 1] = frame[c]
        scene_handles["bones"].points = bone_pts

    def generate_worker(prompt, duration, seed, model):
        with state["lock"]:
            gui_status.value = "generating..."
            try:
                t0 = time.time()
                result = http_json(
                    f"{ENGINE}/generate",
                    {"prompt": prompt, "duration": duration, "seed": seed, "model": model},
                )
                elapsed = time.time() - t0
                state["npz_path"] = result["npz_path"]
                state["joints"] = np.load(result["npz_path"], allow_pickle=True)["posed_joints"]
                state["fps"] = max(1.0, state["joints"].shape[0] / duration)
                state["frame"] = 0
                gui_frame.max = state["joints"].shape[0] - 1
                gui_frame.value = 0
                render_frame(0)
                gui_status.value = f"done in {elapsed:.1f}s ({result.get('denoiser_backend', '?')})"
                gui_info.value = (
                    f"{state['joints'].shape[0]} frames @ {state['fps']:.0f} fps | "
                    f"engine {elapsed:.1f}s | md5 {result['joints_md5'][:12]}"
                )
            except Exception as e:
                gui_status.value = f"error: {e!r}"

    @gui_generate.add_event_handler(on_click=True, on_change=False)
    def _(event):
        threading.Thread(
            target=generate_worker,
            args=(gui_prompt.value, float(gui_duration.value), int(gui_seed.value), gui_model.value),
            daemon=True,
        ).start()

    @gui_frame.add_event_handler(on_click=False, on_change=True)
    def _(event):
        with state["lock"]:
            state["frame"] = int(event.target.value)
            render_frame(state["frame"])

    def autoplay_loop():
        last_tick = time.time()
        while True:
            time.sleep(0.02)
            if not gui_autoplay.value or state["joints"] is None:
                continue
            now = time.time()
            if now - last_tick < 1.0 / state["fps"]:
                continue
            last_tick = now
            with state["lock"]:
                state["frame"] = (state["frame"] + 1) % state["joints"].shape[0]
                gui_frame.value = state["frame"]
                render_frame(state["frame"])

    threading.Thread(target=autoplay_loop, daemon=True).start()

    # Initial motion so the page is never empty.
    threading.Thread(
        target=generate_worker,
        args=(gui_prompt.value, 2.0, int(gui_seed.value), args.model),
        daemon=True,
    ).start()

    import time as _time

    _time.sleep(1)
    server.run()


if __name__ == "__main__":
    main()
