# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive browser demo for the board-only ARDY stack (viser GUI over the resident engine).

The board runs two systemd services: the text encoder (127.0.0.1:9550) and the resident
generation engine (127.0.0.1:9560). This app adds the third piece — a viser web GUI on
0.0.0.0:8080 that any browser on Tailscale can open: type a motion prompt, hit Generate,
and watch the generated skeleton animate. NO model is loaded here — every generation is
one HTTP call to the resident engine, so this process stays lightweight (~200 MB) and the
GPU/CPU budget stays where the services put it.

Waypoint steering: toggle "Waypoint mode" and click the ground — each click drops a
sphere+pin marker and appends to the ordered waypoint list. "Stream (constraints)" then
assigns every waypoint an absolute generation frame (spread across the stream), POSTs
/stream/start with a root2d constraint, and replays /stream/next per chunk, replacing the
scene animation with the concatenated motion so far (autoplay on) while reporting per-chunk
RTF and the measured root-vs-waypoint honoring distance.

Run on the board:
    cd ~/ardy && ~/ardy-venv/bin/python scripts/board_demo.py --port 8080
(or enable systemd/bc250-ardy-demo.service)

Requires: `pip install viser` in the venv; the skeleton for the loaded model resolves via
the ardy package (run from ~/ardy so the editable install resolves ardy.assets).
"""


def ray_ground_hit(origin, direction, eps=1e-9):
    """Intersect a click ray with the y=0 ground plane (the demo world is y-up).

    Returns (x, z) in global meters, or None when the ray is parallel to the
    plane or the intersection lies behind the camera (upward-pointing ray from
    above ground, camera below ground, ...).
    """
    ox, oy, oz = (float(v) for v in origin)
    dx, dy, dz = (float(v) for v in direction)
    if abs(dy) < eps:
        return None
    t = -oy / dy
    if t <= 0.0:
        return None
    return (ox + t * dx, oz + t * dz)


def assign_waypoint_frames(waypoints_xy, total_chunks, chunk_frames):
    """Assign each waypoint an absolute generation frame spread across the stream.

    Waypoint i (0-based, W total) lands at round((i+1) * chunk_frames * total_chunks
    / (W + 1)) — evenly spaced strictly inside (0, total_frames). Returns
    (kept, warnings): kept is [(x, z, frame), ...] with frames forced strictly
    increasing (rounding can collide when W is large) and kept valid under the
    engine's 0 < f < total_frames rule; waypoints beyond capacity are dropped
    with a warning instead of silently no-op'ing.
    """
    total = int(total_chunks) * int(chunk_frames)
    warnings = []
    wps = list(waypoints_xy)
    capacity = max(1, total - 2)
    if len(wps) > capacity:
        warnings.append(
            f"{len(wps)} waypoints exceed the {total}-frame stream capacity "
            f"({capacity} max); keeping the first {capacity}"
        )
        wps = wps[:capacity]
    kept = []
    w = len(wps)
    for i, (x, z) in enumerate(wps):
        f = int(round((i + 1) * int(chunk_frames) * int(total_chunks) / (w + 1)))
        if kept and f <= kept[-1][2]:
            f = kept[-1][2] + 1
            warnings.append(f"waypoint {i} frame collided after rounding; bumped to {f}")
        if not 0 < f < total:
            warnings.append(f"waypoint {i} frame {f} outside (0, {total}); dropped")
            continue
        kept.append((float(x), float(z), int(f)))
    return kept, warnings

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
        "streaming": False,  # a constrained stream is actively pulling chunks
        "waypoints": [],  # ordered [{x, z, frame, handles}]
    }

    gui_prompt = server.gui.add_text("Prompt", "A person walks in a circle.")
    gui_model = server.gui.add_dropdown(
        "Model", ("ARDY-Core-RP-20FPS-Horizon40", "ARDY-G1-RP-25FPS-Horizon52"), initial_value=args.model
    )
    gui_duration = server.gui.add_slider("Duration (s)", 1.0, 6.0, step=0.5, initial_value=2.0)
    gui_seed = server.gui.add_number("Seed", 7)
    gui_generate = server.gui.add_button("Generate")
    gui_status = server.gui.add_text("Status", "idle")

    # Waypoint steering: click-to-place markers + constrained streaming via the
    # engine's /stream endpoints (the one-shot Generate path above is untouched).
    gui_wp_mode = server.gui.add_checkbox("Waypoint mode (click the ground)", initial_value=False)
    gui_wp_chunks = server.gui.add_number("Stream chunks", initial_value=12, min=1, max=60, step=1)
    gui_wp_list = server.gui.add_text("Waypoints", initial_value="(none)", disabled=True)
    gui_wp_clear = server.gui.add_button("Clear waypoints")
    gui_stream = server.gui.add_button("Stream (constraints)")
    gui_stream_status = server.gui.add_text("Stream status", initial_value="idle")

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

    @gui_generate.on_click
    def _(event):
        threading.Thread(
            target=generate_worker,
            args=(gui_prompt.value, float(gui_duration.value), int(gui_seed.value), gui_model.value),
            daemon=True,
        ).start()

    # --- waypoint steering ---------------------------------------------------

    def waypoint_text():
        if not state["waypoints"]:
            return "(none)"
        parts = []
        for i, wp in enumerate(state["waypoints"], 1):
            frame = "pending" if wp["frame"] is None else f"f{wp['frame']}"
            parts.append(f"{i}:({wp['x']:.2f},{wp['z']:.2f})@{frame}")
        return "  ".join(parts)

    def add_waypoint_marker(index, x, z):
        """Sphere at the y=0 hit plus a vertical pin line + label, so a waypoint
        stays visible from any camera angle. Handles are kept for Clear."""
        name = f"/ardy/waypoints/wp{index}"
        color = (255, 140, 0)
        handles = {
            "sphere": server.scene.add_icosphere(
                name, radius=0.06, color=color, position=(x, 0.06, z), subdivisions=1
            ),
            "pin": server.scene.add_line_segments(
                f"{name}/pin",
                points=np.array([[x, 0.0, z], [x, 1.2, z]]),
                colors=np.array([color, color]),
                line_width=1.5,
            ),
            "label": server.scene.add_label(
                f"{name}/label", f"wp{index}", position=(x, 1.25, z)
            ),
        }
        return handles

    @server.scene.on_click()
    def _(event):
        # Server-wide click raycast (viser SceneClickEvent: ray_origin +
        # ray_direction in world coordinates). Only when the mode is on and no
        # stream is pulling chunks.
        if not gui_wp_mode.value or state["streaming"]:
            return
        hit = ray_ground_hit(event.ray_origin, event.ray_direction)
        if hit is None:
            return
        with state["lock"]:
            wp = {"x": hit[0], "z": hit[1], "frame": None}
            wp["handles"] = add_waypoint_marker(len(state["waypoints"]) + 1, wp["x"], wp["z"])
            state["waypoints"].append(wp)
            gui_wp_list.value = waypoint_text()

    @gui_wp_clear.on_click
    def _(event):
        if state["streaming"]:
            gui_stream_status.value = "clear blocked while a stream is active"
            return
        with state["lock"]:
            for wp in state["waypoints"]:
                for handle in wp["handles"].values():
                    try:
                        handle.remove()
                    except Exception:
                        pass
            state["waypoints"] = []
            gui_wp_list.value = "(none)"
            gui_stream_status.value = "waypoints cleared"

    def stream_worker(prompt, seed, model, total_chunks):
        """Constrained stream: start -> pull chunks -> replace the scene animation
        with the concatenated motion so far after every chunk, autoplay on, and
        report per-chunk RTF + root-vs-waypoint honoring distances."""
        sid = None
        state["streaming"] = True
        try:
            with state["lock"]:
                wps = list(state["waypoints"])
            if not wps:
                gui_stream_status.value = "no waypoints placed — toggle Waypoint mode and click the ground"
                return
            gui_stream_status.value = "starting..."
            # The demo never loads the model, so the engine is the authority on
            # chunk_frames (model-dependent gen horizon). Probe it with an
            # immediately-stopped 1-chunk session before building constraints.
            probe = http_json(
                f"{ENGINE}/stream/start",
                {"prompt": prompt, "model": model, "seed": seed, "total_chunks": 1},
            )
            chunk_frames = int(probe["chunk_frames"])
            http_json(f"{ENGINE}/stream/stop", {"session_id": probe["session_id"]})

            kept, warnings = assign_waypoint_frames([(wp["x"], wp["z"]) for wp in wps], total_chunks, chunk_frames)
            if not kept:
                gui_stream_status.value = "no valid waypoint frames: " + "; ".join(warnings)
                return
            for i, (x, z, f) in enumerate(kept):
                wps[i]["frame"] = f
            with state["lock"]:
                gui_wp_list.value = waypoint_text()
            gui_stream_status.value = "; ".join(warnings) if warnings else "streaming..."

            constraints = [
                {
                    "type": "root2d",
                    "frame_indices": [f for (_, _, f) in kept],
                    "smooth_root_2d": [[x, z] for (x, z, _) in kept],
                }
            ]
            start = http_json(
                f"{ENGINE}/stream/start",
                {
                    "prompt": prompt,
                    "model": model,
                    "seed": seed,
                    "constraints": constraints,
                    "cfg_weight_cstr": 2.0,
                    "total_chunks": total_chunks,
                },
            )
            sid = start["session_id"]
            fps = max(1.0, float(start["fps"]))
            chunks = []  # in-memory concatenation: every chunk npz loaded and kept
            honors = {}
            while True:
                nxt = http_json(f"{ENGINE}/stream/next", {"session_id": sid})
                joints = np.load(nxt["chunk_npz_path"], allow_pickle=True)["posed_joints"]
                chunks.append(joints)
                all_joints = np.concatenate(chunks, axis=0)
                with state["lock"]:
                    state["joints"] = all_joints
                    state["fps"] = fps
                    gui_frame.max = all_joints.shape[0] - 1
                    state["frame"] = 0
                    gui_frame.value = 0
                    gui_autoplay.value = True
                    render_frame(0)
                # Honoring: root (joint 0) x/z at each waypoint's assigned frame,
                # vs the waypoint target — global meters, same units as npz roots.
                cumulative = all_joints.shape[0]
                measured = []
                for i, (x, z, f) in enumerate(kept):
                    if f < cumulative and i + 1 not in honors:
                        root = all_joints[f, 0, :]
                        exact = float(np.hypot(root[0] - x, root[2] - z))
                        lo, hi = max(0, f - 2), min(cumulative, f + 3)
                        near = all_joints[lo:hi, 0, :]
                        nearest = float(
                            np.min(np.hypot(near[:, 0] - x, near[:, 2] - z))
                        )
                        honors[i + 1] = (exact, nearest)
                        measured.append(f"wp{i + 1}@f{f} d={exact:.3f}m")
                timing = nxt["timings"]
                gui_stream_status.value = (
                    f"chunk {nxt['chunk_index']}/{nxt['total_chunks']}: "
                    f"rtf {nxt['real_time_factor']:.2f} ({timing['total_s']:.2f}s, {timing['denoiser_backend']})"
                    + (" | " + " ".join(measured) if measured else "")
                )
                if nxt["chunk_index"] >= nxt["total_chunks"]:
                    break
            summary = " ".join(
                f"wp{i}@f{kept[i - 1][2]} d={e:.3f}m(min {n:.3f})" for i, (e, n) in sorted(honors.items())
            )
            gui_stream_status.value = f"stream done: {len(chunks)} chunks | {summary}"
            gui_info.value = (
                f"stream {sid[:28]}… {all_joints.shape[0]} frames @ {fps:.0f} fps, "
                f"{len(kept)} waypoints honored: {summary}"
            )
        except Exception as e:
            gui_stream_status.value = f"stream error: {e!r}"
        finally:
            if sid is not None:
                try:
                    http_json(f"{ENGINE}/stream/stop", {"session_id": sid})
                except Exception:
                    pass
            state["streaming"] = False

    @gui_stream.on_click
    def _(event):
        if state["streaming"]:
            gui_stream_status.value = "stream already active"
            return
        threading.Thread(
            target=stream_worker,
            args=(gui_prompt.value, int(gui_seed.value), gui_model.value, int(gui_wp_chunks.value)),
            daemon=True,
        ).start()

    @gui_frame.on_update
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

    server.sleep_forever()


if __name__ == "__main__":
    main()
