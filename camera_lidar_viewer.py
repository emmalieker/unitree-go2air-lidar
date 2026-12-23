"""
camera_lidar_viewer.py - show the Go2's front camera and LiDAR live, and save the data.

Receive-only: this script sends NO motion commands. It sends just three things to the
dog: "video channel on", "LiDAR on" (rt/utlidar/switch) and "disable traffic saving",
the last of which the library needs before LiDAR data flows. Close the Unitree phone
app first, because only one WebRTC client can connect at a time.

What it does
  * Camera window: the live front-camera video (OpenCV).
  * LiDAR window: a top-down view of the voxel map around the dog, coloured by height.
  * Saving (optional): each LiDAR message as NPZ and/or PLY, an .mp4 of the video,
    a timestamps.csv for both streams, and LiDAR-to-video matches (matches.csv,
    plus a JPEG of each matched frame if you want them).
  * OFFSET_TEST mode: wave a hand close to the dog for OFFSET_TEST_S seconds. The
    script cross-correlates video motion with changes in the LiDAR point count and
    prints the camera-to-LiDAR delay. Paste that number into VIDEO_LIDAR_OFFSET_S.
  * SOURCE = "simulate" runs without a dog, using synthetic data with a known delay,
    so you can check the pipeline and the offset test on the Mac.

Keys (in either window): q = quit, s = save a snapshot of the current LiDAR frame.

Timing: there's no clock shared by both streams. Every item gets a laptop receive
time (time.monotonic). LiDAR also keeps the robot's "stamp" and video keeps its
RTP pts. Matching uses the laptop time.

v1.1.0: LiDAR subscribe no longer waits on the "disable traffic saving" reply (5 s
timeout); library errors are shown; [diag] lines report what the dog sends.

v1.2.0: LiDAR view centred on the dog and turned to its heading (rt/utlidar/robot_pose),
dog outline + arrow, highest point wins per pixel, pose rows in timestamps.csv and pose
in each NPZ. OFFSET_TEST refuses to run on the voxel map (too slow for a hand).

Requirements: pip install unitree_webrtc_connect opencv-python numpy

Author: Emma L. D. Lieker, 2026-12-03, Version 1.6.0
"""

# =============================================================================
# MASTER VALUES - edit only this block
# =============================================================================
SOURCE           = "robot"        # "robot" or "simulate" (no dog needed)
CONN_METHOD      = "LocalSTA"     # "LocalSTA" (home Wi-Fi) or "LocalAP"
ROBOT_IP         = None           # None = auto-discover; or "192.168.x.y"
SERIAL_NUMBER    = None           # optional, if several robots are on the network
DISCOVERY_S      = 3              # seconds to search for the dog

SHOW_VIDEO       = True           # camera window
SHOW_LIDAR       = True           # LiDAR top-down window
VIDEO_SCALE      = 1.0            # display scale of the camera window
MAX_RANGE_M      = 3.0            # LiDAR display radius around the dog (display only)
LIDAR_VIEW_PX    = 600            # LiDAR window size (square, pixels)
ROTATE_TO_HEADING = True          # LiDAR view turns with the dog: its front is always up
DRAW_DOG         = True           # draw the dog's outline + heading arrow in the LiDAR view
POSE_TOPIC       = "rt/utlidar/robot_pose"   # dog position + heading (odom frame, ~19 Hz)
DOG_SIZE_M       = (0.70, 0.31)   # outline length x width (Go2 standing, approx.)

LIDAR_TOPIC      = "rt/utlidar/voxel_map_compressed"
LIDAR_DECODER    = "native"       # "native" gives x,y,z points in metres (keep this)

SAVE_LIDAR       = True
OUTPUT_FORMATS   = ["npz", "ply"] # any of "npz", "ply", "csv"
SAVE_EVERY_N     = 1              # keep every Nth LiDAR message
SAVE_VIDEO       = True           # record an .mp4 of the camera
VIDEO_RECORD_FPS = 15             # nominal fps written in the .mp4 header (see note)
SAVE_TIMESTAMPS  = True           # timestamps.csv for every frame and LiDAR message
MATCH_TOLERANCE_S   = 0.10        # max time gap for a LiDAR/video match
SAVE_MATCHED_FRAMES = False       # save the matched camera frame as a JPEG
VIDEO_LIDAR_OFFSET_S = 0.0        # measured delay (from OFFSET_TEST); + = LiDAR lags video
OUTPUT_DIR       = "lidar_logs"   # relative = next to this script; one subfolder per run
RUN_DURATION_S   = None           # None = until you press q; or seconds

LIBRARY_LOG_LEVEL = "ERROR"       # library messages shown: "FATAL" (quiet) | "ERROR" | "INFO" (very chatty)
TRAFFIC_SAVING_TIMEOUT_S = 5      # max wait for the robot's reply to "disable traffic saving"
LIDAR_WARN_AFTER_S = 10           # print a LiDAR diagnostic line this often
LIDAR_SWITCH_RETRIES = 2          # re-send LiDAR "on" + subscribe if nothing arrived

OFFSET_TEST      = False          # hand-wave delay test. OFF: needs a live per-scan cloud;
                                  # voxel_map_compressed is too slow to show a hand (2026-12-03)
OFFSET_TEST_S    = 20             # length of the test
OFFSET_ROI_RADIUS_M = 1.0         # LiDAR: count points within this radius of the dog
OFFSET_MAX_LAG_S = 1.0            # search range for the delay (+/-)
OFFSET_GRID_HZ   = 100            # resampling rate for the cross-correlation

SIM_VIDEO_FPS    = 20             # simulate: camera rate
SIM_LIDAR_HZ     = 7              # simulate: LiDAR rate
SIM_LIDAR_DELAY_S = 0.15          # simulate: true LiDAR lag the offset test should find
# =============================================================================

import os
import sys
import csv
import time
import queue
import math
import random
import asyncio
import logging
import threading
from collections import deque
from datetime import datetime

import numpy as np
import cv2

# ---- Derived values ---------------------------------------------------------
logging.basicConfig(level=getattr(logging, LIBRARY_LOG_LEVEL))
_HERE     = os.path.dirname(os.path.abspath(__file__))
_OUT_ROOT = OUTPUT_DIR if os.path.isabs(OUTPUT_DIR) else os.path.join(_HERE, OUTPUT_DIR)
_RUN_DIR  = os.path.join(_OUT_ROOT, datetime.now().strftime("%Y%m%d_%H%M%S")
                         + ("_offsettest" if OFFSET_TEST else ""))
_LIDAR_DIR = os.path.join(_RUN_DIR, "lidar")
_MATCH_DIR = os.path.join(_RUN_DIR, "matched_frames")
_DURATION  = OFFSET_TEST_S if OFFSET_TEST else RUN_DURATION_S
_PX_PER_M  = LIDAR_VIEW_PX / (2.0 * MAX_RANGE_M)
_BUF_S     = max(2.0, 4 * MATCH_TOLERANCE_S + abs(VIDEO_LIDAR_OFFSET_S))
_T0        = time.monotonic()
_VALID_FMT = {"npz", "ply", "csv"}
assert set(OUTPUT_FORMATS) <= _VALID_FMT, f"OUTPUT_FORMATS must be from {_VALID_FMT}"

_pose  = {"xyz": None, "yaw": None, "stamp": None}   # latest dog pose (odom frame)
_items = queue.Queue()            # ("video"| "lidar", t_host, payload) from the receiver
_stop  = threading.Event()
_topic_counts = {}                # diagnostics: data-channel messages per topic
_lidar_ok = [0, 0]                # [decoded LiDAR messages, messages without points]


def now():
    return time.monotonic() - _T0


# ---- Receivers (run in a background thread) ---------------------------------
def resolve_ip(discover_ip_sn):
    if CONN_METHOD != "LocalSTA" or ROBOT_IP:
        return ROBOT_IP
    found = discover_ip_sn(timeout=DISCOVERY_S, device_type="Go2", sn=SERIAL_NUMBER) or {}
    if SERIAL_NUMBER:
        if SERIAL_NUMBER in found:
            return found[SERIAL_NUMBER]
        sys.exit("That serial number was not found on the network. Set ROBOT_IP instead.")
    if len(found) == 1:
        return next(iter(found.values()))
    if not found:
        sys.exit("No Go2 found on the network. Set ROBOT_IP (see your router's device list).")
    sys.exit(f"Several robots found: {found}. Set SERIAL_NUMBER or ROBOT_IP.")


async def robot_receiver():
    try:
        from unitree_webrtc_connect import (UnitreeWebRTCConnection,
                                            WebRTCConnectionMethod, discover_ip_sn)
    except ImportError:
        print("Missing library. Install it with:  pip install unitree_webrtc_connect")
        _stop.set()
        return
    ip = resolve_ip(discover_ip_sn)
    print(f"Connecting via {CONN_METHOD} to {ip or 'access point'}...")
    conn = UnitreeWebRTCConnection(getattr(WebRTCConnectionMethod, CONN_METHOD), ip=ip)
    await conn.connect()

    async def on_track(track):
        while not _stop.is_set():
            frame = await track.recv()
            tb = float(frame.time_base) if frame.time_base else float("nan")
            _items.put(("video", now(), (frame.to_ndarray(format="bgr24"), frame.pts, tb)))

    def on_lidar(msg):
        try:
            d = msg.get("data", {})
            decoded = d.get("data", {})
            pts = decoded.get("points") if isinstance(decoded, dict) else None
            if pts is None:
                if _lidar_ok[1] < 3:
                    _lidar_ok[1] += 1
                    keys = list(decoded.keys()) if isinstance(decoded, dict) else type(decoded)
                    print(f"[diag] LiDAR message without 'points' (got {keys}); "
                          "is LIDAR_DECODER = 'native'?")
                return
            meta = {k: d.get(k) for k in ("stamp", "frame_id", "resolution", "origin", "width")}
            _items.put(("lidar", now(), (np.asarray(pts, dtype=np.float32), meta)))
            _lidar_ok[0] += 1
        except Exception as e:
            print(f"[diag] LiDAR callback error: {e!r}")

    # Diagnostics: count every data-channel message by topic, to see what the dog sends.
    pubsub, orig_resolve = conn.datachannel.pub_sub, conn.datachannel.pub_sub.run_resolve

    def counting_resolve(message):
        topic = message.get("topic") or f"<type {message.get('type')}>"
        _topic_counts[topic] = _topic_counts.get(topic, 0) + 1
        return orig_resolve(message)
    pubsub.run_resolve = counting_resolve

    def on_pose(msg):
        try:
            d = msg.get("data", {})
            pos, q = d["pose"]["position"], d["pose"]["orientation"]
            st = d.get("header", {}).get("stamp", {})
            stamp = st.get("sec", 0) + st.get("nanosec", 0) * 1e-9 if st else None
            _items.put(("pose", now(), (np.array([pos["x"], pos["y"], pos["z"]], float),
                                        quat_yaw(q["x"], q["y"], q["z"], q["w"]), stamp)))
        except Exception as e:
            print(f"[diag] pose callback error: {e!r}")

    conn.video.add_track_callback(on_track)
    conn.video.switchVideoChannel(True)
    print("[1/4] Video channel on")

    # LiDAR setup. Decoder and subscription come first, so a slow or missing reply to
    # "disable traffic saving" can no longer block them (v1.0.0 awaited it with no timeout).
    conn.datachannel.set_decoder(decoder_type=LIDAR_DECODER)
    conn.datachannel.pub_sub.subscribe(LIDAR_TOPIC, on_lidar)
    if ROTATE_TO_HEADING or DRAW_DOG or SAVE_TIMESTAMPS:
        conn.datachannel.pub_sub.subscribe(POSE_TOPIC, on_pose)
    print(f"[2/4] Subscribed to {LIDAR_TOPIC} (decoder: {LIDAR_DECODER}) and {POSE_TOPIC}")
    try:
        ok = await asyncio.wait_for(conn.datachannel.disableTrafficSaving(True),
                                    TRAFFIC_SAVING_TIMEOUT_S)
        print(f"[3/4] Disable traffic saving: {'ok' if ok else 'robot said NO'}")
    except asyncio.TimeoutError:
        print(f"[3/4] Disable traffic saving: no reply within {TRAFFIC_SAVING_TIMEOUT_S} s "
              "(continuing anyway)")
    conn.datachannel.pub_sub.publish_without_callback("rt/utlidar/switch", "on")
    print("[4/4] LiDAR switch 'on' sent")


    t_check, switch_retries = now() + LIDAR_WARN_AFTER_S, 0
    print("Connected. Receiving camera and LiDAR. (LiDAR is left on when the script ends.)")
    while not _stop.is_set():
        await asyncio.sleep(0.1)
        if now() >= t_check:
            t_check = now() + LIDAR_WARN_AFTER_S
            n = _topic_counts.get(LIDAR_TOPIC, 0)
            seen = ", ".join(f"{k}: {v}" for k, v in sorted(_topic_counts.items())) or "nothing"
            print(f"[diag] LiDAR messages so far: {n} (decoded OK: {_lidar_ok[0]}). "
                  f"Data channel topics seen: {seen}")
            if n == 0 and switch_retries < LIDAR_SWITCH_RETRIES:
                switch_retries += 1
                conn.datachannel.pub_sub.publish_without_callback("rt/utlidar/switch", "on")
                conn.datachannel.pub_sub.subscribe(LIDAR_TOPIC, on_lidar)
                print(f"[diag] Re-sent LiDAR switch 'on' + subscribe (retry {switch_retries})")
    try:
        conn.video.switchVideoChannel(False)
        await conn.disconnect()
    except Exception:
        pass


def _sim_hand(t):
    """Hand present for 0.4 s every 2 s, starting at 1 s."""
    return ((t - 1.0) % 2.0) < 0.4 and t > 1.0


async def sim_receiver():
    """Synthetic camera + voxel map. LiDAR shows the hand SIM_LIDAR_DELAY_S late."""
    print(f"SIMULATE: {SIM_VIDEO_FPS} fps video, {SIM_LIDAR_HZ} Hz LiDAR, "
          f"true LiDAR delay {SIM_LIDAR_DELAY_S:.3f} s")
    rng = np.random.default_rng(0)
    res, centre = 0.05, np.array([3.2, 3.2, 0.0])
    walls = np.concatenate([
        np.column_stack([np.linspace(0.8, 5.6, 200), np.full(200, 5.6), rng.uniform(0, .5, 200)]),
        np.column_stack([np.full(200, 0.8), np.linspace(0.8, 5.6, 200), rng.uniform(0, .5, 200)])])
    pts_val, next_v, next_l = 0, 0.0, 0.0
    while not _stop.is_set():
        t = now()
        if t >= next_v:
            img = np.full((360, 640, 3), 60, np.uint8)
            cv2.putText(img, "SIMULATED CAMERA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
            if _sim_hand(t):
                cv2.rectangle(img, (220, 100), (420, 300), (180, 200, 255), -1)
            _items.put(("video", t + random.uniform(0, 0.005), (img, pts_val, 1 / 90000)))
            pts_val += int(90000 / SIM_VIDEO_FPS)
            next_v += 1.0 / SIM_VIDEO_FPS
        if t >= next_l:
            pts = walls
            if _sim_hand(t - SIM_LIDAR_DELAY_S):
                hand = centre + np.column_stack([rng.uniform(0.3, 0.6, 150),
                                                 rng.uniform(-0.15, 0.15, 150),
                                                 rng.uniform(0.2, 0.5, 150)])
                pts = np.concatenate([walls, hand])
            _items.put(("pose", t, (centre.copy(), math.radians(20 * t) % (2 * math.pi) - math.pi,
                                    time.time())))
            meta = {"stamp": time.time(), "frame_id": "odom", "resolution": res,
                    "origin": [0.0, 0.0, -0.5], "width": [128, 128, 38]}
            _items.put(("lidar", t + random.uniform(0, 0.01), (pts.astype(np.float32), meta)))
            next_l += 1.0 / SIM_LIDAR_HZ
        await asyncio.sleep(0.002)


def receiver_thread():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(sim_receiver() if SOURCE == "simulate" else robot_receiver())
    except Exception as e:
        print(f"Receiver stopped: {e}")
    finally:
        _stop.set()
        loop.close()


# ---- Helpers ----------------------------------------------------------------
def map_centre(meta):
    """Dog position estimate = centre of the voxel map (x, y). Assumption, not documented."""
    o, w, r = meta.get("origin"), meta.get("width"), meta.get("resolution")
    if o is None or w is None or r is None:
        return np.zeros(3)
    return np.array([o[0] + w[0] * r / 2, o[1] + w[1] * r / 2, o[2]])


def quat_yaw(x, y, z, w):
    """Heading (rad) about the vertical axis from a quaternion."""
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def render_topdown(pts, meta, info):
    img = np.zeros((LIDAR_VIEW_PX, LIDAR_VIEW_PX, 3), np.uint8)
    half = LIDAR_VIEW_PX // 2
    have_pose = _pose["xyz"] is not None
    c = _pose["xyz"] if have_pose else map_centre(meta)        # view centre = the dog
    yaw = _pose["yaw"] if (have_pose and ROTATE_TO_HEADING) else None
    for r_m in range(1, int(MAX_RANGE_M) + 1):
        cv2.circle(img, (half, half), int(r_m * _PX_PER_M), (50, 50, 50), 1)
    if len(pts):
        rel = pts - c
        rel = rel[np.hypot(rel[:, 0], rel[:, 1]) < MAX_RANGE_M * 1.42]
        if len(rel):
            if yaw is None:                                      # fixed odom axes
                right, up = rel[:, 0], rel[:, 1]
            else:                                                # dog's front up
                up = rel[:, 0] * math.cos(yaw) + rel[:, 1] * math.sin(yaw)
                right = rel[:, 0] * math.sin(yaw) - rel[:, 1] * math.cos(yaw)
            u = (half + right * _PX_PER_M).astype(int)
            v = (half - up * _PX_PER_M).astype(int)
            z = rel[:, 2]
            order = np.argsort(z)                                # highest point wins per pixel
            u, v, z = u[order], v[order], z[order]
            lo, hi = np.percentile(z, 2), np.percentile(z, 98)
            zn = np.clip((z - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            col = cv2.applyColorMap(zn.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
            ok = (u >= 0) & (u < LIDAR_VIEW_PX) & (v >= 0) & (v < LIDAR_VIEW_PX)
            img[v[ok], u[ok]] = col[ok]
    if DRAW_DOG and have_pose:
        heading = math.pi / 2 if yaw is not None else _pose["yaw"]   # screen angle of the front
        L, W = DOG_SIZE_M[0] * _PX_PER_M / 2, DOG_SIZE_M[1] * _PX_PER_M / 2
        f = np.array([math.cos(heading), -math.sin(heading)])       # screen y points down
        l = np.array([-f[1], f[0]])
        corners = [half + s1 * L * f + s2 * W * l for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        cv2.polylines(img, [np.int32(corners)], True, (255, 255, 255), 1)
        tip = (half + f * (L + 0.3 * _PX_PER_M)).astype(int)
        cv2.arrowedLine(img, (half, half), (int(tip[0]), int(tip[1])), (255, 255, 255), 2,
                        tipLength=0.3)
    else:
        cv2.drawMarker(img, (half, half), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
    cv2.putText(img, info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    mode = ("dog front = up" if yaw is not None else
            ("odom axes (no pose yet)" if not have_pose else "odom axes"))
    cv2.putText(img, f"rings = 1 m, colour = height, {mode}", (8, LIDAR_VIEW_PX - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    return img


def save_lidar(idx, t_host, pts, meta):
    base = os.path.join(_LIDAR_DIR, f"lidar_{idx:06d}")
    if "npz" in OUTPUT_FORMATS:
        np.savez_compressed(base + ".npz", points=pts, t_host_s=t_host,
                            stamp=np.nan if meta.get("stamp") is None else meta["stamp"],
                            origin=np.asarray(meta.get("origin") or [np.nan] * 3, float),
                            resolution=meta.get("resolution") or np.nan,
                            frame_id=str(meta.get("frame_id")),
                            pose_xyz=np.asarray(_pose["xyz"] if _pose["xyz"] is not None
                                                else [np.nan] * 3, float),
                            pose_yaw_rad=np.nan if _pose["yaw"] is None else _pose["yaw"])
    if "ply" in OUTPUT_FORMATS:
        with open(base + ".ply", "wb") as fh:
            fh.write((f"ply\nformat binary_little_endian 1.0\n"
                      f"comment t_host_s {t_host:.6f} stamp {meta.get('stamp')}\n"
                      f"element vertex {len(pts)}\nproperty float x\nproperty float y\n"
                      f"property float z\nend_header\n").encode())
            fh.write(pts.astype("<f4").tobytes())
    if "csv" in OUTPUT_FORMATS:
        np.savetxt(base + ".csv", pts, fmt="%.3f", delimiter=",", header="x,y,z", comments="")


def roi_count(pts, meta):
    if not len(pts):
        return 0
    d = np.linalg.norm((pts - map_centre(meta))[:, :2], axis=1)
    return int(np.count_nonzero(d < OFFSET_ROI_RADIUS_M))


def estimate_offset(vid_sig, lid_sig):
    """Cross-correlate video motion with |change| in LiDAR ROI count. + = LiDAR lags."""
    if len(vid_sig) < 10 or len(lid_sig) < 5:
        return None, None
    tv, sv = np.array(vid_sig).T
    tl, cl = np.array(lid_sig).T
    tl, sl = (tl[1:] + tl[:-1]) / 2, np.abs(np.diff(cl))     # change sits between samples
    t0, t1 = max(tv[0], tl[0]), min(tv[-1], tl[-1])
    grid = np.arange(t0, t1, 1.0 / OFFSET_GRID_HZ)
    if len(grid) < OFFSET_GRID_HZ * 3:
        return None, None
    a = np.interp(grid, tv, sv)
    b = np.interp(grid, tl, sl)
    a, b = (a - a.mean()) / (a.std() + 1e-9), (b - b.mean()) / (b.std() + 1e-9)
    max_k = int(OFFSET_MAX_LAG_S * OFFSET_GRID_HZ)
    lags = np.arange(-max_k, max_k + 1)
    r = [np.mean(a[max(0, -k):len(a) - max(0, k)] * b[max(0, k):len(b) - max(0, -k)])
         for k in lags]
    best = int(np.argmax(r))
    return lags[best] / OFFSET_GRID_HZ, float(r[best])


# ---- Main loop (GUI must run in the main thread on macOS) --------------------
def main():
    print("Receive-only viewer: no motion commands are sent. Keep your own e-stop handy.")
    if OFFSET_TEST and SOURCE == "robot" and LIDAR_TOPIC.endswith("voxel_map_compressed"):
        sys.exit("OFFSET_TEST is off for now: the voxel map is too slow to show a waving hand "
                 "(checked 2026-12-03). It needs a live per-scan cloud topic.")
    if OFFSET_TEST:
        print(f"OFFSET TEST: for {OFFSET_TEST_S} s, wave a hand in and out of view about "
              f"every 2 s, within {OFFSET_ROI_RADIUS_M} m of the dog. Keep the dog still.")
    saving = SAVE_LIDAR or SAVE_VIDEO or SAVE_TIMESTAMPS or SAVE_MATCHED_FRAMES or OFFSET_TEST
    if saving:
        os.makedirs(_LIDAR_DIR, exist_ok=True)
        if SAVE_MATCHED_FRAMES:
            os.makedirs(_MATCH_DIR, exist_ok=True)
        print(f"Saving to {_RUN_DIR}")
    ts_fh = open(os.path.join(_RUN_DIR, "timestamps.csv"), "w", newline="") if SAVE_TIMESTAMPS else None
    ts = csv.writer(ts_fh) if ts_fh else None
    if ts:
        ts.writerow(["stream", "index", "t_host_s", "robot_stamp", "video_pts",
                     "video_time_base_s", "n_points", "pose_x", "pose_y", "pose_z", "yaw_deg"])
    m_fh = open(os.path.join(_RUN_DIR, "matches.csv"), "w", newline="") if saving else None
    mw = csv.writer(m_fh) if m_fh else None
    if mw:
        mw.writerow(["lidar_index", "lidar_t_host_s", "video_index", "video_t_host_s",
                     "gap_s_after_offset"])

    threading.Thread(target=receiver_thread, daemon=True).start()

    writer, vid_i, lid_i, lid_saved, pose_i = None, 0, 0, 0, 0
    frames = deque()                     # (t_corrected, index, img) for matching
    pending = deque()                    # (t_lidar, lidar_index) waiting for frames
    last_img, last_gray, last_lidar, last_vt = None, None, None, None
    vid_sig, lid_sig = [], []
    v_times, l_times = deque(maxlen=30), deque(maxlen=30)
    t_start = now()

    def rate(q):
        return (len(q) - 1) / (q[-1] - q[0]) if len(q) > 1 and q[-1] > q[0] else 0.0

    try:
        while not _stop.is_set():
            if _DURATION and now() - t_start > _DURATION:
                break
            try:
                kind, t, payload = _items.get(timeout=0.02)
            except queue.Empty:
                kind = None
            if kind == "video":
                img, pts_v, tb = payload
                vid_i += 1
                v_times.append(t)
                last_img = img
                if ts:
                    ts.writerow(["video", vid_i, f"{t:.6f}", "", pts_v, tb, ""])
                if SAVE_VIDEO:
                    if writer is None:
                        h, w = img.shape[:2]
                        writer = cv2.VideoWriter(os.path.join(_RUN_DIR, "video.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                                 VIDEO_RECORD_FPS, (w, h))
                    writer.write(img)
                frames.append((t + VIDEO_LIDAR_OFFSET_S, vid_i, img if SAVE_MATCHED_FRAMES else None))
                while frames and frames[0][0] < t - _BUF_S:
                    frames.popleft()
                if OFFSET_TEST:
                    g = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                    if last_gray is not None:
                        vid_sig.append(((t + last_vt) / 2, float(np.mean(np.abs(g - last_gray)))))
                    last_gray, last_vt = g, t
            elif kind == "pose":
                xyz, yaw, stamp = payload
                _pose.update(xyz=xyz, yaw=yaw, stamp=stamp)
                pose_i += 1
                if ts:
                    ts.writerow(["pose", pose_i, f"{t:.6f}", "" if stamp is None else f"{stamp:.6f}",
                                 "", "", "", f"{xyz[0]:.4f}", f"{xyz[1]:.4f}", f"{xyz[2]:.4f}",
                                 f"{math.degrees(yaw):.2f}"])
            elif kind == "lidar":
                pts, meta = payload
                lid_i += 1
                l_times.append(t)
                last_lidar = (pts, meta)
                if ts:
                    ts.writerow(["lidar", lid_i, f"{t:.6f}", meta.get("stamp"), "", "", len(pts)])
                if SAVE_LIDAR and (lid_i - 1) % SAVE_EVERY_N == 0:
                    save_lidar(lid_i, t, pts, meta)
                    lid_saved += 1
                pending.append((t, lid_i))
                if OFFSET_TEST:
                    lid_sig.append((t, roi_count(pts, meta)))

            # Resolve LiDAR matches once frames after (t + tolerance) have arrived.
            while pending and mw and frames and frames[-1][0] > pending[0][0] + MATCH_TOLERANCE_S:
                tl, li = pending.popleft()
                best = min(frames, key=lambda f: abs(f[0] - tl))
                gap = best[0] - tl
                if abs(gap) <= MATCH_TOLERANCE_S:
                    mw.writerow([li, f"{tl:.6f}", best[1], f"{best[0] - VIDEO_LIDAR_OFFSET_S:.6f}",
                                 f"{gap:.6f}"])
                    if SAVE_MATCHED_FRAMES and best[2] is not None:
                        cv2.imwrite(os.path.join(_MATCH_DIR, f"lidar_{li:06d}.jpg"), best[2])
                else:
                    mw.writerow([li, f"{tl:.6f}", "", "", ""])

            if kind is None or _items.qsize() == 0:      # draw only when caught up
                if SHOW_VIDEO and last_img is not None:
                    show = last_img if VIDEO_SCALE == 1.0 else cv2.resize(
                        last_img, None, fx=VIDEO_SCALE, fy=VIDEO_SCALE)
                    cv2.imshow("Go2 camera", show)
                if SHOW_LIDAR and last_lidar is not None:
                    info = (f"{len(last_lidar[0])} pts  LiDAR {rate(l_times):.1f} Hz  "
                            f"video {rate(v_times):.1f} fps  saved {lid_saved}")
                    cv2.imshow("Go2 LiDAR (top-down)", render_topdown(*last_lidar, info))
                if SHOW_VIDEO or SHOW_LIDAR:
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"):
                        break
                    if k == ord("s") and last_lidar is not None:
                        os.makedirs(_LIDAR_DIR, exist_ok=True)
                        save_lidar(lid_i, now(), *last_lidar)
                        print(f"Snapshot saved: lidar_{lid_i:06d}")
    except KeyboardInterrupt:
        pass
    finally:
        _stop.set()
        if writer is not None:
            writer.release()
        for fh in (ts_fh, m_fh):
            if fh:
                fh.close()
        if SHOW_VIDEO or SHOW_LIDAR:
            cv2.destroyAllWindows()

    print(f"Received {vid_i} video frames, {lid_i} LiDAR messages ({lid_saved} saved).")
    if SAVE_VIDEO and vid_i and rate(v_times):
        print(f"Measured video rate ~{rate(v_times):.1f} fps (mp4 header says "
              f"{VIDEO_RECORD_FPS}; timestamps.csv has the true times).")
    if OFFSET_TEST:
        lag, r = estimate_offset(vid_sig, lid_sig)
        with open(os.path.join(_RUN_DIR, "offset_signals.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["stream", "t_host_s", "value"])
            w.writerows([("video_motion", f"{a:.6f}", f"{b:.4f}") for a, b in vid_sig])
            w.writerows([("lidar_roi_count", f"{a:.6f}", int(b)) for a, b in lid_sig])
        if lag is None:
            print("Offset test: not enough data. Run longer or check both streams arrive.")
        else:
            print(f"Offset test: LiDAR lags video by {lag:+.3f} s (correlation {r:.2f}).")
            print("Trust it only if correlation is clearly > 0.3; set VIDEO_LIDAR_OFFSET_S "
                  f"= {lag:.3f} to use it.")
    if saving:
        print(f"Files in {_RUN_DIR}")


if __name__ == "__main__":
    main()
