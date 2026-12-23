"""
room_reconstruct.py - build a 3D model of the room from saved Go2 LiDAR runs (offline).

Works on the lidar_logs/<run>/ folders written by camera_lidar_viewer.py. No dog needed.
Every saved voxel-map frame is already in the same fixed room frame ("odom"), so frames
are merged directly: each 5 cm voxel is counted, and only voxels seen in at least
MIN_HIT_FRACTION of the frames whose window covered them are kept. That removes people
and other things that moved.

Outputs (in OUTPUT_DIR/<date_time>/), all in metres, z up (same as Blender):
  ply_points       room_points.ply      voxel centres, coloured by height
  ply_voxel_cubes  room_voxels.ply/.obj one cube per voxel (hidden faces removed)
  POISSON_MESH     room_mesh.ply/.obj   smooth surface, optional (needs: pip install open3d)
  trajectory       trajectory.obj       the dog's path (from timestamps.csv pose rows)
  summary.json     what went in and what came out

Blender: File > Import > Wavefront (.obj) for the cubes, mesh and path, or
File > Import > Stanford (.ply). A points-only PLY shows as loose vertices in Blender;
the cube model is the easiest to look at.

Limits: 5 cm resolution; the dog's map spans only ~1.9 m in height (no ceiling); the
dog's position estimate drifts on long walks and is not corrected (no loop closure).

Requirements: pip install numpy   (open3d only for POISSON_MESH / SHOW_3D)

v1.0.1: shows the real open3d import error and the Python in use.
v1.1.0: Poisson runs in a child process with fallbacks (POISSON_ATTEMPTS), so an open3d
crash no longer stops the script; better fix hint for open3d load errors.

Author: Emma L. D. Lieker, 2026-12-04, Version 1.1.0
"""

# =============================================================================
# MASTER VALUES - edit only this block
# =============================================================================
LOGS_DIR         = "lidar_logs"   # relative = next to this script
RUN_DIRS         = None           # None = newest run; "all"; or a list like ["20261203_154323"]
FRAME_STEP       = 3              # use every Nth saved frame (frames at 7.7 Hz overlap a lot)
MIN_HIT_FRACTION = 0.3            # keep voxels seen in >= this share of frames that covered them
MIN_COVERING_FRAMES = 5           # ...and covered by at least this many frames
CROP_Z_M         = (-0.3, 1.3)    # keep this height band (odom z, metres); None = no crop
OUTPUT           = ["ply_points", "ply_voxel_cubes", "trajectory"]
POISSON_MESH     = True           # also build a smooth Poisson surface (needs open3d)
POISSON_DEPTH    = 9              # Poisson detail (8 coarse ... 10 fine, slower)
POISSON_ATTEMPTS = [(POISSON_DEPTH, -1, 0.0),      # (depth, threads (-1 = all), jitter x res)
                    (POISSON_DEPTH, 1, 0.25),      # tried in order until one succeeds
                    (POISSON_DEPTH - 1, 1, 0.25)]
POISSON_TRIM_QUANTILE = 0.05      # drop the 5% least-supported mesh vertices (removes "bubbles")
SHOW_3D          = True           # interactive Open3D window at the end (if open3d installed)
OUTPUT_DIR       = "room_models"  # relative = next to this script
# =============================================================================

import os
import sys
import csv
import json
import glob
import subprocess
from datetime import datetime

import numpy as np

# ---- Derived values ---------------------------------------------------------
_HERE    = os.path.dirname(os.path.abspath(__file__))
_LOGS    = LOGS_DIR if os.path.isabs(LOGS_DIR) else os.path.join(_HERE, LOGS_DIR)
_OUT     = OUTPUT_DIR if os.path.isabs(OUTPUT_DIR) else os.path.join(_HERE, OUTPUT_DIR)
_OUT_RUN = os.path.join(_OUT, datetime.now().strftime("%Y%m%d_%H%M%S"))
_KEY_OFF = 1 << 20                # voxel index offset so keys stay positive
_VALID   = {"ply_points", "ply_voxel_cubes", "trajectory"}
assert set(OUTPUT) <= _VALID, f"OUTPUT must be from {_VALID}"


# ---- Input ------------------------------------------------------------------
def pick_runs():
    runs = sorted(d for d in glob.glob(os.path.join(_LOGS, "*")) if os.path.isdir(d))
    if not runs:
        sys.exit(f"No runs found in {_LOGS}")
    if RUN_DIRS is None:
        return runs[-1:]
    if RUN_DIRS == "all":
        return runs
    return [os.path.join(_LOGS, r) for r in RUN_DIRS]


def read_ply_xyz(path):
    with open(path, "rb") as fh:
        data = fh.read()
    i = data.index(b"end_header\n") + len(b"end_header\n")
    return np.frombuffer(data[i:], "<f4").reshape(-1, 3)


def load_frame(path):
    """Points (N x 3), origin, resolution, width (cells) of one saved LiDAR frame."""
    if path.endswith(".npz"):
        d = np.load(path)
        pts = d["points"].astype(np.float64)
        origin = np.asarray(d["origin"], float)
        res = float(d["resolution"])
    else:                                            # PLY written by the viewer
        pts = read_ply_xyz(path).astype(np.float64)
        origin, res = None, 0.05
    if origin is None or not np.all(np.isfinite(origin)):
        origin = pts.min(axis=0) if len(pts) else np.zeros(3)
    width = np.array([128, 128, 38])                 # dog's window (from the message metadata)
    return pts, origin, res, width


def frame_files(run):
    files = sorted(glob.glob(os.path.join(run, "lidar", "lidar_*.npz")))
    if not files:
        files = sorted(glob.glob(os.path.join(run, "lidar", "lidar_*.ply")))
    return files[::FRAME_STEP]


# ---- Voxel bookkeeping --------------------------------------------------------
def to_index(pts, res):
    # Points are voxel centres; floor() puts each centre in its own cell.
    return np.floor(pts / res).astype(np.int64)


def encode(idx):
    i = idx + _KEY_OFF
    return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]


def decode(keys):
    return np.stack([(keys >> 42) & 0x1FFFFF, (keys >> 21) & 0x1FFFFF, keys & 0x1FFFFF],
                    axis=1).astype(np.int64) - _KEY_OFF


def merge_counts(keys_a, cnt_a, keys_b, cnt_b):
    keys = np.concatenate([keys_a, keys_b])
    cnt = np.concatenate([cnt_a, cnt_b])
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=cnt).astype(np.int64)


# ---- Outputs ------------------------------------------------------------------
def height_colours(z):
    """Blue (low) -> green -> red (high), uint8 RGB."""
    t = np.clip((z - z.min()) / max(np.ptp(z), 1e-6), 0, 1)
    r = np.clip(2 * t - 1, 0, 1)
    g = 1 - np.abs(2 * t - 1)
    b = np.clip(1 - 2 * t, 0, 1)
    return (np.stack([r, g, b], 1) * 255).astype(np.uint8)


def write_ply_points(path, xyz, rgb):
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["r"], rec["g"], rec["b"] = rgb.T
    with open(path, "wb") as fh:
        fh.write(head.encode())
        fh.write(rec.tobytes())


_FACES = {  # neighbour direction -> 4 corner offsets (counter-clockwise seen from outside)
    (1, 0, 0):  [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
    (-1, 0, 0): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
    (0, 1, 0):  [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
    (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
    (0, 0, 1):  [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
}


def cube_mesh(idx, res):
    """Quads for every voxel face that has no neighbour. Returns vertices and quads."""
    keyset = encode(idx)
    corners = []
    for d, offs in _FACES.items():
        exposed = idx[~np.isin(encode(idx + np.array(d)), keyset)]
        corners.append(exposed[:, None, :] + np.array(offs)[None, :, :])   # (M, 4, 3)
    corners = np.concatenate(corners)
    u, inv = np.unique(encode(corners.reshape(-1, 3)), return_inverse=True)
    return decode(u).astype(float) * res, inv.reshape(-1, 4)


def write_obj(path, verts, faces=None, lines=None, comment=""):
    with open(path, "w") as fh:
        fh.write(f"# {comment}\n# units: metres, z up (odom frame of the Go2)\n")
        fh.write("".join(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in verts))
        if faces is not None:
            fh.write("".join("f " + " ".join(str(i + 1) for i in f) + "\n" for f in faces))
        if lines is not None:
            fh.write("l " + " ".join(str(i + 1) for i in lines) + "\n")


def write_ply_mesh(path, verts, faces, rgb=None):
    has_c = rgb is not None
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(verts)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            + ("property uchar red\nproperty uchar green\nproperty uchar blue\n" if has_c else "")
            + f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(head.encode())
        if has_c:
            rec = np.zeros(len(verts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
            rec["p"], rec["c"] = verts, rgb
            fh.write(rec.tobytes())
        else:
            fh.write(np.asarray(verts, "<f4").tobytes())
        n = faces.shape[1]
        rec = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", n)])
        rec["n"], rec["i"] = n, faces
        fh.write(rec.tobytes())


def read_trajectory(runs):
    path = []
    for run in runs:
        f = os.path.join(run, "timestamps.csv")
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            for row in csv.DictReader(fh):
                if row.get("stream") == "pose" and row.get("pose_x"):
                    path.append((float(row["pose_x"]), float(row["pose_y"]), float(row["pose_z"])))
    return np.array(path[::5]) if path else np.zeros((0, 3))


# ---- Main ---------------------------------------------------------------------
def main():
    runs = pick_runs()
    print("Runs:", ", ".join(os.path.basename(r) for r in runs))
    keys_all, hits = np.zeros(0, np.int64), np.zeros(0, np.int64)
    windows, res = [], 0.05                       # (lo_index, hi_index) per frame
    n_frames = 0
    for run in runs:
        files = frame_files(run)
        print(f"  {os.path.basename(run)}: {len(files)} frames (FRAME_STEP = {FRAME_STEP})")
        batch = []
        for k, f in enumerate(files):
            pts, origin, res, width = load_frame(f)
            if not len(pts):
                continue
            lo = np.floor(origin / res + 0.5).astype(np.int64) - 1
            windows.append((lo, lo + width + 1))
            batch.append(np.unique(encode(to_index(pts, res))))
            n_frames += 1
            if len(batch) >= 100 or k == len(files) - 1:
                b = np.concatenate(batch)
                u, c = np.unique(b, return_counts=True)
                keys_all, hits = merge_counts(keys_all, hits, u, c)
                batch = []
                print(f"\r    {k + 1}/{len(files)} frames, {len(keys_all)} voxels so far", end="")
        print()
    if not n_frames:
        sys.exit("No LiDAR frames found.")

    # How many frames covered each voxel (its cell was inside that frame's window)?
    idx = decode(keys_all)
    covered = np.zeros(len(idx), np.int64)
    for lo, hi in windows:
        covered += np.all((idx >= lo) & (idx < hi), axis=1)
    frac = hits / np.maximum(covered, 1)
    keep = (frac >= MIN_HIT_FRACTION) & (covered >= MIN_COVERING_FRAMES)
    centres = (idx + 0.5) * res
    if CROP_Z_M is not None:
        keep &= (centres[:, 2] >= CROP_Z_M[0]) & (centres[:, 2] <= CROP_Z_M[1])
    idx_k, cen_k = idx[keep], centres[keep]
    print(f"Voxels: {len(idx)} seen, {len(idx_k)} kept "
          f"(hit fraction >= {MIN_HIT_FRACTION}, covered >= {MIN_COVERING_FRAMES}, z crop {CROP_Z_M})")
    if not len(idx_k):
        sys.exit("Nothing left after filtering. Lower MIN_HIT_FRACTION or widen CROP_Z_M.")

    os.makedirs(_OUT_RUN, exist_ok=True)
    summary = {"runs": [os.path.basename(r) for r in runs], "frames_used": n_frames,
               "frame_step": FRAME_STEP, "voxels_seen": int(len(idx)),
               "voxels_kept": int(len(idx_k)), "resolution_m": res,
               "min_hit_fraction": MIN_HIT_FRACTION, "crop_z_m": CROP_Z_M,
               "extent_min_m": cen_k.min(0).round(3).tolist(),
               "extent_max_m": cen_k.max(0).round(3).tolist(), "files": []}
    rgb = height_colours(cen_k[:, 2])

    if "ply_points" in OUTPUT:
        write_ply_points(os.path.join(_OUT_RUN, "room_points.ply"), cen_k, rgb)
        summary["files"].append("room_points.ply")
    if "ply_voxel_cubes" in OUTPUT:
        v, q = cube_mesh(idx_k, res)
        vrgb = height_colours(v[:, 2])
        write_ply_mesh(os.path.join(_OUT_RUN, "room_voxels.ply"), v, q, vrgb)
        write_obj(os.path.join(_OUT_RUN, "room_voxels.obj"), v, faces=q,
                  comment=f"Go2 room voxels {res} m, {len(idx_k)} cubes")
        summary["files"] += ["room_voxels.ply", "room_voxels.obj"]
        print(f"Cube model: {len(q)} faces, {len(v)} vertices")
    if "trajectory" in OUTPUT:
        tr = read_trajectory(runs)
        if len(tr) > 1:
            write_obj(os.path.join(_OUT_RUN, "trajectory.obj"), tr, lines=range(len(tr)),
                      comment="Go2 path (pose rows of timestamps.csv)")
            summary["files"].append("trajectory.obj")
        else:
            print("Trajectory: no pose rows found (needs a run from viewer v1.2.0 or later).")

    o3d = None
    if POISSON_MESH or SHOW_3D:
        try:
            import open3d as o3d
        except Exception as e:                       # show the real reason, not a guess
            print(f"open3d could not be imported, so the Poisson mesh and 3D window are "
                  f"skipped.\n  Python running this script: {sys.executable}\n"
                  f"  Error: {e!r}\n  Fix: " + (f"{sys.executable} -m pip install open3d"
                  if isinstance(e, ModuleNotFoundError) else
                  "open3d is installed but cannot load; see the error (e.g. a missing system "
                  "library: brew install <name>)"))
    if o3d is not None and POISSON_MESH:
        # Poisson runs in a child process: on some Macs open3d's Poisson code aborts
        # ("Failed to close loop") and would otherwise kill this whole script.
        tmp = os.path.join(_OUT_RUN, "_poisson_input.npy")
        np.save(tmp, cen_k)
        ok = False
        for depth, threads, jitter in POISSON_ATTEMPTS:
            print(f"Poisson mesh: depth {depth}, threads {threads}, jitter {jitter} ...")
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--poisson-child",
                                tmp, _OUT_RUN, str(depth), str(threads), str(jitter), str(res)])
            if r.returncode == 0 and os.path.exists(os.path.join(_OUT_RUN, "room_mesh.obj")):
                ok = True
                summary["files"] += ["room_mesh.ply", "room_mesh.obj"]
                summary["poisson"] = {"depth": depth, "threads": threads, "jitter": jitter}
                break
            print(f"  failed (exit code {r.returncode}), trying the next setting")
        os.remove(tmp)
        if not ok:
            print("Poisson mesh failed with every setting in POISSON_ATTEMPTS; "
                  "the other files are fine.")

    with open(os.path.join(_OUT_RUN, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"Saved to {_OUT_RUN}: {', '.join(summary['files'])}")

    if SHOW_3D and o3d is not None:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cen_k))
        pc.colors = o3d.utility.Vector3dVector(rgb / 255.0)
        grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pc, voxel_size=res)
        o3d.visualization.draw_geometries([grid], window_name="Go2 room model")


def poisson_child(npy, out_dir, depth, threads, jitter, res):
    """Build the Poisson mesh in its own process (called by main via subprocess)."""
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    pts = np.load(npy)
    if jitter > 0:      # break the perfect 5 cm grid, which can upset the iso-surface step
        pts = pts + np.random.default_rng(0).uniform(-jitter * res, jitter * res, pts.shape)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * res, max_nn=30))
    pc.orient_normals_consistent_tangent_plane(15)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pc, depth=depth, n_threads=threads)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, POISSON_TRIM_QUANTILE))
    mesh = mesh.crop(pc.get_axis_aligned_bounding_box())
    mv, mf = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    write_ply_mesh(os.path.join(out_dir, "room_mesh.ply"), mv, mf,
                   height_colours(mv[:, 2]) if len(mv) else None)
    write_obj(os.path.join(out_dir, "room_mesh.obj"), mv, faces=mf,
              comment=f"Go2 room Poisson mesh depth {depth}")
    print(f"  Poisson mesh: {len(mf)} triangles")


if __name__ == "__main__":
    if len(sys.argv) == 8 and sys.argv[1] == "--poisson-child":
        _, _, a_npy, a_out, a_depth, a_thr, a_jit, a_res = sys.argv
        poisson_child(a_npy, a_out, int(a_depth), int(a_thr), float(a_jit), float(a_res))
    else:
        main()
