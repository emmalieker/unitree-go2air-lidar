# Unitree Go2 Air LiDAR – live viewer, recorder and room reconstruction

View and record the front camera and LiDAR of a **Unitree Go2 Air robot dog** from your laptop over Wi-Fi, then turn a recording into a 3D model of the room. It only receives data and **sends no motion commands**: you steer the dog with the Unitree remote controller while the laptop records.

![Room model built from one walk of the Go2 Air: 5 cm voxels, coloured by height](docs/room_voxels.gif)

| Script | What it does |
|---|---|
| `camera_lidar_viewer.py` | Shows the camera and a top-down LiDAR view live, and saves both with timestamps |
| `room_reconstruct.py` | Works offline: merges the saved LiDAR frames of a run into one room model (point cloud, voxel cubes, optional smooth mesh) |

Connection is handled by [unitree_webrtc_connect](https://github.com/legion1581/unitree_webrtc_connect), so it needs no jailbreak and no SDK/EDU access.

> **Status:** working research code, not a polished tool. Both scripts were used with a real Go2 Air (firmware V1.1.11) and macOS, over the local Wi-Fi network (STA mode). Other models, firmware versions and operating systems are untested with the dog.

## Setup

```bash
brew install portaudio        # macOS only; needed by a dependency of the library
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install open3d            # optional: smooth mesh and 3D window
```

If `open3d` is installed but fails to load on a Mac, `brew install libusb` fixed it for us.

## Try it without a dog

Set `SOURCE = "simulate"` at the top of `camera_lidar_viewer.py`. It then shows a synthetic camera and two walls, and saves files in the same format, which `room_reconstruct.py` can read.

## 1. View and record

```bash
python camera_lidar_viewer.py
```

Put the robot and the laptop on the same Wi-Fi network and **close the Unitree app**, because the robot accepts only one WebRTC client at a time. The script finds the robot automatically; if that fails, set `ROBOT_IP`. Walk the dog around with its own remote while recording. In either window, `q` quits and `s` saves a snapshot of the current LiDAR frame. The LiDAR stays on when the script ends.

<table>
<tr>
<td width="50%"><img src="docs/live_topdown.gif" width="400" alt="Live top-down LiDAR view while the dog walks: the dog is in the centre, its front is up, rings are 1 m apart"></td>
<td width="50%" valign="top">
<b>Live top-down LiDAR view</b><br><br>
Redrawn from a recorded walk, at about 5× real speed.<br><br>
<b>Centre:</b> the Go2, a to-scale render from its MuJoCo model. The arrow points to its front. The live window shows the dog as a plain white rectangle.<br><br>
<b>Rings:</b> 1 m apart.<br><br>
<b>Colour:</b> height.
</td>
</tr>
</table>

Each run is saved in `lidar_logs/<date_time>/`:

| File | Content |
|---|---|
| `lidar/*.npz`, `lidar/*.ply` | One point cloud per LiDAR message (metres, `odom` frame). The NPZ also holds the dog's pose. |
| `video.mp4` | Front camera. The true frame times are in `timestamps.csv`. |
| `timestamps.csv` | Laptop receive time of every video frame, LiDAR message and pose |
| `matches.csv` | The nearest video frame for each LiDAR message |

**Disk space:** our two recordings (8 and 17 minutes) take 3.5 GB together. Raise `SAVE_EVERY_N` or remove `"ply"` from `OUTPUT_FORMATS` to save less.

## 2. Reconstruct the room

```bash
python room_reconstruct.py
```

By default it uses the newest run (`RUN_DIRS` selects others). It keeps only voxels seen in at least 30 % of the frames that covered them (`MIN_HIT_FRACTION`), which removes most people and other moving things. The results go to `room_models/<date_time>/`:

| File | Content |
|---|---|
| `room_points.ply` | Voxel centres, coloured by height |
| `room_voxels.ply`, `.obj` | One cube per voxel; the easiest to look at in Blender |
| `room_mesh.ply`, `.obj` | Smooth Poisson surface (needs `open3d`) |
| `trajectory.obj` | The path the dog walked |
| `summary.json` | Settings and counts |

| Point cloud | Voxel model with the dog's path, in Blender |
|---|---|
| ![Point cloud of the room, coloured by height](docs/room_points.gif) | ![Voxel model and the dog's path in Blender](docs/room_blender.gif) |

## What the LiDAR data can and cannot do

Measured on our Go2 Air over Wi-Fi:

| Stream | Topic | Rate |
|---|---|---|
| LiDAR voxel map | `rt/utlidar/voxel_map_compressed` | 7.7 Hz |
| Dog position and heading | `rt/utlidar/robot_pose` | 19 Hz |
| Front camera | WebRTC video | 14 fps |

- **It is a map, not a raw scan.** The dog sends an accumulated voxel map (5 cm voxels, a 6.4 × 6.4 m window that moves with the dog). The raw cloud topics we tried (`rt/utlidar/cloud`, `cloud_deskewed`, `voxel_map`) stayed silent.
- **It is slow to change.** A hand waved near the dog does not show up, so the built-in camera-to-LiDAR delay test (`OFFSET_TEST`) only works in simulation.
- **No ceiling.** The map covers about 1.9 m in height.
- **Drift is not corrected.** The model relies on the dog's own position estimate, with no loop closure.
- **LiDAR can pause.** In one 17-minute recording it stopped for about 9 minutes while video and pose continued; we don't know why. The `[diag]` lines in the terminal show whether messages still arrive.
- **The smooth mesh can come out inside out.** If it looks wrong in Blender, flip its normals (Edit Mode: Mesh > Normals > Flip).

## Configuration

Everything is set in the **MASTER VALUES** block at the top of each script: connection, display, what to save, and for the reconstruction the filter, height crop and mesh detail.

There is no digital-twin preset, unlike in the control repos, because the [twin](https://github.com/emmalieker/unitree-go2air-digital-twin) does not simulate the LiDAR. Use `SOURCE = "simulate"` instead.

**Privacy:** recordings contain camera video and the layout of real rooms. `lidar_logs/` and `room_models/` are git-ignored; check them before sharing.

## Author

Emma L. D. Lieker, 2026-12-23, version 1.6.0

## Acknowledgements

Thanks to ARAYA Inc., Tokyo, Japan, for letting me use their Unitree Go2 Air to develop and test these scripts.

## License and citation

[MIT](LICENSE). If you use this in your work, please cite it using [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).

## ⚠️ Disclaimer

Use at your own risk. The scripts only receive data, but keep a clear area around the robot and the physical remote in hand as an independent stop whenever it is powered. This project is not affiliated with Unitree Robotics.
