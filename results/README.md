# Results

All runs use [`samples/shinjuku_10s.mp4`](../samples/shinjuku_10s.mp4) (300 frames), the default `yolov8n-pose.pt` (and `yolov8x.pt` as the detector of the dynamic crop), and `--stats`. Each `.json` file has the per-frame counts and, under `summary.settings`, every argument of the run (paths reduced to file names).

The runs used `--device cpu`; on a CUDA machine leave it out. On this 1920 px wide video, `--window-size 1920` is a single tile covering the whole frame (the no-tiling baseline). The videos of the runs marked `-` are not kept; only their stats are.

| Video | Stats | Command |
|---|---|---|
| `shinjuku_fullframe.mp4` | `shinjuku_fullframe.json` | `python sliding_window_pose.py --source samples/shinjuku_10s.mp4 --output results/shinjuku_fullframe.mp4 --window-size 1920 --device cpu --stats results/shinjuku_fullframe.json` |
| `shinjuku_sliding_window.mp4` | `shinjuku_sliding_window.json` | `python sliding_window_pose.py --source samples/shinjuku_10s.mp4 --output results/shinjuku_sliding_window.mp4 --device cpu --stats results/shinjuku_sliding_window.json` |
| - | `shinjuku_sort_max_age1.json` | `python sliding_window_pose_sort.py --source samples/shinjuku_10s.mp4 --output results/shinjuku_sort_max_age1.mp4 --batch-size 8 --device cpu --stats results/shinjuku_sort_max_age1.json` |
| `shinjuku_sort_max_age15.mp4` | `shinjuku_sort_max_age15.json` | same, with `--max-age 15` |
| - | `shinjuku_dynamic_crop128.json` | `python dynamic_crop_pose.py --source samples/shinjuku_10s.mp4 --output results/shinjuku_dynamic_crop128.mp4 --crop-imgsz 128 --device cpu --stats results/shinjuku_dynamic_crop128.json` |
| `shinjuku_dynamic_crop.mp4` | `shinjuku_dynamic_crop.json` | `python dynamic_crop_pose.py --source samples/shinjuku_10s.mp4 --output results/shinjuku_dynamic_crop.mp4 --device cpu --stats results/shinjuku_dynamic_crop.json` |
| `shinjuku_dynamic_crop_det1920.mp4` | `shinjuku_dynamic_crop_det1920.json` | same, with `--det-imgsz 1920 --det-conf 0.15` |
| - | `shinjuku_sahi.json` | `python sahi_sliced_detection.py --source samples/shinjuku_10s.mp4 --save-img --exist-ok --device cpu --stats results/shinjuku_sahi.json` (boxes only) |

`sliding_window_pose_batch.py` gives the same detections as `sliding_window_pose.py` (same tiles, batched calls), so it has no separate result. The videos were re-encoded with H.264 (CRF 26) to keep the repository small.

`docs/assets/demo.gif` (6 s, 640×360, 8 FPS) is a crop of the crossing from `shinjuku_dynamic_crop_det1920.mp4`, from 2 s.

The summary of the counts is in the main [README](../README.md#results).
