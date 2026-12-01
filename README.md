# small-person-pose-yolov8

Command-line tools for **detecting small or distant people and estimating their pose in high-resolution video** with YOLOv8.
On a full high-resolution frame, far-away people shrink to a few pixels after the model resizes the image. These tools work around that by running the model on **tiles** (sliding windows) or on **dynamic crops** around each person, then mapping the results back to the original frame.

![Dynamic crop on the Shinjuku crossing: a pose skeleton on each small person](docs/assets/demo.gif)

## Approaches

| Script | Approach | Output |
|---|---|---|
| `sliding_window_pose.py` | Splits each frame into overlapping tiles, runs YOLOv8-pose on the tiles, shifts boxes and keypoints back to frame coordinates and merges duplicates with NMS (default IoU 0.5). One frame at a time. | boxes + keypoints |
| `sliding_window_pose_batch.py` | Same as above, but the tiles of `--batch-size` frames (default 16) are sent to the model together. | boxes + keypoints |
| `sliding_window_pose_sort.py` | Batched sliding window + [SORT](https://github.com/abewley/sort) tracking, which gives each person a persistent ID. SORT returns filtered boxes, so they are matched back to the detections one-to-one by IoU >= 0.3; only detections that belong to a confirmed track are drawn. | boxes + keypoints + track IDs |
| `dynamic_crop_pose.py` | Two stages: YOLOv8x detects people on the full frame (`--det-imgsz`, default 1280), then YOLOv8-pose runs on a padded crop (`--padding`, default 50 px) around each person. Each crop keeps only the pose that matches its detector box (one pose per detected person; neighbours caught in the padding are dropped), keypoints are put back into the frame, and overlapping detector boxes are merged with NMS. | boxes + keypoints |
| `sahi_sliced_detection.py` | Baseline with [SAHI](https://github.com/obss/sahi) sliced inference (512 x 512 slices, 20 % overlap by default). | boxes only |

### Sliding window (`sliding_window_pose.py`, `sliding_window_pose_batch.py`)

```mermaid
flowchart LR
    A["Frame"] --> B["Tiles<br/>(last row/column flush<br/>with the border)"]
    B --> C["YOLOv8-pose<br/>predict() per tile batch"]
    C --> E["Shift to frame<br/>coordinates"]
    E --> D["Per-person keypoint filter"]
    D --> F["NMS merge<br/>(boxes + keypoints)"]
    F --> G["Annotated video"]
```

### Sliding window + SORT (`sliding_window_pose_sort.py`)

```mermaid
flowchart LR
    A["Merged detections<br/>of one frame"] --> B["SORT update<br/>[x1,y1,x2,y2,score]"]
    B --> C["Match tracks to<br/>detections by IoU"]
    C --> D["Draw boxes, keypoints<br/>and track IDs"]
    A -. "no detections" .-> E["SORT update with<br/>empty array (ages tracks)"]
```

### Dynamic crop (`dynamic_crop_pose.py`)

```mermaid
flowchart LR
    A["Frame"] --> B["YOLOv8 detector<br/>(person, full frame)"]
    B --> C["Pad + clip each box<br/>to the frame"]
    C --> D["YOLOv8-pose<br/>on every crop"]
    D --> M["Keep the pose that<br/>matches the detector box"]
    M --> E["Shift to frame<br/>coordinates"]
    E --> F["NMS merge"]
    F --> G["Annotated video"]
```

### SAHI baseline (`sahi_sliced_detection.py`)

```mermaid
flowchart LR
    A["Frame"] --> B["SAHI slicing<br/>+ YOLOv8"]
    B --> C["SAHI postprocess<br/>(GREEDYNMM, IOS)"]
    C --> D["Boxes drawn on frame"]
    D --> E["Optional: window / video"]
```

## Installation

Requires Python 3.9 or newer. A GPU is optional: everything runs on the CPU (much slower) when no CUDA device is available.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` once in that window.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then install PyTorch and the requirements.

- **CPU only** (any OS):
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  ```
- **NVIDIA GPU**: first install the PyTorch build that matches your CUDA version from <https://pytorch.org/get-started/locally/>, then `pip install -r requirements.txt`.

macOS has no CUDA, so use the CPU path there.

YOLOv8 weights (`yolov8n-pose.pt`, `yolov8x.pt`) are downloaded automatically by Ultralytics on first run.

To run the tests: `pip install -r requirements-dev.txt` and then `python -m pytest`.

## Usage

```bash
# sliding window
python sliding_window_pose.py --source video.mp4 --output out.mp4 --window-size 640 --overlap 0.2

# sliding window, batched
python sliding_window_pose_batch.py --source video.mp4 --output out.mp4

# sliding window, batched + SORT tracking
python sliding_window_pose_sort.py --source video.mp4 --output out.mp4

# dynamic crop (detector + pose model)
python dynamic_crop_pose.py --source video.mp4 --output out.mp4 --det-weights yolov8x.pt --pose-weights yolov8n-pose.pt

# SAHI baseline (--view-img shows the frames, --save-img writes the video)
python sahi_sliced_detection.py --source video.mp4 --save-img

# no-tiling baseline: one tile = the whole frame, plain YOLOv8-pose, with per-frame counts
python sliding_window_pose.py --source video.mp4 --output baseline.mp4 --window-size 100000 --stats baseline.json
```

**No-tiling baseline.** If `--window-size` is at least the longest side of the frame, the frame is a single tile that covers it entirely, so the model sees the whole frame once and resizes it to its own default inference size (640), exactly as plain YOLOv8-pose would. Use it as the reference to compare the tiled runs against (same `--stats` file format).

By default every script processes the whole video from frame 0, on CUDA if available and otherwise on the CPU. To try settings quickly, process a short range:

```bash
python sliding_window_pose.py --source video.mp4 --output test.mp4 --start-frame 300 --max-frames 30 --device cpu
```

Exit codes: 0 on success, 1 for an error reported on stderr (invalid value, unreadable video, output equal to the input, CUDA requested but not available), 2 for a command-line syntax error.

### Arguments

`x` = the script takes the argument, `-` = it does not. SW = `sliding_window_pose.py`, BATCH = `sliding_window_pose_batch.py`, SORT = `sliding_window_pose_sort.py`, CROP = `dynamic_crop_pose.py`, SAHI = `sahi_sliced_detection.py`.

| Argument | Default | Description | SW | BATCH | SORT | CROP | SAHI |
|---|---|---|---|---|---|---|---|
| `--source` | *(required)* | input video | x | x | x | x | x |
| `--output` | `processed_video.mp4` (`output_video.mp4` for CROP) | output video; must differ from the input, folders are created | x | x | x | x | - |
| `--weights` | `yolov8n-pose.pt` | YOLOv8 pose weights (SAHI uses only the boxes) | x | x | x | - | x |
| `--det-weights` | `yolov8x.pt` | person detector (stage 1) | - | - | - | x | - |
| `--pose-weights` | `yolov8n-pose.pt` | pose model for the crops (stage 2) | - | - | - | x | - |
| `--window-size` | `640` | tile size in pixels (> 0) | x | x | x | - | - |
| `--overlap` | `0.2` | overlap between tiles, `0 <= x < 1` (SAHI: slice overlap) | x | x | x | - | x |
| `--slice-size` | `512` | SAHI slice size in pixels | - | - | - | - | x |
| `--batch-size` | `16` | frames whose tiles go to the model together | - | x | x | - | - |
| `--start-frame` | `0` | first frame to process | x | x | x | x | x |
| `--max-frames` | all frames | number of frames to process | x | x | x | x | x |
| `--device` | `auto` | `auto` (CUDA if available, else CPU), `cpu`, `cuda`, `cuda:N` or a GPU index | x | x | x | x | x |
| `--conf` | `0.3` (`0.2` for CROP) | pose confidence threshold | x | x | x | x | x |
| `--iou` | `0.8` (`0.5` for CROP) | NMS IoU inside the model, per tile / crop | x | x | x | x | - |
| `--merge-iou` | `0.5` | NMS IoU that merges the tiles / crops of one frame | x | x | x | x | - |
| `--min-keypoints` | `2` | visible keypoints a person needs to be kept (0 keeps all) | x | x | x | x | - |
| `--kpt-conf` | `0.0` | a keypoint counts as visible above this confidence | x | x | x | x | - |
| `--stats` | none | write per-frame people counts and timing to this JSON file (must differ from `--source` and `--output`; SAHI writes only `people` and `small_people`) | x | x | x | x | x |
| `--tile-batch` | `32` | tiles / crops sent to the model per call (lower it if memory runs out) | x | x | x | x | - |
| `--max-age` | `1` | SORT: frames a track survives without a detection | - | - | x | - | - |
| `--min-hits` | `3` | SORT: detections needed before a track is drawn | - | - | x | - | - |
| `--padding` | `50` | pixels added around each person before cropping | - | - | - | x | - |
| `--det-conf` | `0.25` | detector confidence | - | - | - | x | - |
| `--det-imgsz` | `1280` | detector inference size | - | - | - | x | - |
| `--crop-imgsz` | `256` | pose inference size of each crop | - | - | - | x | - |
| `--view-img` | off | show the frames in a window (press `q` to stop) | - | - | - | - | x |
| `--save-img` | off | write the video to `ultralytics_results_with_pose/exp*/<name>.mp4` | - | - | - | - | x |
| `--exist-ok` | off | reuse `exp` instead of creating `exp2`, `exp3`, ... | - | - | - | - | x |

Accepted ranges (anything else is an error with exit code 1): `--window-size`, `--slice-size`, `--batch-size`, `--tile-batch`, `--det-imgsz` and `--crop-imgsz` must be greater than 0; `--max-frames` greater than 0; `--start-frame`, `--padding`, `--min-keypoints`, `--max-age` and `--min-hits` at least 0; `--conf`, `--iou`, `--merge-iou`, `--kpt-conf` and `--det-conf` between 0 and 1. A `--device` such as `cuda:3` is refused when that GPU does not exist.

## Stats (`--stats PATH`)

With `--stats PATH` a script writes a JSON file when the run finishes (it is not written if the run stops with an error). The people counted are the ones drawn in the output video (with SORT, only the tracked ones).

```json
{
  "summary": {"frames": 0, "seconds": 0.0, "seconds_per_frame": 0.0,
              "people": {"mean": 0.0, "max": 0}, "small_people": {"mean": 0.0, "max": 0},
              "with_pose": {"mean": 0.0, "max": 0}, "small_with_pose": {"mean": 0.0, "max": 0},
              "track_ids_seen": 0,
              "settings": {"script": "sliding_window_pose", "args": {}}},
  "frames": [{"frame": 0, "people": 0, "small_people": 0, "with_pose": 0, "small_with_pose": 0}]
}
```

- `frame`: absolute frame index (it starts at `--start-frame`). `people`: people in the frame.
- `small_people`: people whose box is shorter than 64 px (`SMALL_HEIGHT_PX`, box height in frame pixels).
- `with_pose`: people with at least 5 keypoints (`POSE_MIN_KEYPOINTS`) of confidence 0.5 or more (`POSE_KEYPOINT_CONF`). `small_with_pose`: both conditions.
- `summary`: number of `frames`, mean and max of each count, `seconds` (wall-clock time of the processing loop, models already loaded) and `seconds_per_frame`. `settings` has the script name and all its parsed arguments. `track_ids_seen` (number of distinct track IDs drawn) is only in the SORT script.
- `sahi_sliced_detection.py` has no keypoints, so its records and summary have only `people` and `small_people`.
- The thresholds are constants in `tilepose/stats.py`.

## Samples

[`samples/shinjuku_10s.mp4`](samples/shinjuku_10s.mp4): 10 s of the Shinjuku scramble crossing at night, filmed from high above, with about a hundred small people crossing at once. Source and how it was cut: [`samples/README.md`](samples/README.md).

## Results

People per frame on the Shinjuku sample (300 frames), from the `--stats` files in [`results/`](results/) (commands in [`results/README.md`](results/README.md)). "Small" = box shorter than 64 px; "with pose" = at least 5 keypoints of confidence 0.5 or more.

| Run | People (mean / max) | Small (mean) | With pose (mean) | Video |
|---|---|---|---|---|
| No tiling (whole frame, plain YOLOv8n-pose) | 0.0 / 1 | 0.0 | 0.0 | [`shinjuku_fullframe.mp4`](results/shinjuku_fullframe.mp4) |
| Sliding window (640 px, overlap 0.2) | 15.1 / 23 | 1.0 | 14.8 | [`shinjuku_sliding_window.mp4`](results/shinjuku_sliding_window.mp4) |
| Sliding window + SORT, `--max-age 1` (240 track IDs) | 10.1 / 22 | 0.5 | 10.0 | - |
| Sliding window + SORT, `--max-age 15` (109 track IDs) | 10.7 / 22 | 0.5 | 10.5 | [`shinjuku_sort_max_age15.mp4`](results/shinjuku_sort_max_age15.mp4) |
| Dynamic crop, `--crop-imgsz 128` | 25.5 / 42 | 0.9 | 25.5 | - |
| Dynamic crop (defaults: detector 1280 px, crops 256 px) | 50.4 / 67 | 10.9 | 50.3 | [`shinjuku_dynamic_crop.mp4`](results/shinjuku_dynamic_crop.mp4) |
| Dynamic crop, `--det-imgsz 1920 --det-conf 0.15` | 102.9 / 132 | 37.8 | 102.4 | [`shinjuku_dynamic_crop_det1920.mp4`](results/shinjuku_dynamic_crop_det1920.mp4) |
| SAHI (boxes only, no keypoints) | 42.7 / 67 | 1.9 | - | - |

What the numbers show:

- **Plain YOLOv8n-pose finds almost nobody** in this view: the people are a few dozen pixels tall once the frame is resized to 640. Tiling alone raises it to about 15 per frame.
- **`yolov8n-pose` is the limit of the one-stage scripts.** It was trained mostly on people seen from the side; from this steep, top-down camera it misses many people even inside a single tile. The dynamic crop uses a stronger detector (`yolov8x`) to find people first, and the pose model only has to place keypoints, so it finds several times more.
- **Crop size.** 256 px crops find twice as many people as 128 px crops, which is why 256 is the default.
- **Detector size.** On dense, distant crowds the detector is the bottleneck: at 1920 px and confidence 0.15 it finds about twice as many people as at the default 1280 px / 0.25, at a much higher cost per frame.
- **SORT.** `--max-age 1` (the default) ends a track as soon as one frame misses the person, so the same people get new IDs again and again (240 IDs in 10 s). `--max-age 15` (half a second at 30 FPS) keeps them (109 IDs). Use a higher `--max-age` for crowded scenes. `--min-hits 3` hides a new track during its first frames (except at the very start of the video), so SORT draws fewer people than the plain sliding window.
- **Visual check.** Frame 150 of the dynamic-crop videos was checked by eye: every skeleton is on a real person, with one skeleton per person. People in dark clothing and people partly hidden by others are still missed, so the counts are lower than the real crowd (roughly a hundred or more people in that frame).

## Notes and limitations

- **Frame range.** `--start-frame` is the absolute frame index (seeking is done by the video backend and can be approximate for some codecs); `--max-frames` counts processed frames. A start frame at or past the end of a video of known length is an error.
- **Tiles.** The stride is `floor(window * (1 - overlap))`. The last tile of each row and column is moved back so that it ends exactly at the frame border (it overlaps its neighbour more instead of being a thin sliver), and no tile is clipped. A frame smaller than the window is processed as a single tile. Each tile is resized by the model to its own inference size (640 by default); the returned coordinates are already in tile pixels, so shifting by the tile origin is enough. A window larger than 640 is therefore downscaled before inference.
- **Cut people.** A person cut by a tile border produces a partial box; NMS only removes it if it overlaps the full box by more than `--merge-iou`. Keep the overlap larger than a typical person.
- **Keypoint filter.** A keypoint is visible if it is not exactly (0, 0) and its confidence is above `--kpt-conf`. The filter is applied per person (a person is dropped if fewer than `--min-keypoints` are visible). With the default `--kpt-conf 0.0` the filter removes few people; raise it to be stricter.
- **Inference calls.** All scripts call `model.predict()` on the tiles (`model.track()` would run a tracker across unrelated tiles). Use `sliding_window_pose_sort.py` for IDs. A larger `--tile-batch` uses more memory.
- **Merging.** NMS is class-agnostic (only the person class exists) and keypoints stay attached to their box.
- **SORT.** The tracker is updated once per frame, also when a frame has no detections, and starts numbering at 1 on every run. SORT reports every track during its first `--min-hits` frames; afterwards a track must have `--min-hits` consecutive matches. With `--max-age 1` a track is not drawn on a frame where its person was missed.
- **Dynamic crop.** The crop box is the detector box rounded outwards to whole pixels, plus `--padding`, clipped to the frame. The crops of one frame have different sizes and are sent to `predict()` together (up to `--tile-batch` per call), so the model letterboxes them to a common square; results can differ slightly from running one crop per call. Crops are resized to `--crop-imgsz` (256 by default; 128 found half as many people on the Shinjuku sample), so a large person is downscaled strongly; raise it for close-up people. A padded crop also shows parts of neighbouring people, which the pose model returns as extra, partial people; each crop keeps only the pose whose box has the highest IoU with its detector box (at least 0.3, `CROP_MATCH_IOU` in `tilepose/pipeline.py`), so the number of poses never exceeds the number of detector boxes. Only the pose-model boxes are drawn, so a person found by the detector but not by the pose model is not shown.
- **FPS.** If the input video reports 0, negative or invalid FPS, the output is written at 30 FPS. Output is `mp4v`.
- **Resources.** The input and output videos are released also when an error occurs.
- **SAHI baseline.** It requires `sahi` (tested with 0.14.1). The weights given by `--weights` are loaded directly (Ultralytics downloads known names). SAHI draws person boxes only, also with pose weights. The output folder and writer are created only with `--save-img`.

## Project structure

```
sliding_window_pose.py         # sliding window, one frame at a time
sliding_window_pose_batch.py   # batched sliding window
sliding_window_pose_sort.py    # batched sliding window + SORT
dynamic_crop_pose.py           # detector + dynamic crop + pose
sahi_sliced_detection.py       # SAHI baseline
sort.py                        # SORT tracker (third-party, see below)
tilepose/                      # shared code used by the scripts
    cli.py                     #   shared command-line options and validation
    detections.py              #   boxes + keypoints container, NMS merge, keypoint filter
    device.py                  #   --device resolution (CUDA / CPU)
    geometry.py                #   coordinate shifts, IoU, NMS, crop padding
    pipeline.py                #   model calls on tiles and crops
    render.py                  #   drawing
    runner.py                  #   video loops
    stats.py                   #   --stats records and summary
    tiling.py                  #   tile generation
    tracking.py                #   SORT wrapper and track-to-detection matching
    video.py                   #   video IO, frame range, FPS fallback
docs/assets/demo.gif           # demo animation used above
samples/                       # input clip and its source
results/                       # output videos, --stats JSON and commands
tests/                         # pytest suite (synthetic data only, no model weights)
pytest.ini
requirements.txt
requirements-dev.txt
LICENSE
README.md
.gitignore
```

## Credits and license

- `sort.py` is **[SORT: A Simple, Online and Realtime Tracker](https://github.com/abewley/sort)** by Alex Bewley, licensed under **GPL-3.0** (see the header of the file). It is included unchanged except that two display-only lines (`matplotlib.use('TkAgg')` and `from skimage import io`) are commented out. GPL-3.0 code may be combined with AGPL-3.0 code (GPL-3.0 section 13); `sort.py` itself stays under GPL-3.0.
- Uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and [SAHI](https://github.com/obss/sahi) (MIT).

This repository is released under the [AGPL-3.0](LICENSE).
