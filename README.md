<div align="center">

# 🚦 Traffic Auditor
### AI-Powered Intersection Analytics Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8%2F26n-00FFFF?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyQzYuNDggMiAyIDYuNDggMiAxMnM0LjQ4IDEwIDEwIDEwIDEwLTQuNDggMTAtMTBTMTcuNTIgMiAxMiAyem0tMiAxNWwtNS01IDEuNDEtMS40MUwxMCAxNC4xN2w3LjU5LTcuNTlMMTkgOGwtOSA5eiIvPjwvc3ZnPg==)](https://ultralytics.com)
[![Gemini](https://img.shields.io/badge/Gemini-3.1%20Flash%20Lite-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://deepmind.google/gemini)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

<br/>

**A fully automated, multimodal AI system that ingests raw traffic CCTV videos and delivers deep intersection analytics — vehicle counts, trajectory classification, motion heatmaps, and Gemini-powered natural language reports — with zero manual configuration.**

<br/>

<table>
  <tr>
    <td align="center"><img src="assets/demo_frame1.png" width="340" alt="Live tracking — early in video (Count: 7)"/><br/><sub><b>Live Tracking — ADAPTIVE ROI + Bounding Boxes</b></sub></td>
    <td align="center"><img src="assets/demo_frame2.png" width="340" alt="Live tracking — later in video (Count: 39)"/><br/><sub><b>Live Tracking — 39 Vehicles Counted Mid-Video</b></sub></td>
  </tr>
</table>

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [Pipeline Architecture](#-pipeline-architecture)
4. [Tech Stack](#-tech-stack)
5. [Output Showcase](#-output-showcase)
6. [Project Structure](#-project-structure)
7. [Quickstart — Google Colab](#-quickstart--google-colab)
8. [Configuration Reference](#-configuration-reference)
9. [Output Files Explained](#-output-files-explained)
10. [How the Core Algorithms Work](#-how-the-core-algorithms-work)
11. [Future Roadmap](#-future-roadmap)
12. [License](#-license)

---

## 🧭 Overview

**Traffic Auditor** transforms raw intersection footage into actionable intelligence. It is built as a modular, 6-phase Google Colab pipeline that processes up to 7 video feeds sequentially — requiring no manual ROI drawing, no hand-tuned line coordinates, and no computer vision expertise to operate.

**The system answers:**
- How many unique vehicles passed through this intersection?
- Were they going straight, turning left, or turning right?
- Where were the traffic hotspots?
- Was congestion low, medium, or high?
- Were there any anomalies (accidents, illegal manoeuvres)?

All of this is produced automatically, end-to-end, from raw `.mp4` input.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🎯 **Auto-Adaptive ROI** | Counting zone is automatically computed from motion heatmaps — no manual line drawing |
| 🔢 **Bidirectional Penetration Counting** | Counts vehicles from any direction using a polygon state machine, eliminating double-counts |
| 🏷️ **Persistent Vehicle IDs** | ByteTrack maintains stable IDs across frames, even through partial occlusion |
| 🛣️ **Trajectory Classification** | Each vehicle is classified: `straight`, `left_turn`, `right_turn`, or `stationary` |
| 🔥 **Motion Heatmaps** | Gaussian-smoothed density maps + directional vector fields reveal traffic flow patterns |
| 🤖 **Gemini AI Reasoning** | Hybrid multimodal report: compressed video + heatmap + YOLO stats → natural language insights |
| 📊 **Radar Map Visualizations** | Temporal scatter plots and KDE density heatmaps from full coordinate data |
| ⚡ **Memory-Efficient Design** | Bootstrap-then-stream architecture avoids double inference; 1 FPS sampling for Colab free tier |

---

## 🏗️ Pipeline Architecture

```
 Raw Video (video1.mp4 … video7.mp4)
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 1 │ Pixel Foundation                             │
│          │ BGR→RGB · Gaussian Blur · Dynamic Resize     │
└──────────┴──────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 2 │ Video Buffering                              │
│          │ 1 FPS Sampling · Frame Storage               │
└──────────┴──────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 3 │ Adaptive Trajectory Intelligence             │
│    3A    │  YOLO26n Model Setup                         │
│    3B    │  Bootstrap Trajectory Collection (100 frames)│
│    3C    │  Smoothing · Interpolation · ID Merging      │
│    3D    │  Motion Heatmap + Direction Vector Field     │
│    3E    │  Convex Hull → Adaptive Polygon ROI          │
│    3F    │  Penetration-Based Bidirectional Counting    │
│    3G    │  Final Analytics Frame Composition           │
└──────────┴──────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 4 │ Cloud Brain Handoff                          │
│          │ Gemini 3.1 Flash Lite · Multimodal Prompt    │
│          │ Video + Heatmap + YOLO Stats → JSON Report   │
└──────────┴──────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 5 │ Radar Map Visualization                      │
│          │ Scatter Plots (viridis) · KDE Heatmaps       │
└──────────┴──────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 6 │ Download All Outputs                         │
│          │ ZIP archive → browser download               │
└──────────┴──────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Runtime** | Google Colab (T4 GPU) | Free GPU compute environment |
| **Language** | Python 3.10+ | Core programming language |
| **Vision** | OpenCV 4.9 | Frame I/O, morphology, drawing, video encoding |
| **Numerics** | NumPy, SciPy | Array ops, Gaussian filtering, vector math |
| **Detection** | Ultralytics YOLO (`yolo26n.pt`) | Real-time multi-class object detection |
| **Tracking** | ByteTrack (via Ultralytics) | Multi-object persistent ID tracking |
| **Data** | Pandas | CSV coordinate storage and loading |
| **Visualization** | Matplotlib, Seaborn | Scatter plots, KDE heatmaps, composite frames |
| **AI Reasoning** | Gemini 3.1 Flash Lite | Multimodal traffic analysis and NL reporting |
| **API Client** | `google-generativeai` SDK | Gemini API integration |
| **Supervision** | `supervision` ≥ 0.18 | Detection utilities |

---

## 🖼️ Output Showcase

<table>
  <tr>
    <td align="center">
      <img src="assets/heatmap_sample.png" width="320" alt="Motion Heatmap"/>
      <br/><sub><b>Motion Density Heatmap + Vector Field</b></sub>
    </td>
    <td align="center">
      <img src="assets/adaptive_zone_sample.png" width="320" alt="Adaptive ROI Zone"/>
      <br/><sub><b>Auto-Generated Adaptive Counting Zone</b></sub>
    </td>
    <td align="center">
      <img src="assets/final_analytics_sample.png" width="320" alt="Final Analytics"/>
      <br/><sub><b>Final Analytics Frame</b></sub>
    </td>
  </tr>
</table>

**Sample Gemini Report (`gemini_report.json`):**

```json
{
  "total_vehicles": 11,
  "dominant_flow": "east-west",
  "congestion_level": "medium",
  "anomalies_detected": false,
  "anomaly_description": null,
  "straight": 42,
  "left_turn": 4,
  "right_turn": 4,
  "stationary": 114,
  "counting_confidence": 0.92,
  "summary": "The intersection experiences moderate activity with a clear dominant flow
               along the horizontal axis. Traffic exhibits standard patterns with consistent
               movement and no significant anomalous behavior observed."
}
```

---

## 📁 Project Structure

```
Traffic-Auditor/
│
├── 📓 Traffic_Auditor_Project.ipynb   ← Main executable notebook (6 phases)
├── 📄 README.md                       ← This file
├── 📋 requirements.txt                ← Python dependencies
│
├── 📂 assets/                         ← Demo images for README
│   ├── demo_frame1.png
│   ├── demo_frame2.png
│   ├── heatmap_sample.png
│   ├── adaptive_zone_sample.png
│   └── final_analytics_sample.png
│
└── 📂 outputs/                        ← Auto-generated on run
    ├── coordinates_video1.csv         ← Per-video flat coordinate files
    ├── scatter_plot_video1.png        ← Spatial scatter plot
    ├── heatmap_video1.png             ← KDE density heatmap
    │
    └── 📂 video1/                     ← Per-video detailed outputs
        ├── tracked_output.mp4         ← Annotated tracking video
        ├── trajectory_output.mp4      ← Vehicle trail video
        ├── gemini_input.mp4           ← Compressed version for Gemini
        ├── gemini_report.json         ← AI analysis report
        ├── heatmap.png                ← Motion heatmap + vector field
        ├── adaptive_zone.png          ← Auto-generated ROI visualization
        ├── final_analytics.png        ← Composite analytics frame
        ├── coordinates.csv            ← frame, id, class, x, y
        └── trajectories.json          ← Per-vehicle path data
    │
    ├── 📂 video2/ … 📂 video7/        ← Same structure for all 7 videos
```

---

## 🚀 Quickstart — Google Colab

### Prerequisites
- A Google account with access to [Google Colab](https://colab.research.google.com)
- A [Gemini API Key](https://aistudio.google.com/app/apikey) (free tier available)
- Your traffic video files named `video1.mp4` through `video7.mp4`

### Step-by-Step Setup

**1. Open the Notebook**
```
Upload Traffic_Auditor_Project.ipynb to Google Colab
```

**2. Set Runtime to GPU**
```
Runtime → Change runtime type → T4 GPU → Save
```

**3. Upload Your Videos**

Upload `video1.mp4` through `video7.mp4` directly to the Colab file browser (the folder icon on the left sidebar). They should appear at the root `/content/` level.

**4. Configure Your Gemini API Key**

> ⚠️ **Never paste your API key directly into the notebook code.** Use Colab Secrets instead.

- Click the 🔑 **Secrets** key icon in the left sidebar
- Add a new secret named exactly:
  ```
  Gemini_API_Key
  ```
- Paste your Gemini API key as the value
- Toggle **"Notebook access" → ON**

**5. Run the Pipeline**
```
Runtime → Run all   (or Ctrl+F9)
```

The pipeline will process all 7 videos sequentially. Estimated runtime on T4 GPU: **~5–15 minutes** depending on video length.

**6. Download Outputs**

The final cell automatically zips the entire `outputs/` folder and triggers a browser download as `traffic_auditor_outputs.zip`.

---

## ⚙️ Configuration Reference

Key parameters in **Phase 3A** of the notebook:

```python
# ── Detection ─────────────────────────────────────────────────────────────
TARGET_CLASSES = [2, 3, 5, 7]       # car, motorcycle, bus, truck (COCO IDs)

# ── Bootstrap ─────────────────────────────────────────────────────────────
TRAJECTORY_BOOTSTRAP_FRAMES = 100   # Frames used to learn motion heatmap / ROI

# ── Track Quality ──────────────────────────────────────────────────────────
MIN_TRAJECTORY_LEN  = 5             # Minimum detections for a valid track
MERGE_DIST_THRESHOLD = 40           # Pixels — spatial merge threshold for ID re-linking
MERGE_FRAME_GAP      = 10           # Frames — temporal merge threshold for ID re-linking

# ── ROI Generation ─────────────────────────────────────────────────────────
HEATMAP_SIGMA     = 15              # Gaussian blur sigma for heatmap smoothing
HEATMAP_THRESHOLD = 0.35            # Fraction of peak density to define active zone

# ── Penetration Counting ───────────────────────────────────────────────────
PENETRATION_MIN_FRAMES = 3          # Min frames inside polygon to count a vehicle
PENETRATION_MIN_DIST   = 10         # Min pixels traveled inside polygon to count
```

---

## 📂 Output Files Explained

| File | Format | Contents |
|------|--------|----------|
| `coordinates_videoX.csv` | CSV | `frame, id, class, x, y` — every detection, every frame |
| `trajectories.json` | JSON | `{vehicle_id: [[frame, x, y], ...]}` — full per-vehicle paths |
| `gemini_report.json` | JSON | AI-generated analytics: count, flow, congestion, anomalies, summary |
| `tracked_output.mp4` | MP4 | Video with bounding boxes, persistent IDs, live count HUD |
| `trajectory_output.mp4` | MP4 | Video with colored trajectory trails per vehicle |
| `gemini_input.mp4` | MP4 | 640×360 @ 5fps compressed clip uploaded to Gemini API |
| `heatmap.png` | PNG | Motion density heatmap (inferno) + directional vector field |
| `adaptive_zone.png` | PNG | Auto-generated counting polygon overlaid on heatmap |
| `final_analytics.png` | PNG | Composite: heatmap background + trails + stats sidebar |
| `scatter_plot_videoX.png` | PNG | Temporal scatter — position dots colored by frame number |
| `heatmap_videoX.png` | PNG | KDE density heatmap from all coordinate detections |

---

## 🧠 How the Core Algorithms Work

### 🔷 ByteTrack — Persistent Vehicle IDs

YOLO detects vehicles per-frame. ByteTrack links detections across frames into continuous tracks using **IoU (Intersection over Union)** matching. Crucially, ByteTrack also considers *low-confidence* detections as secondary candidates, preventing tracks from being dropped when a vehicle is partially occluded. Each vehicle receives a unique integer ID that persists for its entire visible lifetime.

### 🔷 Adaptive ROI — Auto-Generated Counting Zone

Instead of a fixed line or manually drawn rectangle, the counting zone is derived from the data itself:

```
Trajectory motion data
        ↓
Gaussian-blurred density heatmap
        ↓
Threshold at 35% of peak density → binary mask
        ↓
Morphological CLOSE (fill gaps) + OPEN (remove noise)
        ↓
Find external contours → filter by minimum area
        ↓
Convex Hull of all valid contours
        ↓
Douglas-Peucker polygon simplification
        ↓
Final adaptive polygon ROI ✓
```

This means the system automatically focuses on wherever vehicles actually move, regardless of camera angle, zoom, or intersection shape.

### 🔷 Penetration Counting — State Machine

Each tracked vehicle runs through a two-state machine (`outside` / `inside`). A vehicle is only counted when it **exits** the ROI polygon after having satisfied **both** minimum criteria:
- Spent ≥ N frames inside the polygon
- Traveled ≥ D pixels while inside

This prevents counting parked vehicles at the ROI edge, detection jitter, and re-entries from inflating the count. A Python `set` stores counted IDs, guaranteeing each vehicle is counted exactly once.

### 🔷 Trajectory Classification — Cross Product Heuristic

```
Split trajectory into two halves → compute heading vectors v1, v2
Cross product: sin_angle = (v1 × v2) / (|v1| × |v2|)

|sin_angle| < 0.25  →  straight
sin_angle   > 0.25  →  left_turn
sin_angle   < -0.25 →  right_turn
total_dist  < 15px  →  stationary
```

### 🔷 Gemini — Hybrid Multimodal Reasoning

YOLO provides precision (exact counts, coordinates). Gemini provides understanding (context, anomalies, natural language). The prompt sends:
1. **Compressed video** (640×360 @ 5fps) — for visual verification
2. **Motion heatmap image** — for density context
3. **Structured YOLO stats** (JSON) — as ground-truth anchor

Gemini is instructed to return **only valid JSON** — no markdown, no prose outside the schema — making the output directly machine-parseable.

---

## 🔮 Future Roadmap

- [ ] **Real-time edge deployment** — ONNX export for NVIDIA Jetson / Raspberry Pi
- [ ] **Multi-camera spatial fusion** — stitch overlapping camera feeds into a unified map
- [ ] **Speed estimation** — compute vehicle speed from trajectory + camera calibration metadata
- [ ] **Incident detection** — fine-tuned classifier for accidents, wrong-way driving, jaywalking
- [ ] **Dashboard UI** — Streamlit/Gradio frontend for non-technical operators
- [ ] **Dataset fine-tuning** — custom YOLO weights trained on top-down intersection imagery
- [ ] **Time-series analytics** — hourly/daily traffic pattern aggregation across sessions

---

## 📦 Installation (Local)

> ℹ️ The notebook is optimized for **Google Colab**. For local use, ensure you have a CUDA-capable GPU.

```bash
# Clone the repository
git clone https://github.com/your-username/traffic-auditor.git
cd traffic-auditor

# Install dependencies
pip install -r requirements.txt
```

**`requirements.txt`:**
```
opencv-python-headless==4.9.0.80
numpy>=1.24.3
pandas>=2.0.3
matplotlib>=3.7.1
seaborn>=0.12.2
ultralytics>=8.1.0
google-generativeai>=0.4.0
supervision>=0.18.0
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ using YOLO · ByteTrack · OpenCV · Gemini AI**

*If you find this project useful, please consider giving it a ⭐ on GitHub!*

</div>
# traffic-auditor-ai
