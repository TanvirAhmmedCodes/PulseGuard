# PulseGuard - Real-Time Multi-Modal Deepfake Firewall

[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Edge AI](https://img.shields.io/badge/Inference-100%25%20Client--Side-emerald.svg)](#architecture)
[![Cost](https://img.shields.io/badge/Cost-Zero%20Server%20Cost-blue.svg)](#deployment)

PulseGuard is a zero-cost, privacy-first, browser-native deepfake detection firewall designed for real-time video and audio stream verification. All signal processing runs locally in the user's browser with zero backend API calls.

## Key Features

- **POS rPPG Pulse Extraction (`js/dsp.js`)** - Uses Plane-Orthogonal-to-Skin (POS) projection over dynamically tracked forehead and cheek ROIs to extract subtle blood-volume pulse variations from RGB pixels.
- **Radix-2 FFT Heart-Rate Analysis (`js/dsp.js`)** - Computes real-time power spectra over a 128-sample sliding window to estimate BPM (45-165 BPM band) and physiological SNR (dB).
- **Real-Time Face Tracking & Tight Cropping (`js/app.js`)** - Uses MediaPipe Tasks Vision (`blaze_face_short_range`) with bounding-box smoothing to anchor skin ROIs and feed a tightly cropped padded face box into the visual classifier (pausing rPPG updates when no face is tracked, with static ROI fallback if unavailable).
- **Dual-ONNX Multi-Modal Inference (`models/`, `js/app.js`)** - Runs both `models/pulseguard_visual.onnx` (`MobileNetV3-Large`) and `models/pulseguard_audio.onnx` (`AudioSpoofCNN` over a rolling 64x128 normalized log-Mel spectrogram) 100% client-side via `onnxruntime-web`, with graceful fallback to heuristic DSP signals.
- **Adaptive Fusion, EMA Smoothing & Reporting (`js/app.js`)** - Applies EMA smoothing (`alpha = 0.2`) across live scores, automatically excludes and re-weights silent or audio-free videos so they are not penalized, and exports one-click JSON forensics reports including `onnxRealProb` and `onnxAudioRealProb`.
- **Free-GPU Training Pipeline (`python/`)** - Includes PyTorch scripts to train lightweight `MobileNetV3` visual and Mel-spectrogram CNN audio models on Kaggle or Google Colab free T4 GPUs and export them to `.onnx` for `ONNX Runtime Web`.

## Architecture

```text
PulseGuard/
├── index.html                  # Main responsive dashboard UI
├── css/
│   └── styles.css              # Glassmorphism dark theme & animations
├── js/
│   ├── dsp.js                  # POS rPPG, Radix-2 FFT, Laplacian & ROI anchoring
│   ├── charts.js               # Real-time Chart.js waveform & spectra
│   └── app.js                  # MediaPipe tracking, Dual-ONNX runtime, EMA & export
├── models/
│   ├── pulseguard_visual.onnx  # Trained MobileNetV3-Large visual model (16.03 MB)
│   └── pulseguard_audio.onnx   # Trained AudioSpoofCNN audio model (382.9 KB)
├── python/
│   ├── requirements.txt        # PyTorch & ONNX export dependencies
│   ├── train_visual.py         # Visual deepfake classifier -> ONNX
│   └── train_audio.py          # Audio spoof CNN template -> ONNX
├── .github/workflows/
│   └── deploy.yml              # Automated GitHub Pages deployment
├── vercel.json                 # Vercel static config with security headers
├── .gitignore
├── LICENSE                     # MIT License
└── README.md
```

## Quick Start

### 1. Run Locally (Zero Cost)
1. Clone or unzip this repository.
2. Open the folder in **VS Code**.
3. Start `index.html` with the **Live Server** extension, or run:
   ```bash
   python3 -m http.server 8000
   ```
4. Visit `http://localhost:8000` in Chrome or Edge.
5. Switch between **Demo: Authentic**, **Demo: Deepfake**, **Live Camera**, or **Upload Video**.

### 2. Train Custom Deep-Learning Models (Optional - Free GPU)
1. Upload the `python/` folder to **Kaggle** or **Google Colab** (enable free T4 GPU).
2. Prepare a public dataset (`Celeb-DF`, `FaceForensics++`, or `ASVspoof`) in `dataset/train/{real,fake}` and `dataset/val/{real,fake}`.
3. Run:
   ```bash
   pip install -r python/requirements.txt
   python python/train_visual.py
   python python/train_audio.py
   ```
4. Exported models (`pulseguard_visual.onnx`, `pulseguard_audio.onnx`) can be loaded in the browser via `onnxruntime-web`.

## Deployment

- **GitHub Pages** - Pushing to `main` automatically triggers `.github/workflows/deploy.yml`. Enable **Settings -> Pages -> Source: GitHub Actions**.
- **Vercel** - Import the repository directly; `vercel.json` is pre-configured with clean security headers.
- **Netlify** - Drag and drop the folder or connect your GitHub repository.

## Model Benchmark Results

PulseGuard ships with two trained ONNX models (opset 17) running client-side via `onnxruntime-web` (Dual-ONNX runtime):

| Modality | Model File | Architecture | Size | Dataset | Best Val Accuracy | Best F1-Score | Best ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Visual (v2) | `models/pulseguard_visual.onnx` | `MobileNetV3-Large` | `16.03 MB` | `xhlulu/140k-real-and-fake-faces` (balanced 16k train / 4k val; Random JPEG compression, Gaussian blur, ColorJitter) | `97.72%` (Epoch 8) | `97.72%` (Epoch 8) | `0.9980` (Epoch 8) |
| Audio | `models/pulseguard_audio.onnx` | `AudioSpoofCNN` | `382.9 KB` | `mohammedabdeldayem/the-fake-or-real-dataset` | `99.83%` (Epochs 9-10) | `99.83%` (Epochs 9-10) | `1.0000` (Epochs 8-10) |

The v2 visual model improves over the initial v1 baseline (`MobileNetV3-Small` on `ciplab/real-and-fake-face-detection`: `96.51%` Acc / `0.9895` AUC) by `+1.21%` accuracy and `+0.0085` ROC-AUC.

> Note: These are held-out validation metrics from their respective public datasets. Real-world cross-dataset evaluation covering unseen vocoders, video/audio compression, and ambient noise is planned as ongoing work.

## Engineering Transparency

The live browser dashboard runs real client-side signal processing (POS rPPG, Radix-2 FFT, 2D Laplacian variance, Web Audio FFT) alongside MediaPipe Face Detection (`blaze_face_short_range`), tight face cropping, EMA smoothing, silent-audio re-weighting, and Dual-ONNX (`Visual + Audio`) inference via `onnxruntime-web` in `camera` and `upload` modes (gracefully falling back to single-model or Heuristic Mode if a model cannot be loaded). Synthetic demo modes remain heuristic so they do not run neural classifiers on cartoon test frames or synthetic audio.

## License

MIT License - see [LICENSE](LICENSE) for details.
