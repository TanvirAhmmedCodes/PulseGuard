# PulseGuard - Real-Time Multi-Modal Deepfake Firewall

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-06b6d4.svg)](https://tanvirahmmedcodes.github.io/PulseGuard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Edge AI](https://img.shields.io/badge/Inference-100%25%20Client--Side-emerald.svg)](#architecture)
[![Cost](https://img.shields.io/badge/Cost-Zero%20Server%20Cost-blue.svg)](#deployment)

**Live Demo:** https://tanvirahmmedcodes.github.io/PulseGuard/

PulseGuard is a zero-cost, privacy-first, browser-native deepfake detection firewall designed for real-time video and audio stream verification. All signal processing and Dual-ONNX v2 neural inference run locally in the user's browser with zero backend API calls or cloud uploads.

## Key Features

- **Dual-ONNX v2 Multi-Modal Inference (`models/`, `js/app.js`)** - Runs `models/pulseguard_visual.onnx?v=2` (`MobileNetV3-Large`, `16.03 MB`) and `models/pulseguard_audio.onnx?v=2` (`AudioSpoofCNN`, `382.9 KB`) 100% client-side via `onnxruntime-web` with cache-busted loading, model size tooltips, and graceful heuristic fallback.
- **Live `Scan Tab` Capture (`index.html`, `js/app.js`)** - Uses `getDisplayMedia({ video: true, audio: true })` to scan live YouTube videos, Google Meet, or Zoom browser tabs in real time without downloading media files.
- **MediaPipe Face Tracking & Tight Cropping (`js/app.js`, `js/dsp.js`)** - Uses MediaPipe Tasks Vision (`blaze_face_short_range`) with bounding-box smoothing to anchor upper-forehead and cheek ROIs (avoiding eyeglass glare) and feed a padded 1:1 square face crop into the visual model, pausing rPPG updates when no face is tracked.
- **POS rPPG Pulse & Temporal Flicker Forensics (`js/dsp.js`)** - Combines Plane-Orthogonal-to-Skin (POS) cardiac pulse extraction + Radix-2 FFT SNR with frame-to-frame Laplacian texture flicker scoring (`temporalScore`) to spot Face-Swap blending artifacts.
- **Calibrated Audio Pipeline (`js/app.js`, `js/dsp.js`)** - Maps `AnalyserNode` (`fftSize=1024`) strictly to `0 - 8000 Hz`, applies `ref=np.max` relative log-Mel normalization (`clamp((melDb - maxDb + 80) / 80, 0, 1)`) matching `librosa.power_to_db`, and blends 300-7500 Hz spectral flatness with `AudioSpoofCNN`.
- **Agreement-Aware Fusion, Detection Profiles & Telemetry (`js/app.js`)** - Uses 2-stage EMA smoothing (`alpha = 0.25`), selectable **Balanced / Strict / Lenient** profiles, automatic silent-audio exclusion/re-weighting, disagreement explanations, live raw telemetry (`Vis Raw`, `Aud Raw`, `rPPG SNR`, `Flicker`), non-blocking signal-quality hints, and one-click JSON forensics report export.
- **Free-GPU Training Pipeline (`python/`)** - PyTorch scripts for training visual and audio models on Kaggle or Google Colab free T4 GPUs and exporting to ONNX (opset 17).

## Architecture

```text
PulseGuard/
├── index.html                  # Dashboard UI, Scan Tab, Profile selector & raw telemetry
├── css/
│   └── styles.css              # Glassmorphism dark theme & animations
├── js/
│   ├── dsp.js                  # POS rPPG, FFT, flicker, spectral flatness & ROI anchoring
│   ├── charts.js               # Real-time Chart.js waveform & spectra
│   └── app.js                  # MediaPipe tracking, Dual-ONNX v2 runtime, fusion & export
├── models/
│   ├── pulseguard_visual.onnx  # v2 MobileNetV3-Large visual model (16.03 MB)
│   └── pulseguard_audio.onnx   # AudioSpoofCNN audio model (382.9 KB)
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

### 1. Try the Live Demo (Zero Setup)
Open https://tanvirahmmedcodes.github.io/PulseGuard/ in Chrome or Edge, then choose:
- **Demo: Authentic** / **Demo: Deepfake** for instant synthetic signal walkthroughs
- **Live Camera** for webcam + microphone analysis
- **Scan Tab** to inspect a playing YouTube, Zoom, or Google Meet tab
- **Upload Video** to analyze a local video or audio file privately

### 2. Run Locally (Zero Cost)
1. Clone this repository and open it in **VS Code**.
2. Start `index.html` with **Live Server**, or run `python3 -m http.server 8000`.
3. Visit `http://localhost:8000` in Chrome or Edge.

### 3. Train Custom Models (Optional - Free GPU)
1. Upload `python/` to **Kaggle** or **Google Colab** (free T4 GPU).
2. Prepare a dataset in `dataset/train/{real,fake}` and `dataset/val/{real,fake}`.
3. Run `pip install -r python/requirements.txt`, then `python python/train_visual.py` and `python python/train_audio.py`.

## Model Benchmark Results

PulseGuard ships with two trained ONNX models (opset 17) running client-side via `onnxruntime-web` (Dual-ONNX v2 runtime):

| Modality | Model File | Architecture | Size | Dataset | Best Val Accuracy | Best F1-Score | Best ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Visual (v2) | `models/pulseguard_visual.onnx` | `MobileNetV3-Large` | `16.03 MB` | `xhlulu/140k-real-and-fake-faces` (balanced 16k train / 4k val; Random JPEG compression, Gaussian blur, ColorJitter) | `97.72%` (Epoch 8) | `97.72%` (Epoch 8) | `0.9980` (Epoch 8) |
| Audio | `models/pulseguard_audio.onnx` | `AudioSpoofCNN` | `382.9 KB` | `mohammedabdeldayem/the-fake-or-real-dataset` | `99.83%` (Epochs 9-10) | `99.83%` (Epochs 9-10) | `1.0000` (Epochs 8-10) |

The v2 visual model improves over the initial v1 baseline (`MobileNetV3-Small` on `ciplab/real-and-fake-face-detection`: `96.51%` Acc / `0.9895` AUC) by `+1.21%` accuracy and `+0.0085` ROC-AUC.

> Note: These are held-out validation metrics from their respective public datasets.

## Known Limitations & Future Work

- **Cross-dataset domain shift**: Public benchmark scores do not guarantee identical accuracy on every unseen face-swap generator, diffusion model, or video platform.
- **Heavy compression and re-encoding**: Aggressive streaming compression, low bitrate, dim lighting, motion blur, or eyeglasses can weaken both rPPG pulse SNR and spatial texture features.
- **Unseen TTS and voice vocoders**: New commercial voice-cloning models, heavy background music, or noisy microphones can shift audio Mel-spectrogram distributions; expanding training data across newer vocoders and noisy speech is planned as future work.
- **Browser audio constraints**: `Scan Tab` audio capture requires sharing a browser tab with audio enabled; when audio is absent or silent, PulseGuard excludes it and relies on Visual + rPPG signals only.

## Deployment

- **GitHub Pages** - Pushing to `main` triggers `.github/workflows/deploy.yml` automatically. Enable **Settings -> Pages -> Source: GitHub Actions**.
- **Vercel** - Import the repository directly; `vercel.json` configures clean security headers.
- **Netlify** - Drag and drop the folder or connect your GitHub repository.

## License

MIT License - see [LICENSE](LICENSE) for details.
