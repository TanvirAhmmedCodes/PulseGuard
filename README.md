# PulseGuard - Real-Time Multi-Modal Deepfake Firewall

[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Edge AI](https://img.shields.io/badge/Inference-100%25%20Client--Side-emerald.svg)](#architecture)
[![Cost](https://img.shields.io/badge/Cost-Zero%20Server%20Cost-blue.svg)](#deployment)

PulseGuard is a zero-cost, privacy-first, browser-native deepfake detection firewall designed for real-time video and audio stream verification. All signal processing runs locally in the user's browser with zero backend API calls.

## Key Features

- **POS rPPG Pulse Extraction (`js/dsp.js`)** - Uses Plane-Orthogonal-to-Skin (POS) projection over forehead and cheek ROIs to extract subtle blood-volume pulse variations from RGB pixels.
- **Radix-2 FFT Heart-Rate Analysis (`js/dsp.js`)** - Computes real-time power spectra over a 128-sample sliding window to estimate BPM (45-165 BPM band) and physiological SNR (dB).
- **Spatial Texture Forensics (`js/dsp.js`)** - Measures 2D Laplacian variance across facial skin regions to detect GAN and diffusion over-smoothing or blending boundaries.
- **Audio Vocoder Forensics (`js/app.js`)** - Uses Web Audio API FFT to monitor high-frequency energy cutoff ratios typical of neural voice-cloning vocoders.
- **Multi-Modal Fusion & Reporting (`js/app.js`)** - Combines rPPG (45%), spatial texture (30%), and audio spectral (25%) signals into a live Authenticity Verdict with one-click JSON forensics report export.
- **Free-GPU Training Pipeline (`python/`)** - Includes PyTorch scripts to train lightweight `MobileNetV3` visual and Mel-spectrogram CNN audio models on Kaggle or Google Colab free T4 GPUs and export them to `.onnx` for `ONNX Runtime Web`.

## Architecture

```text
PulseGuard/
├── index.html                  # Main responsive dashboard UI
├── css/
│   └── styles.css              # Glassmorphism dark theme & animations
├── js/
│   ├── dsp.js                  # POS rPPG, Radix-2 FFT & Laplacian math
│   ├── charts.js               # Real-time Chart.js waveform & spectra
│   └── app.js                  # Media lifecycle, audio FFT, UI & export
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

The browser app ships with a trained `MobileNetV3-Small` visual deepfake classifier fine-tuned on `ciplab/real-and-fake-face-detection`:

| Metric | Value | Notes |
| --- | --- | --- |
| Best Validation Accuracy | `96.51%` | Epoch 10 |
| Best F1-Score | `96.73%` | Epoch 10 |
| Best ROC-AUC | `0.9895` | Epoch 9 (`0.9893` at Epoch 10) |
| Export Format | `ONNX (opset 17)` | Client-side via `onnxruntime-web` |

## Engineering Transparency

The live browser dashboard runs real client-side signal processing (POS rPPG, Radix-2 FFT, 2D Laplacian variance, Web Audio FFT) and upgrades the visual authenticity score in `camera` and `upload` modes with `models/pulseguard_visual.onnx` via `onnxruntime-web` (falling back gracefully to Heuristic Mode if unavailable). Synthetic demo modes remain heuristic so they do not run neural face classification on cartoon test frames.

## License

MIT License - see [LICENSE](LICENSE) for details.
