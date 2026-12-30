"""
PulseGuard - Audio Deepfake Vocoder Classifier (Mel-Spectrogram CNN)
Designed for ASVspoof / Fake-or-Real public datasets on FREE T4 GPU.
Exports lightweight ONNX model for browser inference.
"""

import torch
import torch.nn as nn
import torchaudio


class AudioSpoofCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def export_onnx_template(out_path="pulseguard_audio.onnx"):
    model = AudioSpoofCNN().eval()
    # Dummy 64-bin Mel-spectrogram over 128 time frames
    dummy = torch.randn(1, 1, 64, 128)
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["mel_spec"],
        output_names=["logits"],
        dynamic_axes={"mel_spec": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported template audio ONNX model to {out_path}")


if __name__ == "__main__":
    export_onnx_template()
