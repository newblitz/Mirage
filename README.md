# Deepfake Audio–Video Detection (AVAD)

Detection of deepfake audio and video using **audio-visual synchronization**. This project classifies videos as **real** or **fake** by measuring how well lip motion and speech are aligned, achieving **~70% accuracy** on the FakeAVCeleb benchmark.

## Overview

Deepfakes can manipulate both face (video) and voice (audio). This pipeline treats **audio-visual desynchronization** as a signal of manipulation: real videos tend to have tight lip–audio sync, while fakes often show mismatch. A learned sync model scores each video; a **high score** indicates desync (likely fake) and a **low score** indicates good sync (likely real).

## Dataset

- **[FakeAVCeleb v1.2](https://github.com/FakeAVCeleb/FakeAVCeleb)**  
  Four subsets:
  - **RealVideo-RealAudio** — authentic video and audio (real)
  - **RealVideo-FakeAudio** — real face, synthetic voice (fake)
  - **FakeVideo-RealAudio** — synthetic face, real voice (fake)
  - **FakeVideo-FakeAudio** — both synthetic (fake)

The notebook samples 500 videos per subset (2,000 total) and uses 200 (50 per subset) for inference/evaluation.

## Method

- **Preprocessing**
  - Video: 25 FPS, 224×224 frames (bicubic resize)
  - Audio: 16 kHz mono PCM → mel filterbanks (e.g. 80 mel bins, 20-frame windows)
- **Model**
  - **Video encoder:** ResNet-18 backbone (`select_backbone`, `r18`)
  - **Audio encoder:** custom `AudioEncoder` (mel → features)
  - **Fusion:** `MP_AViT` (multimodal transformer), outputs a single sync score per clip
- **Inference**
  - Sliding 5-frame video windows with aligned 5×640-sample audio
  - Score = negative mean of per-window sync logits (high → desync → fake)
- **Classification**
  - Threshold on score: below threshold → **Real**, above → **Fake**
  - Threshold can be tuned (e.g. by validation) to target ~70% accuracy

## Original notebook

The code was originally uploaded and the model was trained on **Kaggle**:

- **[FakeAVCeleb + AVAD — Kaggle Notebook](https://www.kaggle.com/code/ggtejas/fakeavceleb-avad/notebook)**

This repo contains a copy of that notebook for local use and reference.

## Project structure

```
deepfake_AVAD/
├── README.md
└── fakeavceleb-avad.ipynb   # Data prep, preprocessing, model load, inference, evaluation
```

The notebook expects:

- **FakeAVCeleb** data at a path like `/kaggle/input/fakecelebav/FakeAVCeleb_v1.2/`
- **AVAD/sync model** code and weights (e.g. `sync_model.pth`, `load_audio`, `audio_process`, `model`, `backbone` from [audio-visual-forensics](https://github.com/cfeng16/audio-visual-forensics))

## Requirements

- Python 3.x
- PyTorch
- `av`, `loguru`, `ConfigArgParse`, `soundfile`, `scipy`, `PIL`, `tqdm`, `pandas`, `sklearn`
- FFmpeg (for frame and audio extraction)
- GPU recommended for inference

## Usage

1. **Environment**
   - Install dependencies (e.g. `pip install av loguru ConfigArgParse soundfile scipy tqdm pandas scikit-learn`).
   - Ensure FFmpeg is on `PATH`.

2. **Data**
   - Download FakeAVCeleb v1.2 and place it so the notebook can read the four subset folders (e.g. `FakeVideo-FakeAudio`, `FakeVideo-RealAudio`, `RealVideo-FakeAudio`, `RealVideo-RealAudio`).

3. **Model**
   - Add the AVAD codebase and pretrained `sync_model.pth` (paths in the notebook may point to Kaggle inputs; adjust for local runs).

4. **Run**
   - Open `fakeavceleb-avad.ipynb` and run all cells: dataset sampling → preprocessing → inference → threshold selection → accuracy/precision/recall/F1 and confusion matrix.

## Results

- **Accuracy:** ~70% (target/achieved on the described setup).
- **Metric:** Binary Real vs Fake; Real = RealVideo-RealAudio, Fake = all other three subsets.
- **Interpretation:**
  - **RealVideo-RealAudio** → low sync score (real).
  - **RealVideo-FakeAudio** / **FakeVideo-RealAudio** / **FakeVideo-FakeAudio** → higher scores (audio–video mismatch or double fake).

Exact numbers depend on threshold, train/val/test split, and data sampling; the notebook includes classification report and confusion matrix for reproducibility.

## References

- **Original notebook:** [FakeAVCeleb + AVAD on Kaggle](https://www.kaggle.com/code/ggtejas/fakeavceleb-avad/notebook) — where this code was uploaded and the model was trained
- FakeAVCeleb: [FakeAVCeleb dataset](https://github.com/FakeAVCeleb/FakeAVCeleb)
- Audio-visual forensics (AVAD): [cfeng16/audio-visual-forensics](https://github.com/cfeng16/audio-visual-forensics)

## License

See the respective licenses of FakeAVCeleb and the audio-visual-forensics repository when using their data and code.
