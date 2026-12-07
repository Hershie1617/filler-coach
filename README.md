# Filler Coach

An audio deep learning speech & interview fluency coaching app that detects spoken filler words (`"um"`, `"uh"`, and other disfluencies) and awkward pauses directly from audio waveforms/spectrograms—catching disfluencies that standard speech-to-text models like Whisper automatically clean out of transcripts.

> **Status:** Active development (December 2026). Evaluation metrics and live deployment links will be added as each training milestone completes.

## Why Audio ML (Not Just Whisper Text)
Standard ASR pipelines normalize transcripts and drop hesitation markers (`"um"`, `"uh"`). `Filler Coach` compares a **Whisper-transcript baseline** against a **PyTorch CNN/GRU** sequence model trained on Mel-spectrogram clips to detect fillers directly from audio.

## Architecture & Tech Stack
- **ML / Audio Pipeline:** Python, PyTorch, Librosa (Mel-Spectrograms), OpenAI Whisper, Scikit-learn, NumPy
- **Inference API:** FastAPI (`/analyze-audio` sliding-window inference + RMS pause detection + WPM alignment)
- **Web App (MERN):** Next.js / React, Tailwind CSS (`wavesurfer.js` clickable filler/pause timeline), Node.js, Express, MongoDB

## Planned Repository Layout
```text
filler-coach/
├── ml/                 # Dataset prep, speaker-disjoint splits, Whisper baseline, CNN/GRU training & evals
├── inference-api/      # FastAPI audio analysis service
├── server/             # Express + MongoDB session history API
└── client/             # Next.js practice studio, timeline & eval dashboard
```

## Evaluation Protocol (Zero Speaker Leakage)
- **Dataset:** [PodcastFillers](https://podcastfillers.github.io/) (INTERSPEECH 2022)
- **Splits:** Strict **speaker/episode-disjoint** train/validation/test split so the model cannot memorize speaker voices.
- **Baselines & Metrics:** Whisper-transcript baseline vs. PyTorch CNN/GRU, evaluated with per-class Precision, Recall, F1 (`um`, `uh`, `other`, `speech`) and confusion-matrix error analysis.

## License & Attribution Notice
The `PodcastFillers` raw audio is Creative Commons licensed, while the filler annotations/metadata are provided by Adobe Inc. under a **Non-Commercial Research License**. This project is strictly for non-commercial educational and research purposes.
