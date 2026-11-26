"""Turn raw CREMA-D files into one small cache (cremad_cache.npz) that is cheap to train on a CPU.

Per clip: a log-mel spectrogram of the audio (1 x 64 x 121) and ONE middle video frame (64 x 64 RGB).
Usage:
  python preprocess_crema.py --audio_dir CREMA-D/AudioWAV --video_dir CREMA-D/VideoFlash --per_class 350
Needs: numpy, scipy, torch, opencv-python.
"""
import argparse, os, random
import numpy as np
import torch
from scipy.io import wavfile

EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
SR, N_FFT, HOP, N_MELS, SECONDS = 16000, 512, 400, 64, 3


def hz2mel(f): return 2595 * np.log10(1 + f / 700)
def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)


def mel_filterbank():
    hz = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2))
    bins = np.floor((N_FFT + 1) * hz / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for i in range(N_MELS):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        for k in range(l, c): fb[i, k] = (k - l) / max(c - l, 1)
        for k in range(c, r): fb[i, k] = (r - k) / max(r - c, 1)
    return torch.from_numpy(fb)


def audio_to_logmel(path, fb):
    sr, x = wavfile.read(path)
    x = x.astype(np.float32) / 32768.0
    if x.ndim > 1: x = x.mean(1)
    n = SR * SECONDS
    x = np.pad(x, (0, max(0, n - len(x))))[:n]
    spec = torch.stft(torch.from_numpy(x), N_FFT, HOP, window=torch.hann_window(N_FFT), return_complex=True)
    return torch.log(fb @ spec.abs() ** 2 + 1e-6).numpy()[None]  # (1, 64, 121)


def middle_frame(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 2, 0))
    ok, frame = cap.read()
    cap.release()
    if not ok: return None
    return cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2RGB)  # (64, 64, 3) uint8


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--video_ext", default=".flv")
    ap.add_argument("--per_class", type=int, default=350, help="clips per emotion (use a big number for all)")
    ap.add_argument("--out", default="cremad_cache.npz")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    stems = sorted(f[:-4] for f in os.listdir(a.audio_dir) if f.endswith(".wav"))
    by_class = {e: [] for e in EMOTIONS}
    for s in stems:
        e = s.split("_")[2]
        if e in by_class: by_class[e].append(s)
    chosen = []
    for e in EMOTIONS:
        random.shuffle(by_class[e])
        chosen += by_class[e][: a.per_class]

    fb = mel_filterbank()
    A, V, Y, S = [], [], [], []
    for i, s in enumerate(chosen):
        vp = os.path.join(a.video_dir, s + a.video_ext)
        if not os.path.exists(vp): continue
        fr = middle_frame(vp)
        if fr is None: continue
        A.append(audio_to_logmel(os.path.join(a.audio_dir, s + ".wav"), fb))
        V.append(fr); Y.append(EMOTIONS.index(s.split("_")[2])); S.append(s)
        if i % 200 == 0: print(f"{i}/{len(chosen)}")
    np.savez_compressed(a.out, audio=np.stack(A).astype(np.float32), video=np.stack(V),
                        y=np.array(Y, dtype=np.int64), stems=np.array(S))
    print("saved", a.out, "clips:", len(Y))
