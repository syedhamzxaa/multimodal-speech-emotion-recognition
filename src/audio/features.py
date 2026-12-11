"""Audio features for emotion recognition.

Two kinds of features:
1. log-Mel spectrogram: a picture of the sound (frequency x time) on a scale
   that matches how humans hear. Used as the input of the CNN.
2. A short vector of hand-made statistics (MFCC, pitch, energy, zero-crossing
   rate, spectral centroid). Used for the feature ablation.
"""
import librosa
import numpy as np

# order of the hand-made feature vector (kept here so plots can use the names)
HAND_FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(13)] + [f"mfcc{i}_std" for i in range(13)]
    + ["zcr_mean", "zcr_std", "rms_mean", "rms_std",
       "pitch_mean", "pitch_std", "centroid_mean", "centroid_std"]
)


def load_wav(path, sample_rate=16000, max_seconds=6):
    """Load a wav as mono float32 at the target rate, cut to max_seconds."""
    y, _ = librosa.load(path, sr=sample_rate, mono=True, duration=max_seconds)
    return y.astype(np.float32)


def pad_or_cut(y, length):
    """Make the signal exactly `length` samples (zero padding at the end)."""
    if len(y) >= length:
        return y[:length]
    return np.pad(y, (0, length - len(y)))


def log_mel(y, sample_rate=16000, max_seconds=6, n_mels=64, n_fft=1024, hop_length=256):
    """Log-Mel spectrogram with fixed size (n_mels, n_frames).

    Steps: split the signal into short overlapping windows, take the FFT of
    each window, group frequencies into n_mels bands, then take the log
    (loudness is perceived roughly logarithmically).
    """
    y = pad_or_cut(y, int(sample_rate * max_seconds))
    mel = librosa.feature.melspectrogram(
        y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=1.0, top_db=80.0).astype(np.float32)


def hand_features(y, sample_rate=16000, n_fft=1024, hop_length=256):
    """Mean/std statistics of MFCC, ZCR, energy, pitch and spectral centroid."""
    if len(y) < n_fft:                      # very short clip: pad so STFT works
        y = np.pad(y, (0, n_fft - len(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13,
                                n_fft=n_fft, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)
    pitch = librosa.yin(y, fmin=65, fmax=400, sr=sample_rate,
                        frame_length=2048, hop_length=hop_length)
    parts = [mfcc.mean(1), mfcc.std(1)]
    for track in (zcr, rms, pitch, centroid):
        track = np.asarray(track).ravel()
        parts.append(np.array([track.mean(), track.std()]))
    return np.concatenate(parts).astype(np.float32)
