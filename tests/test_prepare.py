"""Tests the data prep on a tiny fake archive (no real MELD data needed)."""
import io
import subprocess
import tarfile

import imageio_ffmpeg
import pandas as pd
import soundfile as sf

from src.data.prepare import build_metadata, clip_id, convert_split


def make_fake_clip(path):
    """1 second 440 Hz tone inside an mp4 container."""
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi",
         "-i", "sine=frequency=440:duration=1", "-c:a", "aac", str(path)],
        check=True,
    )


def make_fake_split(tmp_path):
    good = tmp_path / "dia0_utt0.mp4"
    make_fake_clip(good)
    tar_path = tmp_path / "train.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(good, arcname="train_splits/dia0_utt0.mp4")
        # a broken clip: bytes that are not a real video
        bad = tarfile.TarInfo("train_splits/dia0_utt1.mp4")
        data = b"not a video"
        bad.size = len(data)
        tar.addfile(bad, io.BytesIO(data))
    return tar_path


def test_convert_split_saves_csv_found_in_tarball(tmp_path):
    good = tmp_path / "dia0_utt0.mp4"
    make_fake_clip(good)
    tar_path = tmp_path / "train.tar.gz"
    csv_bytes = b"Utterance,Emotion\nhi,joy\n"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(good, arcname="train_splits/dia0_utt0.mp4")
        info = tarfile.TarInfo("train_sent_emo.csv")
        info.size = len(csv_bytes)
        tar.addfile(info, io.BytesIO(csv_bytes))
    convert_split(tar_path, tmp_path / "wav", tmp_path / "tmp", 16000, csv_dir=tmp_path / "csv")
    assert (tmp_path / "csv" / "train_sent_emo.csv").read_bytes() == csv_bytes


def test_clip_id():
    assert clip_id("3", "12") == "dia3_utt12"


def test_convert_split_handles_good_and_bad_clips(tmp_path):
    tar_path = make_fake_split(tmp_path)
    wav_dir = tmp_path / "wav"
    failed = convert_split(tar_path, wav_dir, tmp_path / "tmp", 16000)
    assert failed == ["dia0_utt1"]
    audio, sr = sf.read(wav_dir / "dia0_utt0.wav")
    assert sr == 16000 and audio.ndim == 1
    assert abs(len(audio) / sr - 1.0) < 0.1
    assert not list((tmp_path / "tmp").glob("*.mp4"))  # videos cleaned up


def test_build_metadata(tmp_path):
    csv = tmp_path / "x.csv"
    pd.DataFrame({
        "Utterance": ["hi", "oh no"], "Emotion": ["Joy", "fear"],
        "Dialogue_ID": [0, 0], "Utterance_ID": [0, 1],
    }).to_csv(csv, index=False)
    (tmp_path / "wav").mkdir()
    (tmp_path / "wav" / "dia0_utt0.wav").write_bytes(b"x")
    labels = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    df = build_metadata(csv, tmp_path / "wav", labels)
    assert list(df.label) == [3, 2]
    assert list(df.has_audio) == [True, False]
