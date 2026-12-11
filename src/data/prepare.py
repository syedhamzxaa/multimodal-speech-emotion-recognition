"""Turn the raw MELD archive into wav files + one clean csv per split.

MELD.Raw.tar.gz contains train/dev/test tarballs full of .mp4 clips (one clip
per utterance) and csv files with the transcripts and emotion labels.
We only need the audio and the text, so every clip is converted to a 16 kHz
mono wav and the video is deleted right away to save disk space.

Usage:
    python -m src.data.prepare --archive data/raw/MELD.Raw.tar.gz
"""
import argparse
import re
import subprocess
import tarfile
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

from src.utils import load_config, resolve

CLIP_RE = re.compile(r"dia(\d+)_utt(\d+)\.mp4$")
SPLITS = ["train", "dev", "test"]


def clip_id(dialogue_id, utterance_id):
    return f"dia{int(dialogue_id)}_utt{int(utterance_id)}"


def extract_outer(archive, out_dir):
    """Unpack the outer archive (gives us train/dev/test tarballs + csvs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(out_dir, filter="data")


def video_to_wav(video_path, wav_path, sample_rate):
    """Run ffmpeg to get mono wav audio. Returns True if it worked."""
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sample_rate),
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 0


def convert_split(inner_tar, wav_dir, tmp_dir, sample_rate, csv_dir=None):
    """Stream through one split's tarball and convert each clip to wav.

    The train tarball also contains its csv file, so if csv_dir is given we
    save any *_sent_emo.csv we pass on the way.
    Returns the list of clip ids that could not be converted
    (a few MELD clips are known to be broken).
    """
    wav_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    with tarfile.open(inner_tar, "r:gz") as tar:
        for member in tar:
            if csv_dir is not None and member.isfile() and member.name.endswith("_sent_emo.csv"):
                csv_dir.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src:
                    (csv_dir / Path(member.name).name).write_bytes(src.read())
                continue
            match = CLIP_RE.search(member.name)
            # skip folders, hidden mac files (._dia...) and anything not a clip
            if not member.isfile() or not match or Path(member.name).name.startswith("."):
                continue
            cid = clip_id(*match.groups())
            wav_path = wav_dir / f"{cid}.wav"
            if wav_path.exists():  # already done, lets us resume
                continue
            video_path = tmp_dir / f"{cid}.mp4"
            with tar.extractfile(member) as src, open(video_path, "wb") as dst:
                dst.write(src.read())
            ok = video_to_wav(video_path, wav_path, sample_rate)
            video_path.unlink(missing_ok=True)
            if not ok:
                wav_path.unlink(missing_ok=True)
                failed.append(cid)
    return failed


def build_metadata(csv_path, wav_dir, labels):
    """Read the MELD csv and attach the wav path + integer label to each row."""
    df = pd.read_csv(csv_path)
    df["id"] = [clip_id(d, u) for d, u in zip(df["Dialogue_ID"], df["Utterance_ID"])]
    df["emotion"] = df["Emotion"].str.lower()
    df["label"] = df["emotion"].map({name: i for i, name in enumerate(labels)})
    df["wav_path"] = [str(wav_dir / f"{i}.wav") for i in df["id"]]
    df["has_audio"] = [Path(p).exists() for p in df["wav_path"]]
    return df.rename(columns={"Utterance": "text"})[
        ["id", "text", "emotion", "label", "wav_path", "has_audio"]
    ]


def find_one(root, pattern):
    """Find a file under root by glob pattern (archive folder names vary)."""
    hits = sorted(root.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern} under {root}")
    return hits[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="data/raw/MELD.Raw.tar.gz")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw = resolve(cfg["paths"]["raw_dir"])
    processed = resolve(cfg["paths"]["processed_dir"])
    sr = cfg["audio"]["sample_rate"]

    extracted = raw / "extracted"
    if not extracted.exists():
        print("extracting outer archive (this takes a while)...")
        extract_outer(resolve(args.archive), extracted)

    for split in SPLITS:
        inner = find_one(extracted, f"{split}.tar.gz")
        wav_dir = processed / "wav" / split
        print(f"[{split}] converting clips...")
        failed = convert_split(inner, wav_dir, processed / "tmp", sr,
                               csv_dir=processed / "csv_from_tar")
        # dev/test csv sit next to the tarballs, train csv is inside its tarball
        csv_path = find_one(extracted, f"{split}_sent_emo.csv") \
            if list(extracted.rglob(f"{split}_sent_emo.csv")) \
            else find_one(processed / "csv_from_tar", f"{split}_sent_emo.csv")
        df = build_metadata(csv_path, wav_dir, cfg["labels"])
        df.to_csv(processed / f"{split}.csv", index=False)
        print(f"[{split}] rows={len(df)} with_audio={int(df.has_audio.sum())} "
              f"failed_conversion={len(failed)}")
        if failed:
            print("  failed clips:", failed)


if __name__ == "__main__":
    main()
