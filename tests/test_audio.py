import numpy as np
import soundfile as sf
import torch

from src.audio.features import (HAND_FEATURE_NAMES, hand_features, load_wav,
                                log_mel, pad_or_cut)
from src.models.audio_cnn import AudioCNN

SR = 16000


def tone(freq, seconds=1.0):
    t = np.arange(int(SR * seconds)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_pad_or_cut():
    assert len(pad_or_cut(np.ones(10), 25)) == 25
    assert len(pad_or_cut(np.ones(100), 25)) == 25


def test_load_wav_cuts_long_files(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, tone(300, seconds=8), SR)
    y = load_wav(path, SR, max_seconds=6)
    assert len(y) == 6 * SR


def test_log_mel_shape_is_fixed_for_any_length():
    short = log_mel(tone(440, 0.5))
    long = log_mel(tone(440, 5.0))
    assert short.shape == long.shape == (64, 376)


def test_log_mel_peak_moves_with_pitch():
    low = log_mel(tone(200)).mean(axis=1).argmax()
    high = log_mel(tone(3000)).mean(axis=1).argmax()
    assert high > low


def test_hand_features_length_and_pitch():
    feats = hand_features(tone(220, 1.0))
    assert feats.shape == (len(HAND_FEATURE_NAMES),)
    pitch_mean = feats[HAND_FEATURE_NAMES.index("pitch_mean")]
    assert abs(pitch_mean - 220) < 15          # yin should find the 220 Hz tone
    assert np.isfinite(feats).all()


def test_hand_features_works_on_tiny_clip():
    assert np.isfinite(hand_features(tone(440, 0.05))).all()


def test_audio_cnn_output_shapes():
    model = AudioCNN(n_classes=7, emb_dim=128)
    mel = torch.randn(4, 64, 376)
    assert model(mel).shape == (4, 7)
    assert model.embed(mel).shape == (4, 128)


def test_audio_cnn_can_overfit_tiny_batch():
    """If the model and loss are wired correctly it can memorise 8 examples."""
    torch.manual_seed(0)
    model = AudioCNN(n_classes=3)
    x = torch.randn(8, 64, 376)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = None
    for _ in range(40):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first * 0.3


def test_padding_does_not_change_embedding():
    """Same speech, different amount of zero-padding -> same embedding (eval mode)."""
    from src.audio.features import log_mel
    model = AudioCNN().eval()
    y = tone(300, 1.0) * np.hanning(SR)           # 1 s of 'speech', fades in and out
    a = torch.tensor(log_mel(y, max_seconds=2))   # lots of padding
    b = torch.tensor(log_mel(y, max_seconds=6))   # even more padding
    # make the frame counts comparable: crop b to a's frames after masking test
    from src.models.audio_cnn import valid_frame_mask
    assert valid_frame_mask(b[None]).sum() < b.shape[1]      # padding was detected
    ea = model.embed(torch.nn.functional.pad(a, (0, 376 - a.shape[1]), value=float(a.min()))[None])
    eb = model.embed(b[None])
    assert torch.allclose(ea, eb, atol=1e-3)


def test_specaug_only_in_training():
    from src.models.audio_cnn import spec_augment
    x = torch.ones(4, 64, 376)
    assert (spec_augment(x) == 0).any()
    model = AudioCNN().eval()
    assert torch.equal(model.embed(x), model.embed(x))      # eval is deterministic
