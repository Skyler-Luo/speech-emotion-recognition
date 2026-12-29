from functools import lru_cache
from pathlib import Path

import torch
import torchaudio.transforms as T

from utils.config import (
    IDX_TO_EMOTION, DEFAULT_SR, DEFAULT_MAX_LENGTH,
    DEFAULT_N_MELS, DEFAULT_N_FFT, DEFAULT_HOP_LENGTH, DEFAULT_F_MIN,
)
from utils.audio_utils import preprocess_waveform
from utils.model_utils import build_model_from_checkpoint, get_logits


DEFAULT_MODEL_PATH = 'runs/EmotionClassification/dymn20_as_weights_best.pt'


def load_model(model_path: str = DEFAULT_MODEL_PATH,
               device: str = 'cpu') -> torch.nn.Module:
    model, _ = build_model_from_checkpoint(model_path, device)
    return model


@lru_cache(maxsize=1)
def _predictor(path, device, mtime_ns, size):
    # Include the file version so replacing a checkpoint invalidates the cache.
    model = load_model(path, device)
    args = model.ser_args
    params = dict(n_fft=DEFAULT_N_FFT,
                  hop_length=args.get('hop_length', DEFAULT_HOP_LENGTH),
                  n_mels=args.get('n_mels', DEFAULT_N_MELS),
                  f_min=DEFAULT_F_MIN, f_max=DEFAULT_SR // 2)
    kind = args.get('feature_type', 'mel_spectrogram')
    if kind == 'mfcc':
        transform = T.MFCC(sample_rate=DEFAULT_SR, n_mfcc=40, melkwargs=params)
    elif kind == 'mel_spectrogram':
        transform = T.MelSpectrogram(sample_rate=DEFAULT_SR, **params)
    else:
        raise ValueError(f'不支持的特征类型: {kind}')
    return model, transform.to(device), kind, args.get('max_length', DEFAULT_MAX_LENGTH)


@torch.inference_mode()
def predict(audio: torch.Tensor, sr: int,
            model_path: str = DEFAULT_MODEL_PATH) -> str:
    """预测单条音频。输入、加载或推理失败时抛出异常。"""
    if sr <= 0 or audio.ndim not in (1, 2) or not audio.numel() or not torch.isfinite(audio).all():
        raise ValueError("无效音频或采样率")
    path = Path(model_path).resolve(strict=True)
    stat = path.stat()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model, transform, kind, length = _predictor(
        str(path), device, stat.st_mtime_ns, stat.st_size)
    wav = preprocess_waveform(audio.detach().float(), sr, max_length=length)
    feat = transform(wav.to(device))
    if kind == 'mel_spectrogram':
        feat = torch.log(feat + 1e-9)
    logits = get_logits(model(feat.unsqueeze(0)))
    if not torch.isfinite(logits).all():
        raise ValueError("模型输出包含非有限值")
    return IDX_TO_EMOTION[logits.argmax(dim=1).item()]
