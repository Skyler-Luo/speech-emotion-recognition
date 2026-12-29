import os
from collections import Counter
from typing import Dict, List, Literal, Optional, Tuple, Union, Callable
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing

import numpy as np
import torch
import torchaudio.transforms as T
from torch.utils.data import Dataset
from tqdm import tqdm

from utils.audio_utils import read_waveform, pad_or_trim, normalize_waveform
from utils.config import (
    EMOTION_LABEL_MAP,
    DEFAULT_SR, DEFAULT_MAX_LENGTH,
    DEFAULT_N_MELS, DEFAULT_N_FFT, DEFAULT_HOP_LENGTH, DEFAULT_F_MIN,
    SSL_SR,
)


def collect_wav_files(root_dir: str) -> Tuple[List[str], List[int], List[str]]:
    """扫描 root_dir/{emotion}/*.wav，返回 (file_list, labels, emotion_list)。

    跳过不在 EMOTION_LABEL_MAP 中的子目录，不抛异常。
    """
    file_list, labels, emotion_list = [], [], []
    for emotion, idx in EMOTION_LABEL_MAP.items():
        emotion_dir = os.path.join(root_dir, emotion)
        if not os.path.isdir(emotion_dir):
            continue
        for fname in sorted(os.listdir(emotion_dir)):
            if fname.lower().endswith('.wav'):
                file_list.append(os.path.join(emotion_dir, fname))
                labels.append(idx)
                emotion_list.append(emotion)
    return file_list, labels, emotion_list


class EmotionDataset(Dataset):
    """统一的语音情感识别数据集，支持多种输出格式。
    
    支持三种模式：
    1. 'spectrogram': 返回频谱图特征（mel/mfcc），用于 CNN 模型
    2. 'cnn_bilstm': 返回 MFCC+谱特征序列，用于 CNN-BiLSTM 模型
    3. 'waveform': 返回原始波形，用于 SSL 模型（HuBERT/Wav2Vec2）
    
    Args:
        dataset_dir: 数据集根目录
        mode: 输出模式 'spectrogram' | 'cnn_bilstm' | 'waveform'
        target_sr: 目标采样率
        max_length: 最大采样点数
        normalize: 是否对波形归一化
        random_offset: 过长时随机起点截取（训练集用 True）
        preload: 是否将所有数据预加载到CPU内存中
        cache_features: 是否缓存已计算的特征（按需模式优化）
        show_progress: 是否显示预加载进度条
        
        # Spectrogram 模式参数
        feature_type: 特征类型 'mel_spectrogram' | 'mfcc' | 'multi'
        n_mels: 梅尔频带数
        n_fft: FFT 窗口大小
        hop_length: 帧移
        n_mfcc: MFCC 系数数量
        augmenter: 数据增强器
        return_waveform: 是否返回波形而非特征
        
        # CNN-BiLSTM 模式参数
        win_length: 窗口长度
        max_frames: 特征时间帧数
    """

    def __init__(self,
                 dataset_dir: str,
                 mode: Literal['spectrogram', 'cnn_bilstm', 'waveform'] = 'spectrogram',
                 target_sr: int = DEFAULT_SR,
                 max_length: int = DEFAULT_MAX_LENGTH,
                 normalize: bool = True,
                 random_offset: bool = False,
                 preload: bool = False,
                 cache_features: bool = True,  # 按需模式下启用特征缓存
                 show_progress: bool = True,
                 num_workers: int = 0,  # 预加载时使用的进程数，0表示自动检测
                 # Spectrogram 模式参数
                 feature_type: Literal['mel_spectrogram', 'mfcc', 'multi'] = 'mel_spectrogram',
                 n_mels: int = DEFAULT_N_MELS,
                 n_fft: int = DEFAULT_N_FFT,
                 hop_length: int = DEFAULT_HOP_LENGTH,
                 n_mfcc: int = 40,
                 augmenter=None,
                 return_waveform: bool = False,
                 # CNN-BiLSTM 模式参数
                 win_length: int = 2048,
                 max_frames: int = 300,
                 pad_waveform: bool = True,
                 preload_timeout: float = 30.0):

        self.pad_waveform = pad_waveform
        self.preload_timeout = preload_timeout
        self.dataset_dir = dataset_dir
        self.mode = mode
        self.target_sr = target_sr
        self.max_length = max_length
        self.normalize = normalize
        self.random_offset = random_offset
        self.preload = preload
        self.cache_features = cache_features and not preload  # 只在按需模式下缓存
        # 使用线程池数量：I/O密集型任务，线程更合适
        self.num_workers = num_workers if num_workers > 0 else min(8, (multiprocessing.cpu_count() or 1) + 4)
        self._feature_cache: Dict[int, Union[torch.Tensor, Dict[str, torch.Tensor]]] = {}  # 特征缓存

        # Spectrogram 模式
        self.feature_type = feature_type
        self.return_waveform = return_waveform
        self.augmenter = augmenter
        
        # CNN-BiLSTM 模式
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = min(win_length, n_fft)
        self.max_frames = max_frames

        # 初始化特征提取器
        if mode == 'spectrogram':
            self.mel_transform = T.MelSpectrogram(
                sample_rate=target_sr, n_fft=n_fft, hop_length=hop_length,
                n_mels=n_mels, f_min=DEFAULT_F_MIN, f_max=target_sr // 2,
            )
            self.mfcc_transform = T.MFCC(
                sample_rate=target_sr, n_mfcc=n_mfcc,
                melkwargs={
                    'n_fft': n_fft, 'hop_length': hop_length,
                    'n_mels': n_mels, 'f_min': DEFAULT_F_MIN, 'f_max': target_sr // 2,
                },
            )
        elif mode == 'cnn_bilstm':
            self.mfcc_transform = T.MFCC(
                sample_rate=target_sr,
                n_mfcc=n_mfcc,
                melkwargs={'n_fft': n_fft, 'hop_length': hop_length},
            )

        # 扫描文件
        self.file_list, labels, self.emotion_list = collect_wav_files(dataset_dir)
        if not self.file_list:
            raise FileNotFoundError(f"在 {dataset_dir} 下未找到任何 WAV 文件")

        self.labels = np.array(labels)
        self._print_stats()
        
        # 预加载数据
        self.preloaded_data = None
        self.failed_indices = []
        if self.preload:
            self._preload_all_data(show_progress)

    def _print_stats(self):
        counts = Counter(self.emotion_list)
        if self.preload:
            mode_str = "预加载模式"
        else:
            cache_str = "+特征缓存" if self.cache_features else ""
            mode_str = f"按需加载模式{cache_str}"
        print(f"[EmotionDataset] {len(self.file_list)} 个文件 | "
              f"模式: {self.mode} | {mode_str} | 目录: {self.dataset_dir}")
        for emotion, n in sorted(counts.items()):
            print(f"  {emotion}: {n}")
    
    def _preload_all_data(self, show_progress: bool):
        """Cache uncropped audio. Limit outstanding reads and fail on timeout."""
        import time
        self.preloaded_data = [None] * len(self)
        pool = ThreadPoolExecutor(max_workers=self.num_workers)
        pending = {}
        remaining = iter(range(len(self)))

        def submit():
            idx = next(remaining, None)
            if idx is not None:
                future = pool.submit(read_waveform, self.file_list[idx], self.target_sr)
                pending[future] = (idx, time.monotonic() + self.preload_timeout)

        try:
            for _ in range(min(len(self), self.num_workers)):
                submit()
            with tqdm(total=len(self), desc="加载数据", disable=not show_progress) as bar:
                while pending:
                    idx, deadline = min(pending.values(), key=lambda item: item[1])
                    done, _ = wait(pending, timeout=max(0, deadline - time.monotonic()),
                                   return_when=FIRST_COMPLETED)
                    if not done:
                        raise TimeoutError(f"音频加载超时: {self.file_list[idx]}")
                    for future in done:
                        i, _ = pending.pop(future)
                        audio = future.result()
                        if not self.random_offset and audio.size(-1) > self.max_length:
                            audio = pad_or_trim(audio, self.max_length).clone()
                        self.preloaded_data[i] = audio
                        bar.update()
                        submit()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def __len__(self) -> int:
        return len(self.file_list)

    def get_labels(self) -> np.ndarray:
        return self.labels
    
    def get_failed_files(self) -> List[str]:
        """返回加载失败的文件路径列表。"""
        return [self.file_list[idx] for idx in self.failed_indices]

    def _load_waveform(self, idx: int) -> Tuple[torch.Tensor, int]:
        wav = (self.preloaded_data[idx] if self.preload
               else read_waveform(self.file_list[idx], self.target_sr))
        length = self.max_length
        if self.mode == 'waveform' and not self.pad_waveform:
            length = min(length, wav.size(-1))
        wav = pad_or_trim(wav, length, random_offset=self.random_offset)
        if self.normalize:
            wav = normalize_waveform(wav)
        elif self.preload:
            wav = wav.clone()
        return wav, int(self.labels[idx])

    def extract_features(self, waveform: torch.Tensor
                         ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """波形 → 频谱图特征（spectrogram 模式）。支持单条波形与批量波形特征提取。"""
        device = waveform.device
        if hasattr(self, '_current_device') and self._current_device == device:
            pass
        else:
            self.mel_transform = self.mel_transform.to(device)
            self.mfcc_transform = self.mfcc_transform.to(device)
            self._current_device = device

        if self.feature_type == 'mfcc':
            return self.mfcc_transform(waveform)

        if self.feature_type == 'multi':
            return {
                'mel_spectrogram': torch.log(self.mel_transform(waveform) + 1e-9),
                'mfcc': self.mfcc_transform(waveform),
            }

        return torch.log(self.mel_transform(waveform) + 1e-9)

    def extract_features_batch(self, waveforms: torch.Tensor) -> torch.Tensor:
        """批量特征提取（spectrogram 模式）"""
        return self.extract_features(waveforms)
    
    @staticmethod
    def _clone_features(features):
        if isinstance(features, dict):
            return {k: v.clone() for k, v in features.items()}
        return features.clone()

    def __getitem__(self, idx: int):
        cache = (self.cache_features and not self.random_offset and
                 self.augmenter is None and not self.return_waveform)
        if cache and idx in self._feature_cache:
            return self._clone_features(self._feature_cache[idx]), int(self.labels[idx])

        waveform, label = self._load_waveform(idx)
        if self.mode == 'waveform' or self.return_waveform:
            return waveform, label
        if self.mode == 'cnn_bilstm':
            from models.cnn_bilstm import extract_baseline_feature
            features = extract_baseline_feature(
                waveform, sample_rate=self.target_sr, n_mfcc=self.n_mfcc,
                n_fft=self.n_fft, hop_length=self.hop_length,
                win_length=self.win_length, max_len=self.max_frames,
                mfcc_transform=self.mfcc_transform)
        else:
            if self.augmenter is not None:
                waveform = self.augmenter.apply_wave_augmentations(waveform)
                waveform = pad_or_trim(waveform, self.max_length)
            features = self.extract_features(waveform)
        if cache:
            self._feature_cache[idx] = self._clone_features(features)
        return features, label
