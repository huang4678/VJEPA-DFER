# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Licensed under the LICENSE file in the root of this source tree.
# Modified: retain only the sparse segment sampler used during training.

from pathlib import Path

from decord import VideoReader, cpu
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class SegmentVideoDataset(Dataset):
    """The same ordered segment sampler is used for training and validation."""

    def __init__(self, data_paths, frames_per_clip=16, frame_step=4, num_clips=8,
                 transform=None, duration=None):
        paths = [data_paths] if isinstance(data_paths, str) else data_paths
        self.samples, self.labels = [], []
        for path in paths:
            table = pd.read_csv(path, header=None, delimiter=" ")
            project_root = Path(__file__).resolve().parents[2]
            self.samples.extend(str((project_root / Path(sample).expanduser()).resolve())
                                for sample in table.values[:, 0])
            self.labels.extend(int(label) for label in table.values[:, 1])
        self.frames_per_clip = frames_per_clip
        self.frame_step = frame_step
        self.num_clips = num_clips
        self.transform = transform
        self.duration = duration

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = self.samples[index]
        reader = VideoReader(path, num_threads=-1, ctx=cpu(0))
        reader.seek(0)
        step = self.frame_step
        if self.duration is not None:
            step = int(self.duration * reader.get_avg_fps() / self.frames_per_clip)
        indices = self._sample_indices(len(reader), step)
        buffer = reader.get_batch(np.concatenate(indices)).asnumpy()
        clips = [buffer[i * self.frames_per_clip:(i + 1) * self.frames_per_clip]
                 for i in range(self.num_clips)]
        if self.transform is not None:
            clips = [self.transform(clip) for clip in clips]
        return clips, self.labels[index], indices

    def _sample_indices(self, num_frames, step):
        frames = self.frames_per_clip
        clip_len = int(frames * step)
        partition_len = max(num_frames // self.num_clips, 1)
        clips = []
        for segment in range(self.num_clips):
            if partition_len > clip_len:
                end = np.random.randint(clip_len, partition_len)
                start = end - clip_len
                indices = np.linspace(start, end, num=frames)
                indices = np.clip(indices, start, end - 1).astype(np.int64)
                indices += segment * partition_len
            else:
                # Pad short clips and retain overlapping temporal coverage.
                sample_len = min(clip_len, num_frames) - 1
                indices = np.linspace(0, sample_len, num=max(sample_len // step, 1))
                indices = np.concatenate((indices, np.ones(frames - len(indices)) * sample_len))
                indices = np.clip(indices, 0, max(sample_len - 1, 0)).astype(np.int64)
                clip_step = ((num_frames - clip_len) // max(self.num_clips - 1, 1)
                             if num_frames > clip_len else 0)
                indices += segment * clip_step
            clips.append(indices)
        return clips
