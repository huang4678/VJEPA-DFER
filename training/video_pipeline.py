# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Licensed under the LICENSE file in the root of this source tree.
# Modified: training data pipeline and frozen-encoder integration.

import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
import torchvision.transforms as transforms

import src.datasets.utils.video.transforms as video_transforms
import src.datasets.utils.video.volume_transforms as volume_transforms
from src.datasets.utils.video.randerase import RandomErasing
from src.models.vjepa_encoder import vit_huge


logger = logging.getLogger(__name__)
NORMALIZE = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class SegmentEncoder(nn.Module):
    """Batch all clips/views through V-JEPA and restore [view][segment] features."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.embed_dim = model.embed_dim
        self.num_heads = model.num_heads

    def forward(self, clips, clip_indices=None):
        batch = clips[0][0].shape[0]
        views = len(clips[0])
        inputs = torch.cat([torch.cat(segment, dim=0) for segment in clips], dim=0)
        features = self.model(inputs)
        stride = batch * views
        return [[features[i * stride + j * batch:i * stride + (j + 1) * batch]
                 for i in range(len(clips))] for j in range(views)]


class VideoTransform:
    def __init__(self, crop_size=224):
        self.crop_size = crop_size
        self.normalize = torch.tensor(NORMALIZE)
        self.autoaug_transform = video_transforms.create_random_augment(
            input_size=(crop_size, crop_size),
            auto_augment="rand-m7-n4-mstd0.5-inc1", interpolation="bicubic",
        )
        self.erase_transform = RandomErasing(
            0.25, mode="pixel", max_count=1, num_splits=1, device="cpu",
        )

    def __call__(self, buffer):
        buffer = [transforms.ToPILImage()(frame) for frame in buffer]
        buffer = self.autoaug_transform(buffer)
        buffer = torch.stack([transforms.ToTensor()(image) for image in buffer])
        buffer = buffer.permute(0, 2, 3, 1)
        buffer = tensor_normalize(buffer, self.normalize[0], self.normalize[1])
        buffer = buffer.permute(3, 0, 1, 2)
        buffer = video_transforms.random_resized_crop(
            images=buffer, target_height=self.crop_size, target_width=self.crop_size,
            scale=(0.08, 1.0), ratio=(0.75, 4 / 3),
        )
        buffer = self.erase_transform(buffer.permute(1, 0, 2, 3)).permute(1, 0, 2, 3)
        return [buffer]


class EvalVideoTransform:
    def __init__(self, num_views_per_clip=3, crop_size=224):
        self.views = num_views_per_clip
        self.crop_size = crop_size
        self.resize = video_transforms.Resize(crop_size, interpolation="bilinear")
        self.to_tensor = video_transforms.Compose([
            volume_transforms.ClipToTensor(),
            video_transforms.Normalize(mean=NORMALIZE[0], std=NORMALIZE[1]),
        ])

    def __call__(self, buffer):
        buffer = np.array(self.resize(buffer))
        _, height, width, _ = buffer.shape
        spatial_step = (max(height, width) - self.crop_size) // (self.views - 1)
        views = []
        for view in range(self.views):
            start = view * spatial_step
            if height > width:
                clip = buffer[:, start:start + self.crop_size, :, :]
            else:
                clip = buffer[:, :, start:start + self.crop_size, :]
            views.append(self.to_tensor(clip))
        return views


def tensor_normalize(tensor, mean, std):
    if tensor.dtype == torch.uint8:
        tensor = tensor.float() / 255.0
    return (tensor - mean) / std


def make_dataloader(root_path, batch_size, world_size, rank, resolution=224,
                    frames_per_clip=16, frame_step=4, num_segments=8,
                    eval_duration=None, num_views_per_segment=1, training=False,
                    num_workers=12):
    from src.datasets.segment_video import SegmentVideoDataset

    if training:
        transform = VideoTransform(crop_size=resolution)
    else:
        print("Making EvalVideoTransform, multi-view", flush=True)
        transform = EvalVideoTransform(num_views_per_segment, crop_size=resolution)
    # Spatial evaluation transforms do not change the sparse temporal sampler.
    dataset = SegmentVideoDataset(
        root_path, frames_per_clip=frames_per_clip, frame_step=frame_step,
        num_clips=num_segments, transform=transform, duration=eval_duration,
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=training)
    loader = DataLoader(
        dataset, sampler=sampler, batch_size=batch_size, drop_last=False,
        pin_memory=True, num_workers=num_workers, persistent_workers=num_workers > 0,
    )
    logger.info("Segment video loader created: videos=%d, %d segments, %d spatial views",
                len(dataset), num_segments, num_views_per_segment)
    return loader


def build_encoder(device, pretrained, model_name="vit_huge", patch_size=16,
               crop_size=224, frames_per_clip=16, tubelet_size=2, use_sdpa=True,
               use_SiLU=False, tight_SiLU=False, uniform_power=True,
               checkpoint_key="target_encoder"):
    encoder = vit_huge(
        img_size=crop_size, patch_size=patch_size, num_frames=frames_per_clip,
        tubelet_size=tubelet_size, uniform_power=uniform_power, use_sdpa=use_sdpa,
        use_SiLU=use_SiLU, tight_SiLU=tight_SiLU,
    ).to(device)
    logger.info("Loading pretrained model from %s", pretrained)
    checkpoint = torch.load(pretrained, map_location="cpu", weights_only=False)
    state = checkpoint[checkpoint_key] if checkpoint_key in checkpoint else checkpoint["encoder"]
    state = {key.replace("module.", "").replace("backbone.", ""): value
             for key, value in state.items()}
    position = encoder.state_dict()["pos_embed"]
    if "pos_embed" in state and state["pos_embed"].shape != position.shape:
        # Preserve the fixed sin/cos embedding for the configured input grid.
        logger.info("Using the configured positional grid instead of pretrained pos_embed")
        state["pos_embed"] = position
    encoder.load_state_dict(state, strict=True)
    encoder.eval()
    encoder.requires_grad_(False)
    logger.info("Loaded pretrained encoder from epoch %s; all parameters frozen", checkpoint.get("epoch", "unknown"))
    return encoder
