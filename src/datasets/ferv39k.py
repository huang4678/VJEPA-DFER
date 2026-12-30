"""Official FERV39k splits and four fixed clips per video, read in-place from ZIP."""

from collections import defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.io import ImageReadMode, decode_jpeg
from torchvision.transforms import RandomHorizontalFlip, Resize


logger = logging.getLogger(__name__)
EMOTIONS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
PREFIX = "2_ClipsforFaceCrop/"


@dataclass(frozen=True)
class Video:
    video_id: str
    label: int
    frames: tuple


def sample_indices(length, segments=4, clip_len=16):
    span = max(length - clip_len, 0)
    starts = [round((i / (segments - 1)) * span) for i in range(segments)]
    return [[min(start + j, length - 1) for j in range(clip_len)] for start in starts]


def _setup_files(path):
    path = Path(path)
    if not path.exists() and path.with_suffix(".zip").is_file():
        path = path.with_suffix(".zip")
    files = {}

    def add(name, read):
        parts = PurePosixPath(name).parts
        if len(parts) < 2 or "__MACOSX" in parts:
            return
        folder, filename = parts[-2:]
        if folder != "All_scenes" or filename not in ("train_All.csv", "test_All.csv"):
            return
        key = f"{folder}/{filename}"
        if key in files:
            raise ValueError(f"Duplicate setup file: {key}")
        files[key] = read().decode("utf-8-sig").splitlines()

    if path.is_dir():
        for file in path.rglob("*.csv"):
            add(file.as_posix(), file.read_bytes)
    else:
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.filename.endswith(".csv"):
                    add(entry.filename, lambda: archive.read(entry))
    return files


def _read_rows(files, key, labels):
    rows = {}
    for line_no, line in enumerate(files[key], 1):
        if not line.strip():
            continue
        columns = line.strip().rsplit(maxsplit=1)
        if len(columns) != 2 or columns[1] not in labels:
            raise ValueError(f"{key}:{line_no}: invalid path/label {line!r}")
        video_id, emotion = columns
        if video_id in rows:
            raise ValueError(f"{key}:{line_no}: duplicate video {video_id}")
        rows[video_id] = labels[emotion]
    return rows


def _frame_index(path, expected):
    index = defaultdict(dict)
    total = 0
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            name = entry.filename
            if not name.lower().endswith(".jpg") or name.startswith("__MACOSX/"):
                continue
            if not name.startswith(PREFIX) or entry.compress_type != ZIP_DEFLATED:
                raise ValueError(f"Unexpected ZIP member: {name}")
            video_id, _, filename = name[len(PREFIX):].rpartition("/")
            stem = filename[:-4]
            if not stem.isdigit() or video_id not in expected:
                raise ValueError(f"Invalid frame or unknown video: {name}")
            frames = index[video_id]
            number = int(stem)
            if number in frames:
                raise ValueError(f"Repeated frame: {name}")
            frames[number] = sys.intern(filename)
            total += 1
    missing = expected - index.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} videos in ZIP, example: {next(iter(missing))}")
    if total != 1_090_633:
        raise ValueError(f"Expected 1090633 JPEGs, found {total}")
    result = {}
    for video_id, frames in index.items():
        if not 8 <= len(frames) <= 47 or min(frames) != 0:
            raise ValueError(f"Invalid frame count or start index: {video_id}")
        result[video_id] = tuple(frames[i] for i in sorted(frames))
    return result


def read_splits(data):
    labels = data["labels"]
    if labels != {name: i for i, name in enumerate(EMOTIONS)} or data["num_classes"] != len(EMOTIONS):
        raise ValueError("FERV39k requires the official seven-class mapping")
    files = _setup_files(data["setups"])
    train = _read_rows(files, "All_scenes/train_All.csv", labels)
    test = _read_rows(files, "All_scenes/test_All.csv", labels)
    if (len(train), len(test)) != (31088, 7847) or train.keys() & test.keys():
        raise ValueError(f"Expected disjoint official splits, got train={len(train)}, test={len(test)}")
    logger.info("Checking all frame paths in %s", data["image_zip"])
    frames = _frame_index(data["image_zip"], train.keys() | test.keys())
    train_rows = [Video(k, v, frames[k]) for k, v in train.items()]
    # Dict insertion order is the original test_All.csv order.
    test_rows = [Video(k, v, frames[k]) for k, v in test.items()]
    logger.info("Verified %d train + %d test videos, %d frames",
                len(train_rows), len(test_rows), sum(map(len, frames.values())))
    return train_rows, test_rows


class FERV39k(Dataset):
    def __init__(self, videos, data, resolution):
        self.videos = videos
        self.path = data["image_zip"]
        self.archive = None
        self.segments = data["num_segments"]
        self.clip_len = data["frames_per_clip"]
        self.size = (resolution, resolution)
        self.resize = Resize(self.size)
        self.flip = RandomHorizontalFlip(p=data["flip_probability"])

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, key):
        index, flip_seed = key
        if self.archive is None:
            self.archive = ZipFile(self.path)
        video = self.videos[index]
        indices = sample_indices(len(video.frames), self.segments, self.clip_len)
        unique = sorted({i for clip in indices for i in clip})
        positions = {n: i for i, n in enumerate(unique)}
        decoded = []
        for i in unique:
            path = f"{PREFIX}{video.video_id}/{video.frames[i]}"
            buf = torch.frombuffer(bytearray(self.archive.read(path)), dtype=torch.uint8)
            frame = decode_jpeg(buf, mode=ImageReadMode.RGB)
            if frame.shape[-2:] != self.size:
                frame = self.resize(frame)
            decoded.append(frame)
        frames = torch.stack(decoded)
        if flip_seed is not None:
            # One draw per video, independent of persistent-worker assignment or restart.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(flip_seed)
                frames = self.flip(frames)
        # Keep uint8 until the GPU transfer; the collated layout is [segment][view].
        clips = [[frames[[positions[n] for n in clip]].transpose(0, 1)] for clip in indices]
        return clips, video.label


class PhaseSampler(Sampler):
    """Select the next phase in the parent process without rebuilding ZIP workers."""

    def __init__(self, seed):
        self.seed = seed
        self.keys = []

    def train(self, size, epoch):
        rng = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.randperm(size, generator=rng).tolist()
        seeds = torch.randint(2**63 - 1, (len(order),), generator=rng).tolist()
        self.keys = list(zip(order, seeds))

    def evaluate(self, offset, indices):
        self.keys = [(offset + i, None) for i in indices]

    def __iter__(self):
        return iter(self.keys)

    def __len__(self):
        return len(self.keys)


def make_loader(config, train, test):
    data, opt = config["data"], config["optimization"]
    if (data["num_segments"], data["frames_per_clip"], data["frame_step"],
            data["num_views_per_segment"]) != (4, 16, 1, 1):
        raise ValueError("Expected 4 ordered 16-frame segments, frame_step=1 and one view")
    workers = data["num_workers"]
    dataset = FERV39k(train + test, data, opt["resolution"])
    return DataLoader(
        dataset, sampler=PhaseSampler(config["seed"]), batch_size=opt["batch_size"],
        num_workers=workers, pin_memory=data["pin_memory"], drop_last=False,
        persistent_workers=workers > 0 and data["persistent_workers"],
        generator=torch.Generator().manual_seed(config["seed"]),
        **({"prefetch_factor": 1} if workers else {}),
    )
