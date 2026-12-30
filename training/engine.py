"""Optimize low-dimensional feature adaptation and temporal expression context."""

from collections import Counter
from contextlib import contextmanager
import copy
import csv
import gc
import json
import logging
import math
from pathlib import Path
import pprint
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils._python_dispatch import TorchDispatchMode

from src.models.downstream_adapter import DownstreamAdapter
from training.video_pipeline import SegmentEncoder, build_encoder, make_dataloader
from src.models.utils.modules import Attention, CrossAttention
from src.utils.schedulers import CosineWDSchedule, WarmupCosineLRSchedule


logger = logging.getLogger(__name__)

PCA_FIELDS = [
    "embedding_index", "label", "pred", "video_path", "clip_index",
    "clip_start", "clip_indices", "spatial_view", "temporal_segment", "fold",
    "tag", "model_version", "validation_strategy", "run_stage",
    "embedding_source", "epoch",
]
HISTORY_FIELDS = [
    "epoch", "train_WAR", "WAR", "UAR",
    "validation_scope", "num_validation_videos", "selected_as_best",
    "train_loss", "val_loss", "lr", "weight_decay", "elapsed_seconds",
]


def _distributed():
    return dist.is_available() and dist.is_initialized()


def _rank_world():
    return (dist.get_rank(), dist.get_world_size()) if _distributed() else (0, 1)


def _unwrap(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def _classifier_options(args):
    options = dict(args["head"])
    options["num_segments"] = args["data"]["num_segments"]
    return options


def _projection_lr_scale(options):
    return float(options.get("projection_lr", options["lr"])) / float(options["lr"])


class _ProjectionLRSchedule(WarmupCosineLRSchedule):
    def apply_group_rates(self):
        # Group zero is non-projection. The parent schedule sets the shared base LR.
        base_lr = self.optimizer.param_groups[0]["lr"]
        for group in self.optimizer.param_groups:
            group["lr"] = base_lr * group["lr_scale"]
        if hasattr(self, "base_lrs"):
            initial_lr = self.base_lrs[0]
            self.base_lrs = [initial_lr * group["lr_scale"] for group in self.optimizer.param_groups]
            for group, value in zip(self.optimizer.param_groups, self.base_lrs):
                group["initial_lr"] = value
        if hasattr(self, "_last_lr"):
            self._last_lr = [group["lr"] for group in self.optimizer.param_groups]

    def step(self, *args, **kwargs):
        result = super().step(*args, **kwargs)
        self.apply_group_rates()
        return result


def _init_optimizer(model, iterations_per_epoch, options, use_amp):
    projection_ids = {id(parameter) for parameter in model.input_projection.parameters()}
    projection_scale = _projection_lr_scale(options)
    buckets = {(role, excluded): [] for role in ("downstream", "projection") for excluded in (False, True)}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            role = "projection" if id(parameter) in projection_ids else "downstream"
            excluded = "bias" in name or parameter.ndim == 1
            buckets[(role, excluded)].append((name, parameter))
    groups = []
    for (role, excluded), parameters in buckets.items():
        if not parameters:
            continue
        scale = projection_scale if role == "projection" else 1.0
        group = {
            "params": [parameter for _, parameter in parameters],
            "param_names": [name for name, _ in parameters],
            "group_name": f"{role}_{'no_decay' if excluded else 'decay'}",
            "lr_role": role,
            "lr_scale": scale,
            "lr": float(options["lr"]) * scale,
            "WD_exclude": excluded,
        }
        if excluded:
            group["weight_decay"] = 0.0
        groups.append(group)
    logger.info("Using AdamW with separate projection learning-rate groups")
    optimizer = torch.optim.AdamW(groups)
    scheduler = _ProjectionLRSchedule(
        optimizer,
        warmup_steps=int(options["warmup"] * iterations_per_epoch),
        start_lr=options["start_lr"],
        ref_lr=options["lr"],
        final_lr=options["final_lr"],
        T_max=int(options["num_epochs"] * iterations_per_epoch),
    )
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=options["weight_decay"],
        final_wd=1e-6,
        T_max=int(options["num_epochs"] * iterations_per_epoch),
    )
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    return optimizer, scaler, scheduler, wd_scheduler


def _learning_rates(optimizer):
    result = {"downstream_lr": None, "projection_lr": None, "param_groups": {}}
    for group in optimizer.param_groups:
        value = float(group["lr"])
        result[f"{group['lr_role']}_lr"] = value
        result["param_groups"][group["group_name"]] = value
    return result


def _autocast(device, enabled):
    # The use_bfloat16 configuration flag enables FP16.
    return torch.cuda.amp.autocast(
        dtype=torch.float16, enabled=bool(enabled and device.type == "cuda")
    )


@contextmanager
def _preserve_rng():
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


@contextmanager
def _atomic_file(path, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    options = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
    with open(temporary, mode, **options) as handle:
        yield handle
    temporary.replace(path)


def _save_json(path, value):
    with _atomic_file(path) as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            result.update(_flatten(item, name))
        elif isinstance(item, (list, tuple)):
            result[name] = json.dumps(item, ensure_ascii=False)
        else:
            result[name] = item
    return result


def _save_summary(run_dir, summary):
    _save_json(Path(run_dir) / "summary.json", summary)
    row = _flatten(summary)
    with _atomic_file(Path(run_dir) / "summary.csv") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _parameter_summary(encoder, model):
    encoder_params = list(encoder.parameters())
    projection = list(model.input_projection.parameters())
    classifier = list(model.classifier.parameters())
    excluded = {id(p) for p in projection + classifier}
    tsa = [p for p in model.parameters() if id(p) not in excluded]
    count = lambda params: sum(p.numel() for p in params)
    total_encoder = count(encoder_params)
    encoder_trainable = count([p for p in encoder_params if p.requires_grad])
    downstream_total = count(list(model.parameters()))
    downstream_trainable = count([p for p in model.parameters() if p.requires_grad])
    total = total_encoder + downstream_total
    return {
        "vjepa_total_params": total_encoder,
        "vjepa_trainable_params": encoder_trainable,
        "projection_params": count(projection),
        "tsa_params": count(tsa),
        "classifier_params": count(classifier),
        "downstream_total_params": downstream_total,
        "downstream_trainable_params": downstream_trainable,
        "full_model_total_params": total,
        "full_model_trainable_params": downstream_trainable,
        "trainable_ratio": downstream_trainable / total,
        "trainable_ratio_percent": downstream_trainable / total * 100.0,
        "partition_note": "Temporal context excludes input_projection and the expression readout",
    }


class _ForwardCost(TorchDispatchMode):
    """Count executed ATen matrix operations, including fused SDPA kernels.

    MAC-derived FLOPs are exact for dense matrix/conv operations. Non-MAC
    elementwise costs are reported separately with explicit approximations.
    Unknown operations invalidate the report rather than silently adding zero.
    """

    ZERO_COST = {
        "alias", "as_strided", "cat", "clone", "contiguous", "copy_", "detach",
        "detach_", "empty", "empty_like", "empty_strided", "expand", "expand_as",
        "fill_", "flatten", "full", "full_like", "lift_fresh", "lift_fresh_copy",
        "narrow", "new_empty", "new_empty_strided", "new_zeros", "ones", "ones_like",
        "permute", "repeat", "reshape", "resize_", "select", "slice", "split",
        "split_with_sizes", "squeeze", "stack", "t", "to", "transpose", "unbind",
        "unflatten", "unsqueeze", "view", "view_as", "zero_", "zeros", "zeros_like",
        "_to_copy", "_unsafe_view", "_reshape_alias", "_local_scalar_dense",
        "_assert_async", "_assert_scalar", "_nested_tensor_from_mask_left_aligned",
        "eq", "ne", "lt", "le", "gt", "ge", "logical_not", "bitwise_not",
        "is_same_size", "is_contiguous", "is_pinned", "sym_size", "size", "numel",
        "masked_fill", "masked_fill_", "where", "dropout", "feature_dropout",
    }

    def __init__(self):
        super().__init__()
        self.macs_by_op = Counter()
        self.estimated_non_mac_flops_by_op = Counter()
        self.observed_ops = Counter()
        self.ignored_ops = Counter()
        self.unsupported_ops = Counter()
        self.attention_macs = 0
        self.attention_expectations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        op = func._schema.name
        self.observed_ops[op] += 1
        name = op.split("::")[-1]
        first_output = output[0] if isinstance(output, (tuple, list)) else output
        size = first_output.numel() if isinstance(first_output, torch.Tensor) else 0

        if name in {"mm", "bmm", "matmul", "addmm", "baddbmm", "linear"}:
            left = args[1] if name in {"addmm", "baddbmm"} else args[0]
            macs = int(size * left.shape[-1])
            self.macs_by_op[op] += macs
            if name in {"bmm", "baddbmm"} or (name == "matmul" and left.ndim >= 3):
                self.attention_macs += macs
            if name in {"addmm", "baddbmm", "linear"}:
                self.estimated_non_mac_flops_by_op[op] += size
        elif name in {"convolution", "_convolution", "conv2d", "conv3d"}:
            weight = args[1]
            self.macs_by_op[op] += int(size * math.prod(weight.shape[1:]))
            if len(args) > 2 and args[2] is not None:
                self.estimated_non_mac_flops_by_op[op] += size
        elif "scaled_dot_product" in name and "backward" not in name:
            query, key, value = args[:3]
            if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
                self.unsupported_ops[op] += 1
            else:
                batches_heads = math.prod(query.shape[:-2])
                nq, nk = query.shape[-2], key.shape[-2]
                macs = int(batches_heads * nq * nk * (query.shape[-1] + value.shape[-1]))
                self.macs_by_op[op] += macs
                self.attention_macs += macs
                self.estimated_non_mac_flops_by_op[op] += int(5 * batches_heads * nq * nk)
        elif name == "_native_multi_head_attention":
            query, key, value = args[:3]
            batch, nq, dim = query.shape
            nk = key.shape[1]
            attention_macs = int(2 * batch * nq * nk * dim)
            projection_macs = int((query.numel() + key.numel() + value.numel() + size) * dim)
            self.macs_by_op[op] += projection_macs + attention_macs
            self.attention_macs += attention_macs
            self.estimated_non_mac_flops_by_op[op] += int(5 * batch * args[4] * nq * nk)
        elif name in {"native_layer_norm", "layer_norm"}:
            self.estimated_non_mac_flops_by_op[op] += 8 * size
        elif name in {"_softmax", "softmax", "_safe_softmax"}:
            self.estimated_non_mac_flops_by_op[op] += 4 * size
        elif name == "gelu":
            self.estimated_non_mac_flops_by_op[op] += 8 * size
        elif name in {"sigmoid", "tanh"}:
            self.estimated_non_mac_flops_by_op[op] += 4 * size
        elif name in {"add", "add_", "sub", "sub_", "mul", "mul_", "div", "div_", "neg", "exp", "sqrt", "rsqrt", "pow"}:
            self.estimated_non_mac_flops_by_op[op] += size
        elif name in {"sum", "mean"}:
            self.estimated_non_mac_flops_by_op[op] += args[0].numel()
        elif name in self.ZERO_COST:
            self.ignored_ops[op] += 1
        else:
            self.unsupported_ops[op] += 1
        return output

    def attention_hook(self, name):
        def hook(module, inputs, output):
            if isinstance(module, Attention):
                batch, nq, dim = inputs[0].shape
                nk = nq
            elif isinstance(module, CrossAttention):
                batch, nq, dim = inputs[0].shape
                nk = inputs[1].shape[1]
            else:
                query, key = inputs[:2]
                if module.batch_first:
                    batch, nq, dim = query.shape
                    nk = key.shape[1]
                else:
                    nq, batch, dim = query.shape
                    nk = key.shape[0]
            self.attention_expectations.append({
                "module": name,
                "type": type(module).__name__,
                "batch": int(batch),
                "query_length": int(nq),
                "key_length": int(nk),
                "embed_dim": int(dim),
                "qk_and_av_macs": int(2 * batch * nq * nk * dim),
            })
        return hook

    def report(self):
        macs = int(sum(self.macs_by_op.values()))
        non_mac = int(sum(self.estimated_non_mac_flops_by_op.values()))
        expected = sum(row["qk_and_av_macs"] for row in self.attention_expectations)
        attention_ok = expected > 0 and self.attention_macs == expected
        return {
            "macs": macs,
            "flops": 2 * macs,
            "gmacs": macs / 1e9,
            "gflops": 2 * macs / 1e9,
            "estimated_non_mac_flops": non_mac,
            "flops_including_estimated_non_mac_ops": 2 * macs + non_mac,
            "attention_macs_counted": int(self.attention_macs),
            "attention_macs_expected": int(expected),
            "attention_coverage_passed": attention_ok,
            "attention_calls": self.attention_expectations,
            "macs_by_op": dict(self.macs_by_op),
            "estimated_non_mac_flops_by_op": dict(self.estimated_non_mac_flops_by_op),
            "observed_ops": dict(self.observed_ops),
            "ignored_memory_or_comparison_ops": dict(self.ignored_ops),
            "unsupported_ops": dict(self.unsupported_ops),
            "validated": not self.unsupported_ops and attention_ok and macs > 0,
        }


@contextmanager
def _profile_scope(model, counter):
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, (Attention, CrossAttention, nn.MultiheadAttention)):
            handles.append(module.register_forward_hook(counter.attention_hook(name)))
    try:
        with counter:
            yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _profile_mode(encoder, model):
    modes = {module: module.training for root in (encoder, model) for module in root.modules()}
    logged = model._shape_logged
    mha = getattr(torch.backends, "mha", None)
    has_switch = mha is not None and hasattr(mha, "set_fastpath_enabled")
    fastpath = mha.get_fastpath_enabled() if has_switch else None
    try:
        encoder.eval()
        model.eval()
        model._shape_logged = True
        if has_switch:
            mha.set_fastpath_enabled(False)
        yield
    finally:
        if has_switch:
            mha.set_fastpath_enabled(fastpath)
        for module, mode in modes.items():
            module.training = mode
        model._shape_logged = logged


def _sample_input(device, num_segments):
    clips = [[torch.zeros(1, 3, 16, 224, 224, device=device)] for _ in range(num_segments)]
    indices = [torch.arange(16, device=device).unsqueeze(0) * 4 for _ in range(num_segments)]
    return clips, indices


def _profile_once(encoder, model, device, use_amp, run_dir):
    encoder_counter, downstream_counter = _ForwardCost(), _ForwardCost()
    report = {
        "profiler": "PyTorch TorchDispatchMode / executed ATen operations",
        "torch_version": torch.__version__,
        "batch_size": 1,
        "num_segments": model.num_segments,
        "frames_per_segment": 16,
        "spatial_resolution": [224, 224],
        "tokens_per_segment": model.tokens_per_segment,
        "input_feature_dim": model.input_dim,
        "downstream_dim": model.embed_dim,
        "downstream_input_shape": [model.num_segments, model.tokens_per_segment, model.input_dim],
        "convention": "MAC-derived FLOPs = 2 * MACs; a multiply and an add count as 2 FLOPs",
        "non_mac_convention": (
            "Reported separately as estimates: LayerNorm=8/element, GELU=8/element, "
            "sigmoid/tanh=4/element, softmax=4/element, elementary arithmetic=1/element. "
            "Memory operations and comparisons are excluded."
        ),
        "scope": "One inference forward; excludes decoding, loss, backward, optimizer and PCA",
        "full_model_method": "Encoder forward plus downstream forward on the same features",
        "attention_check": "Compare executed QK^T and AV MACs with attention-module shape formulas",
        "validated": False,
    }
    try:
        with _preserve_rng(), _profile_mode(encoder, model), torch.no_grad():
            clips, indices = _sample_input(device, model.num_segments)
            with _autocast(device, use_amp):
                with _profile_scope(encoder, encoder_counter):
                    segments = encoder(clips, indices)[0]
                with _profile_scope(model, downstream_counter):
                    model(segments)
        encoder_report = encoder_counter.report()
        downstream_report = downstream_counter.report()
        single = {}
        for name, parts in (
            ("encoder", [encoder_report]),
            ("downstream", [downstream_report]),
            ("full_model", [encoder_report, downstream_report]),
        ):
            macs = sum(part["macs"] for part in parts)
            non_mac = sum(part["estimated_non_mac_flops"] for part in parts)
            single[name] = {
                "macs": macs, "flops": 2 * macs,
                "gmacs": macs / 1e9, "gflops": 2 * macs / 1e9,
                "estimated_non_mac_flops": non_mac,
                "flops_including_estimated_non_mac_ops": 2 * macs + non_mac,
            }
        report["single_spatial_view"] = single
        report["three_spatial_views_theoretical"] = {
            scope: {key: value * 3 for key, value in costs.items()}
            for scope, costs in single.items()
        }
        report["validated"] = encoder_report["validated"] and downstream_report["validated"]
        for scope, costs in single.items():
            logger.info(
                "%s (B=1, %d segments, 1 view): %.6f GMACs / %.6f GFLOPs (FLOPs=2*MACs)",
                scope, model.num_segments, costs["gmacs"], costs["gflops"],
            )
        if not report["validated"]:
            logger.warning(
                "FLOPs coverage is incomplete; details are recorded in flops_report.json. Training continues."
            )
    except Exception as exc:
        report["validated"] = False
        report["error"] = str(exc)
        logger.warning("FLOPs profiling unavailable: %s. Training continues.", exc)
    report["encoder_audit"] = encoder_counter.report()
    report["downstream_audit"] = downstream_counter.report()
    _save_json(Path(run_dir) / "flops_report.json", report)
    return report


class _IndexedVideos(Dataset):
    def __init__(self, source, indices):
        self.source = source
        self.indices = [int(i) for i in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[index]
        clips, label, clip_indices = self.source[source_index]
        return clips, label, clip_indices, source_index


def _stratified_probe_indices(labels, count, seed):
    count = min(count, len(labels))
    labels = np.asarray(labels, dtype=np.int64)
    classes, counts = np.unique(labels, return_counts=True)
    targets = counts * (float(count) / len(labels))
    allocations = np.floor(targets).astype(np.int64)
    for index in np.argsort(-(targets - allocations), kind="stable")[:count - int(allocations.sum())]:
        allocations[index] += 1
    rng = np.random.default_rng(seed)
    selected = []
    for label, allocation in zip(classes, allocations):
        selected.extend(rng.choice(np.flatnonzero(labels == label), size=int(allocation), replace=False).tolist())
    return sorted(selected)


def _evaluation_loader(base_loader, indices, rank, world_size, seed):
    # Shard without DistributedSampler padding: each video contributes exactly once.
    dataset = _IndexedVideos(base_loader.dataset, indices[rank::world_size])
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=base_loader.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=base_loader.num_workers,
        pin_memory=base_loader.pin_memory,
        persistent_workers=base_loader.num_workers > 0,
        collate_fn=base_loader.collate_fn,
        generator=generator,
    )


def _shutdown_loader_workers(loader):
    # Clear the iterator so the same loader can start fresh workers on its next use.
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        workers = tuple(getattr(iterator, "_workers", ()))
        iterator._shutdown_workers()
        for worker in workers:
            worker.join(timeout=5.0)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        loader._iterator = None


def _release_phase_loader(loader, device, phase):
    _shutdown_loader_workers(loader)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info(
        "%s: DataLoader workers stopped, iterator released and unused caches cleared; model/optimizer retained",
        phase,
    )


def _load_batch(data, device):
    clips = [[view.to(device, non_blocking=True) for view in segment] for segment in data[0]]
    indices = [index.to(device, non_blocking=True) for index in data[2]]
    labels = data[1].to(device, non_blocking=True)
    return clips, indices, labels


def _classification_loss(outputs, labels):
    return sum(
        sum(F.cross_entropy(segment, labels) for segment in view) / len(view)
        for view in outputs
    ) / len(outputs)


def _video_predictions(outputs):
    probabilities = sum(
        sum(F.softmax(segment, dim=1) for segment in view)
        for view in outputs
    ) / (len(outputs) * len(outputs[0]))
    return probabilities.argmax(dim=1)


def _reduce_totals(values, device):
    totals = torch.tensor(values, dtype=torch.float64, device=device)
    if _distributed():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return totals.cpu().tolist()


def _train_epoch(encoder, classifier, loader, optimizer, scaler, scheduler, wd_scheduler, device, use_amp):
    encoder.eval()
    classifier.train()
    correct, count, loss_sum = 0, 0, 0.0
    for itr, data in enumerate(loader):
        # Advance schedules once per training iteration.
        scheduler.step()
        wd_scheduler.step()
        clips, indices, labels = _load_batch(data, device)
        with _autocast(device, use_amp):
            with torch.no_grad():
                encoder_outputs = encoder(clips, indices)
            outputs = [classifier(view) for view in encoder_outputs]
        loss = _classification_loss(outputs, labels)
        with torch.no_grad():
            predictions = _video_predictions(outputs)
            correct += int(predictions.eq(labels).sum().item())
            count += len(labels)
            loss_sum += float(loss.detach().item()) * len(labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if itr % 20 == 0:
            all_correct, all_count, _ = _reduce_totals([correct, count, loss_sum], device)
            memory = torch.cuda.max_memory_allocated(device) / 1024.0 ** 2 if device.type == "cuda" else 0.0
            rates = _learning_rates(optimizer)
            projection_rate = "disabled" if rates["projection_lr"] is None else f"{rates['projection_lr']:.6e}"
            logger.info(
                "[%5d] train WAR: %.3f%% (loss: %.3f) [mem: %.2e] | lr: %.6e | projection_lr: %s",
                itr, 100.0 * all_correct / max(all_count, 1), float(loss.detach()), memory,
                rates["downstream_lr"], projection_rate,
            )
        del encoder_outputs, outputs, loss, clips, indices
    correct, count, loss_sum = _reduce_totals([correct, count, loss_sum], device)
    return {"train_WAR": 100.0 * correct / max(count, 1), "train_loss": loss_sum / max(count, 1)}


def _append_embeddings(features, outputs, data, paths, context, embeddings, rows):
    sample_indices = [int(i) for i in data[3].tolist()]
    labels = data[1].tolist()
    clip_indices = [indices.cpu().numpy() for indices in data[2]]
    for view_index, view_features in enumerate(features):
        pooled = torch.stack(view_features, dim=1).detach().float().cpu().numpy()
        predictions = torch.stack(
            [segment.detach().argmax(dim=1) for segment in outputs[view_index]], dim=1
        ).cpu().numpy()
        for sample, source_index in enumerate(sample_indices):
            for segment_index in range(pooled.shape[1]):
                frame_indices = clip_indices[segment_index][sample].astype(np.int64).tolist()
                embeddings.append(pooled[sample, segment_index])
                rows.append({
                    "sample_index": source_index,
                    "label": int(labels[sample]),
                    "pred": int(predictions[sample, segment_index]),
                    "video_path": str(paths[source_index]),
                    "clip_index": segment_index,
                    "clip_start": int(frame_indices[0]) if frame_indices else "",
                    "clip_indices": ";".join(str(i) for i in frame_indices),
                    "spatial_view": view_index,
                    "temporal_segment": segment_index,
                    "fold": context["fold"],
                    "tag": context["tag"],
                    "model_version": context["model_version"],
                    "validation_strategy": "mean_class_probability",
                    "run_stage": "train_validation",
                    "embedding_source": context["embedding_source"],
                    "epoch": context["epoch"],
                })


def _metrics_from_rows(rows, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for row in rows:
        matrix[row["label"], row["pred"]] += 1
    supports = matrix.sum(axis=1)
    recalls = np.divide(
        np.diag(matrix), supports,
        out=np.zeros(num_classes, dtype=np.float64), where=supports != 0,
    )
    # Match macro recall over the union of true and predicted labels.
    present = supports + matrix.sum(axis=0) != 0
    return {
        "num_videos": len(rows),
        "WAR": 100.0 * int(np.trace(matrix)) / max(len(rows), 1),
        "UAR": float(recalls[present].mean() * 100.0) if present.any() else 0.0,
    }


def _validate_epoch(encoder, classifier, loader, device, use_amp, num_classes, context, collect_pca):
    encoder.eval()
    # Eval shards may have different numbers of batches. No DDP collectives in forward.
    model = _unwrap(classifier)
    model.eval()
    rows, embeddings, metadata = [], [], []
    loss_sum = 0.0
    paths = loader.dataset.source.samples
    embedding_context = {
        **context,
        "model_version": f"downstream_adapter_{model.embed_dim}",
        "embedding_source": "context_enhanced_query_pooler",
    }
    with _preserve_rng(), torch.no_grad():
        for itr, data in enumerate(loader):
            clips, indices, labels = _load_batch(data, device)
            with _autocast(device, use_amp):
                encoder_outputs = encoder(clips, indices)
                if collect_pca:
                    values = [model(view, return_embeddings=True) for view in encoder_outputs]
                    outputs = [value[0] for value in values]
                    features = [value[1] for value in values]
                else:
                    outputs = [model(view) for view in encoder_outputs]
                    features = None
            loss = _classification_loss(outputs, labels)
            loss_sum += float(loss.item()) * len(labels)
            predictions = _video_predictions(outputs)
            for sample, source_index in enumerate(data[3].tolist()):
                rows.append({
                    "sample_index": int(source_index),
                    "video_path": str(paths[int(source_index)]),
                    "label": int(labels[sample].item()),
                    "pred": int(predictions[sample].item()),
                })
            if collect_pca:
                _append_embeddings(features, outputs, data, paths, embedding_context, embeddings, metadata)
            if itr % 20 == 0:
                metrics = _metrics_from_rows(rows, num_classes)
                memory = torch.cuda.max_memory_allocated(device) / 1024.0 ** 2 if device.type == "cuda" else 0.0
                logger.info(
                    "[%5d] WAR: %.3f%% | UAR: %.3f%% (loss: %.3f) [mem: %.2e]",
                    itr, metrics["WAR"], metrics["UAR"], float(loss), memory,
                )
            del encoder_outputs, outputs, features, clips, indices, loss
            if collect_pca:
                del values

    payload = {"rows": rows, "embeddings": embeddings, "metadata": metadata, "loss_sum": loss_sum}
    if _distributed():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]
    rows = sorted([row for part in gathered for row in part["rows"]], key=lambda row: row["sample_index"])
    metrics = _metrics_from_rows(rows, num_classes)
    metrics["val_loss"] = sum(part["loss_sum"] for part in gathered) / max(len(rows), 1)
    all_embeddings = [value for part in gathered for value in part["embeddings"]]
    all_metadata = [value for part in gathered for value in part["metadata"]]
    return metrics, rows, all_embeddings, all_metadata


def _save_best_visualization_data(run_dir, rows, embeddings, metadata, num_classes):
    confusion_dir = Path(run_dir) / "confusion_matrix"
    pca_dir = Path(run_dir) / "pca_embeddings"
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    with _atomic_file(confusion_dir / "best_confusion_data.csv") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "pred"])
        for row in rows:
            writer.writerow([row["label"], row["pred"]])
            matrix[row["label"], row["pred"]] += 1
    with _atomic_file(confusion_dir / "best_confusion_matrix.csv") as handle:
        np.savetxt(handle, matrix, fmt="%d", delimiter=",")
    with _atomic_file(pca_dir / "best_pca_embeddings.npz", "wb") as handle:
        np.savez_compressed(handle, embeddings=np.asarray(embeddings, dtype=np.float32))
    with _atomic_file(pca_dir / "best_pca_metadata.csv") as handle:
        writer = csv.DictWriter(handle, fieldnames=PCA_FIELDS)
        writer.writeheader()
        for index, row in enumerate(metadata):
            value = {field: row.get(field, "") for field in PCA_FIELDS}
            value["embedding_index"] = index
            writer.writerow(value)
    logger.info("Best confusion data saved: %s", confusion_dir)
    logger.info("Best PCA embeddings and metadata saved: %s", pca_dir)


def _save_checkpoint(path, classifier, optimizer, scaler, scheduler, wd_scheduler,
                     epoch, metrics, train_metrics, args, summary, stage):
    model = _unwrap(classifier)
    best = summary.get("best")
    checkpoint = {
        "model": model.state_dict(),
        "opt": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "scheduler": scheduler.state_dict(),
        "wd_scheduler_step": wd_scheduler._step,
        "epoch": epoch,
        "checkpoint_stage": stage,
        "train_metrics": dict(train_metrics),
        "metrics": dict(metrics) if metrics is not None else {},
        "best": copy.deepcopy(best),
        "num_validation_videos": metrics["num_videos"] if metrics is not None else 0,
        "best_visualization_run_dir": summary.get("best_visualization_run_dir"),
        "batch_size": args["optimization"]["batch_size"],
        "world_size": _rank_world()[1],
        "lr": args["optimization"]["lr"],
        "projection_lr": args["optimization"]["projection_lr"],
        "learning_rates": _learning_rates(optimizer),
        "selection_rule": "Highest WAR on complete-fold validation; ties retain the earlier epoch",
        "adapter_config": _classifier_options(args),
        "config": args,
        "run_dir": summary["run_dir"],
    }
    with _atomic_file(path, "wb") as handle:
        torch.save(checkpoint, handle)
    logger.info("Checkpoint saved: %s | epoch: %d | stage: %s", path, epoch, stage)


def _build_models(config, device):
    data, options, pretrain = config["data"], config["optimization"], config["pretrain"]
    encoder = build_encoder(
        device=device, pretrained=str(Path(pretrain["folder"]) / pretrain["checkpoint"]),
        model_name=pretrain["model_name"], patch_size=pretrain["patch_size"],
        crop_size=options["resolution"], frames_per_clip=pretrain.get("frames_per_clip", data["frames_per_clip"]),
        tubelet_size=pretrain["tubelet_size"], use_sdpa=pretrain.get("use_sdpa", True),
        use_SiLU=pretrain.get("use_silu", False), tight_SiLU=pretrain.get("tight_silu", True),
        uniform_power=pretrain.get("uniform_power", False),
        checkpoint_key=pretrain.get("checkpoint_key", "target_encoder"),
    )
    encoder = SegmentEncoder(encoder).to(device)
    encoder.eval()
    encoder.requires_grad_(False)
    model = DownstreamAdapter(**_classifier_options(config), num_classes=data["num_classes"]).to(device)
    return encoder, model


def train(args_eval, resume_preempt=False):
    rank, world_size = _rank_world()
    logging.getLogger().setLevel(logging.INFO if rank == 0 else logging.ERROR)
    seed = int(args_eval.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data, options = args_eval["data"], args_eval["optimization"]
    pretrain, validation = args_eval["pretrain"], args_eval["validation"]
    head = _classifier_options(args_eval)
    run_dir = Path(args_eval["runtime"]["run_dir"])
    model_dir = Path(pretrain["folder"]) / "downstream_adaptation" / args_eval["tag"]
    best_path = model_dir / f"{pretrain['write_tag']}_best.tar"
    latest_path = model_dir / f"{pretrain['write_tag']}_latest.tar"
    use_amp = bool(options["use_bfloat16"] and device.type == "cuda")
    logger.info("Initialized (rank/world-size) %d/%d", rank, world_size)
    logger.info("Downstream adaptation configuration:\n%s", pprint.pformat(head))
    logger.info("Projection: Linear(%d -> %d) -> GELU -> LayerNorm; shared by all segments",
                head["input_dim"], head["embed_dim"])
    logger.info("Validation: epochs 1-10 randomly resample 60 videos; epochs 11-20 entire validation fold")
    logger.info("Each video: %d sparse ordered clips x 16 frames; training 1 spatial view, validation 3 views",
                data["num_segments"])
    logger.info("Selection: highest WAR; only complete-fold validation epochs eligible")
    logger.info("AMP: %s (use_bfloat16 retains the original FP16 behavior)", "fp16" if use_amp else "disabled")
    logger.info("Checkpoints: best=%s | latest=%s", best_path, latest_path)

    encoder, model = _build_models(args_eval, device)
    parameters = _parameter_summary(encoder, model)
    logger.info("Parameter counts:\n%s", pprint.pformat(parameters))

    common = {
        "batch_size": options["batch_size"], "world_size": world_size, "rank": rank,
        "resolution": options["resolution"], "frames_per_clip": data["frames_per_clip"],
        "frame_step": data["frame_step"], "num_segments": data["num_segments"],
        "eval_duration": pretrain.get("clip_duration"),
    }
    train_loader = make_dataloader(
        root_path=data["dataset_train"], num_views_per_segment=1, training=True, **common,
    )
    val_base = make_dataloader(
        root_path=data["dataset_val"], num_views_per_segment=3, training=False, **common,
    )
    probe_seed = int(validation.get("probe_seed", seed))
    probe_count = int(validation["probe_num_videos"])
    full_indices = list(range(len(val_base.dataset)))
    full_loader = probe_loader = None
    logger.info("Dataloader created... iterations per epoch: %d", len(train_loader))
    logger.info("Validation coverage: probe=%d resampled per epoch, full=%d videos",
                probe_count, len(full_indices))
    optimizer, scaler, scheduler, wd_scheduler = _init_optimizer(model, len(train_loader), options, use_amp)
    summary = {
        "status": "initializing", "tag": args_eval["tag"], "run_dir": str(run_dir),
        "checkpoint_path": str(best_path), "latest_checkpoint_path": str(latest_path),
        "parameters": parameters,
        "learning_rates": {
            "reference_downstream_lr": float(options["lr"]),
            "reference_projection_lr": float(options["projection_lr"]),
            "projection_lr_scale": _projection_lr_scale(options),
            "schedule": "Warmup/cosine schedule; projection LR scales the same curve",
            "current": _learning_rates(optimizer),
        },
        "learning_rate_history": {},
        "input": {"segments": model.num_segments, "frames_per_segment": 16, "resolution": 224,
                  "tokens_per_segment": model.tokens_per_segment, "encoder_dim": model.input_dim,
                  "downstream_dim": model.embed_dim, "training_spatial_views": 1, "validation_spatial_views": 3},
        "model": head,
        "validation": {"probe_epochs": [1, 10], "full_epochs": [11, 20],
                       "probe_num_videos": probe_count, "full_num_videos": len(full_indices),
                       "probe_seed": probe_seed,
                       "probe_sampling": "stratified random without replacement, resampled each epoch",
                       "probe_indices_by_epoch": {}},
        "selection": "Highest unrounded WAR; complete-fold validation only; ties retain the earlier epoch",
        "best": None, "last_completed_epoch": 0,
    }
    logger.info("Learning-rate configuration:\n%s", pprint.pformat(summary["learning_rates"]))
    if rank == 0:
        _save_summary(run_dir, summary)
    try:
        if rank == 0:
            summary["flops"] = _profile_once(encoder, model, device, use_amp, run_dir)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        start_epoch, best_key = 0, None
        pending_validation_epoch, pending_train_metrics = None, None
        if resume_preempt or args_eval.get("resume_checkpoint", False):
            checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["opt"])
            if scaler is not None and checkpoint["scaler"] is not None:
                scaler.load_state_dict(checkpoint["scaler"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            for group in optimizer.param_groups:
                group["lr_scale"] = (_projection_lr_scale(options)
                                     if group["lr_role"] == "projection" else 1.0)
            scheduler.apply_group_rates()
            wd_scheduler._step = checkpoint["wd_scheduler_step"]
            best = checkpoint.get("best")
            if best is not None:
                summary["best"] = best
                best_key = best["WAR"]
                summary["best_visualization_run_dir"] = checkpoint["best_visualization_run_dir"]
            start_epoch = int(checkpoint["epoch"])
            stage = checkpoint["checkpoint_stage"]
            if stage == "train_complete":
                pending_validation_epoch = start_epoch
                pending_train_metrics = checkpoint["train_metrics"]
                start_epoch -= 1
            logger.info("Resuming latest checkpoint at epoch %d | stage: %s", checkpoint["epoch"], stage)
            del checkpoint
        classifier = (DistributedDataParallel(model, device_ids=[0], static_graph=True)
                      if world_size > 1 else model)
        history_path = run_dir / "metrics.csv"
        if rank == 0:
            with open(history_path, "w", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=HISTORY_FIELDS).writeheader()
        summary["status"] = "training"
        summary["last_completed_epoch"] = start_epoch
        fold = args_eval["fold"]
        for epoch_index in range(start_epoch, options["num_epochs"]):
            epoch, started = epoch_index + 1, time.monotonic()
            full_validation = epoch > validation["probe_epochs"]
            logger.info("Epoch %d", epoch)
            if pending_validation_epoch == epoch:
                train_metrics = pending_train_metrics
                pending_validation_epoch = pending_train_metrics = None
                logger.info("Epoch %d training already saved; resuming its validation", epoch)
            else:
                try:
                    train_metrics = _train_epoch(
                        encoder, classifier, train_loader, optimizer, scaler,
                        scheduler, wd_scheduler, device, use_amp,
                    )
                finally:
                    if full_validation:
                        _release_phase_loader(train_loader, device, "Training -> full validation")
                # Preserve the recovery point before the first complete-fold validation.
                if epoch == validation["probe_epochs"] + 1:
                    if rank == 0:
                        _save_checkpoint(latest_path, classifier, optimizer, scaler, scheduler,
                                         wd_scheduler, epoch, None, train_metrics, args_eval,
                                         summary, "train_complete")
                    if _distributed():
                        dist.barrier()
            validation_scope = "full" if full_validation else "probe_60"
            if full_validation:
                if full_loader is None:
                    full_loader = _evaluation_loader(val_base, full_indices, rank, world_size, probe_seed + 2000)
                active_loader, active_indices = full_loader, full_indices
            else:
                epoch_seed = probe_seed + epoch
                active_indices = _stratified_probe_indices(val_base.dataset.labels, probe_count, epoch_seed)
                probe_loader = _evaluation_loader(val_base, active_indices, rank, world_size, epoch_seed + 1000)
                active_loader = probe_loader
                summary["validation"]["probe_indices_by_epoch"][str(epoch)] = active_indices
            logger.info("Validation scope: %s (%d videos)", validation_scope, len(active_indices))
            try:
                val_metrics, rows, embeddings, metadata = _validate_epoch(
                    encoder, classifier, active_loader, device, use_amp,
                    data["num_classes"], {"fold": fold, "tag": args_eval["tag"], "epoch": epoch},
                    collect_pca=full_validation,
                )
            finally:
                if full_validation:
                    _release_phase_loader(full_loader, device, "Full validation -> next training")
                else:
                    _shutdown_loader_workers(probe_loader)
                    active_loader = probe_loader = None
                    gc.collect()
            candidate_key = val_metrics["WAR"]
            improved = full_validation and (best_key is None or candidate_key > best_key)
            logger.info("[%5d] train WAR: %.3f%% | validation WAR: %.3f%% | UAR: %.3f%%",
                        epoch, train_metrics["train_WAR"], val_metrics["WAR"], val_metrics["UAR"])
            if improved:
                best_key = candidate_key
                summary["best"] = {"epoch": epoch, **val_metrics}
                summary["best_visualization_run_dir"] = str(run_dir)
                if rank == 0:
                    _save_best_visualization_data(run_dir, rows, embeddings, metadata,
                                                  data["num_classes"])
                    _save_checkpoint(best_path, classifier, optimizer, scaler, scheduler,
                                     wd_scheduler, epoch, val_metrics, train_metrics,
                                     args_eval, summary, "best_full_validation")
                    logger.info("Best model updated: WAR %.3f%% | UAR %.3f%% | epoch: %d",
                                val_metrics["WAR"], val_metrics["UAR"], epoch)
            if rank == 0:
                _save_checkpoint(latest_path, classifier, optimizer, scaler, scheduler,
                                 wd_scheduler, epoch, val_metrics, train_metrics,
                                 args_eval, summary, "epoch_complete")
                summary["learning_rates"]["current"] = _learning_rates(optimizer)
                summary["learning_rate_history"][str(epoch)] = summary["learning_rates"]["current"]
                history_row = {
                    "epoch": epoch, **train_metrics,
                    **{key: val_metrics[key] for key in ("WAR", "UAR", "val_loss")},
                    "validation_scope": validation_scope, "num_validation_videos": val_metrics["num_videos"],
                    "selected_as_best": int(improved), "lr": optimizer.param_groups[0]["lr"],
                    "weight_decay": optimizer.param_groups[0]["weight_decay"],
                    "elapsed_seconds": time.monotonic() - started,
                }
                with open(history_path, "a", encoding="utf-8", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=HISTORY_FIELDS).writerow(history_row)
                summary["last_completed_epoch"] = epoch
                summary["last_epoch_metrics"] = history_row
                _save_summary(run_dir, summary)
            del rows, embeddings, metadata
            if _distributed():
                dist.barrier()
        summary["status"] = "completed"
        if rank == 0:
            _save_summary(run_dir, summary)
            logger.info("Best full-validation result:\n%s", pprint.pformat(summary["best"]))
            logger.info("Retained checkpoints: %s | %s", best_path, latest_path)
            logger.info("Full log, summary, FLOPs and visualization data: %s", run_dir)
    except BaseException as exc:
        if rank == 0:
            summary["status"] = "failed"
            summary["error"] = str(exc)
            _save_summary(run_dir, summary)
        raise
    finally:
        for loader in (train_loader, val_base, full_loader, probe_loader):
            _shutdown_loader_workers(loader)
