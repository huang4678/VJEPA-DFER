"""Single-device FERV39k training with one validation pass per epoch."""

import csv
import logging
import math
from pathlib import Path
import random

import numpy as np
import torch

from src.datasets.ferv39k import make_loader, read_splits
from training.engine import (
    _atomic_file, _build_models, _classification_loss, _init_optimizer,
    _stratified_probe_indices, _video_predictions,
)


logger = logging.getLogger(__name__)


def _optimizer(model, steps, options, fp16):
    optimizer, scaler, lr, wd = _init_optimizer(model, steps, options, use_amp=fp16)
    # N updates span N-1 intervals. Undo the implicit initial LR scheduler step.
    lr.T_max = wd.T_max = max(1, steps * options["num_epochs"] - 1)
    lr._step_count = lr.last_epoch = 0
    wd.final_wd = options["final_weight_decay"]
    for group in optimizer.param_groups:
        group["lr"] = options["lr"]
        group["weight_decay"] = 0.0 if group["WD_exclude"] else options["weight_decay"]
    lr.apply_group_rates()
    return optimizer, scaler, lr, wd


def _update(model, loss, state, max_norm):
    optimizer, scaler, lr, wd = state
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    if scaler is None:
        optimizer.step()
        updated = True
    else:
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= previous
    optimizer.zero_grad(set_to_none=True)
    if updated and wd._step < wd.T_max:
        lr.step()
        wd.step()


def _epoch(loader, encoder, model, mean, std, dtype, *, state=None, max_norm=1.0):
    training = state is not None
    model.train(training)
    device = mean.device
    classes = model.num_classes
    counts = torch.zeros(classes * classes, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    with torch.set_grad_enabled(training):
        for step, (clips, labels) in enumerate(loader, 1):
            labels = labels.to(device, non_blocking=True)
            inputs = [
                [view.to(device, non_blocking=True).float().div_(255).sub_(mean).div_(std)
                 for view in segment] for segment in clips
            ]
            with torch.amp.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                with torch.no_grad():
                    (segments,) = encoder(inputs)
                outputs = model(segments)
            logits = [[x.float() for x in outputs]]
            loss = _classification_loss(logits, labels)
            with torch.no_grad():
                pred = _video_predictions(logits)
                counts.scatter_add_(0, labels * classes + pred, torch.ones_like(labels))
                loss_sum += loss.detach() * len(labels)
            if training:
                _update(model, loss, state, max_norm)
            if step == 1 or step % 100 == 0:
                logger.info("%s %d/%d | loss %.5f", "train" if training else "validation",
                            step, len(loader), float(loss_sum / counts.sum()))
            del inputs, segments, outputs, logits, loss

    matrix = counts.view(classes, classes).float()
    support = matrix.sum(dim=1)
    present = support > 0
    recall = matrix.diag()[present] / support[present]
    return {
        "loss": float(loss_sum / support.sum()),
        "WAR": float(100 * matrix.trace() / support.sum()),
        "UAR": float((100 * recall).mean()),
    }


def train(config, resume_preempt=False):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data, opt = config["data"], config["optimization"]
    validation, pretrain = config["validation"], config["pretrain"]
    directory = Path(pretrain["folder"]) / "downstream_adaptation" / config["tag"]
    best_path = directory / f"{pretrain['write_tag']}_best.tar"
    last_path = directory / f"{pretrain['write_tag']}_last.tar"
    history_path = Path(config["runtime"]["run_dir"]) / "metrics.csv"

    train_rows, test_rows = read_splits(data)
    loader = make_loader(config, train_rows, test_rows)
    probe = _stratified_probe_indices(
        [row.label for row in test_rows], validation["probe_num_videos"], validation["probe_seed"],
    )
    encoder, model = _build_models(config, device)
    mean = torch.tensor(data["mean"], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(data["std"], device=device).view(1, 3, 1, 1, 1)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[opt["precision"]]
    steps = math.ceil(len(train_rows) / loader.batch_size)
    state = _optimizer(model, steps, opt, device.type == "cuda" and dtype == torch.float16)
    optimizer, scaler, lr, wd = state
    history, best, completed = [], None, 0
    if resume_preempt:
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["opt"])
        lr.load_state_dict(saved["scheduler"])
        wd._step = saved["wd_scheduler_step"]
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        history, best, completed = saved["history"], saved["best"], saved["epoch"]
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved
        logger.info("Resuming after epoch %d", completed)

    logger.info("FERV39k | %d train | %d fixed probe | %d complete test | %d steps/epoch",
                len(train_rows), len(probe), len(test_rows), steps)
    logger.info("Best: %s | Last: %s", best_path, last_path)
    for epoch in range(completed + 1, opt["num_epochs"] + 1):
        logger.info("Epoch %d/%d", epoch, opt["num_epochs"])
        loader.sampler.train(len(train_rows), epoch)
        training = _epoch(loader, encoder, model, mean, std, dtype,
                          state=state, max_norm=opt["max_grad_norm"])

        full = epoch > validation["probe_epochs"]
        indices = range(len(test_rows)) if full else probe
        loader.sampler.evaluate(len(train_rows), indices)
        scores = _epoch(loader, encoder, model, mean, std, dtype)
        improved = full and (best is None or
                             (scores["WAR"], scores["UAR"]) > (best["WAR"], best["UAR"]))
        if improved:
            best = {"epoch": epoch, **scores}
        history.append({
            "epoch": epoch, "train_loss": training["loss"], "train_WAR": training["WAR"],
            "train_UAR": training["UAR"], "validation_scope": "full" if full else "probe",
            "num_validation_videos": len(indices), "val_loss": scores["loss"],
            "WAR": scores["WAR"], "UAR": scores["UAR"], "selected_as_best": improved,
        })
        logger.info("Epoch %d | train WAR %.4f UAR %.4f | validation (%d) WAR %.4f UAR %.4f%s",
                    epoch, training["WAR"], training["UAR"], len(indices),
                    scores["WAR"], scores["UAR"], " | best" if improved else "")

        checkpoint = {"epoch": epoch, "model": model.state_dict(), "metrics": scores,
                      "best": best, "config": config}
        if improved:
            with _atomic_file(best_path, "wb") as handle:
                torch.save(checkpoint, handle)
        # The last completed epoch also serves as the sole recovery checkpoint.
        checkpoint.update(
            opt=optimizer.state_dict(), scheduler=lr.state_dict(), wd_scheduler_step=wd._step,
            scaler=scaler.state_dict() if scaler is not None else None, history=history,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        )
        with _atomic_file(last_path, "wb") as handle:
            torch.save(checkpoint, handle)
        with _atomic_file(history_path) as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
