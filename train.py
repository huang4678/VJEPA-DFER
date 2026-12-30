"""Launch parameter-efficient downstream adaptation for expression recognition."""

import argparse
import logging
import multiprocessing as mp
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import pprint
import sys

import yaml


class _Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    def fileno(self):
        return self.console.fileno()


@contextmanager
def _capture_output(path, level=logging.INFO):
    original_out, original_err = sys.stdout, sys.stderr
    with open(path, "a", encoding="utf-8", buffering=1) as log:
        sys.stdout = _Tee(original_out, log)
        sys.stderr = _Tee(original_err, log)
        logging.basicConfig(stream=sys.stdout, level=level, force=True)
        logging.captureWarnings(True)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = original_out, original_err


def process_main(rank, params, devices, resume):
    requested_world_size = len(devices)
    device_name = devices[rank]
    os.environ["CUDA_VISIBLE_DEVICES"] = params["runtime"]["visible_devices"][rank]
    os.environ["PYTHONUNBUFFERED"] = "1"
    run_dir = Path(params["runtime"]["run_dir"])
    log_path = run_dir / ("train.log" if rank == 0 else f"rank_{rank}.log")
    with _capture_output(log_path, logging.INFO if rank == 0 else logging.ERROR):
        try:
            import torch
            import torch.distributed as dist

            if device_name.startswith("cuda:") and not torch.cuda.is_available():
                raise RuntimeError("A CUDA device was requested, but CUDA is unavailable")
            if requested_world_size > 1 and not torch.cuda.is_available():
                raise RuntimeError("Multi-process training requires CUDA/NCCL")
            if torch.cuda.is_available():
                torch.cuda.set_device(0)
            if requested_world_size > 1:
                os.environ.setdefault("MASTER_ADDR", "localhost")
                os.environ.setdefault("MASTER_PORT", "37123")
                dist.init_process_group("nccl", rank=rank, world_size=requested_world_size)
            logger = logging.getLogger()
            logger.info("Running... (rank: %d/%d)", rank, requested_world_size)
            if params["data"].get("dataset") == "ferv39k":
                from training.ferv39k import train
            else:
                from training.engine import train

            train(params, resume_preempt=resume)
        except BaseException:
            logging.getLogger().exception("Training process failed (rank %d)", rank)
            raise
        finally:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()


def _resolve_paths(params, project_root):
    def resolve(value):
        path = Path(value).expanduser()
        return str((project_root / path).resolve())

    keys = (("image_zip", "setups") if params["data"].get("dataset") == "ferv39k"
            else ("dataset_train", "dataset_val"))
    for key in keys:
        paths = params["data"][key]
        params["data"][key] = [resolve(path) for path in paths] if isinstance(paths, list) else resolve(paths)
    params["pretrain"]["folder"] = resolve(params["pretrain"]["folder"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fname", required=True)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint")
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices):
        parser.error("--devices must not contain duplicate devices")
    with open(args.fname, "r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)
    ferv39k = params["data"].get("dataset") == "ferv39k"
    if ferv39k and len(args.devices) != 1:
        parser.error("The FERV39k protocol uses one device")

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = visible.split(",") if visible else None
    visible_devices = []
    for device in args.devices:
        if device == "cpu" and len(args.devices) == 1:
            visible_devices.append("")
        elif device.startswith("cuda:") and device[5:].isdigit():
            index = int(device[5:])
            if visible is not None and index >= len(visible):
                parser.error(f"{device} is outside CUDA_VISIBLE_DEVICES")
            visible_devices.append(visible[index] if visible is not None else str(index))
        else:
            parser.error("Use cuda:N devices, or a single cpu device")
    project_root = Path(__file__).resolve().parent
    _resolve_paths(params, project_root)
    tag = str(params["tag"])
    run_id = f"{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}"
    run_dir = project_root / "outputs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    params["runtime"] = {
        "project_root": str(project_root),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "config_path": str(Path(args.fname).resolve()),
        "devices": list(args.devices),
        "visible_devices": visible_devices,
    }
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(params, handle, sort_keys=False, allow_unicode=True)

    with _capture_output(run_dir / "train.log"):
        logger = logging.getLogger()
        logger.info("called-params %s", args.fname)
        logger.info("loaded params...")
        pprint.pprint(params)
        logger.info("This run's complete log: %s", run_dir / "train.log")
    if ferv39k:
        process_main(0, params, args.devices, args.resume)
        return

    with _capture_output(run_dir / "train.log"):
        logger = logging.getLogger()
        context = mp.get_context("spawn")
        processes = []
        try:
            for rank in range(len(args.devices)):
                process = context.Process(
                    target=process_main, args=(rank, params, args.devices, args.resume)
                )
                process.start()
                processes.append(process)
            while any(p.is_alive() for p in processes):
                for process in processes:
                    process.join(timeout=0.2)
                failed = [p for p in processes if p.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f"Training worker exited with code {failed[0].exitcode}")
            if any(p.exitcode != 0 for p in processes):
                raise RuntimeError("Training failed; see the traceback in train.log")
            logger.info("Training completed. Results: %s", run_dir)
        except BaseException:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join()
            logger.exception("Downstream adaptation did not finish")
            raise


if __name__ == "__main__":
    main()
