"""Experiment metadata tracking, full terminal logging, and training history export.

Implements the Student A experiment infrastructure contracts defined in:
- dev/PCN前五项分工计划.md
- dev/templates/README.md
- dev/templates/run.json
- dev/templates/model_config.json
- dev/templates/training_history.csv
"""

from __future__ import annotations

import atexit
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


TRAINING_HISTORY_FIELDS = [
    "run_id",
    "epoch",
    "sample_count",
    "coarse_loss_raw",
    "fine_loss_raw",
    "total_loss_raw",
    "learning_rate",
    "fine_loss_weight_start",
    "fine_loss_weight_end",
]

SNAPSHOT_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "experiments",
    "data",
    "checkpoints",
    "logs",
    "runs",
    "fig",
    "build",
    "dist",
    "node_modules",
    ".idea",
    ".vscode",
}

SNAPSHOT_ALLOWED_EXTS = {
    ".py",
    ".yaml",
    ".yml",
    ".json",
    ".sh",
    ".bat",
    ".ps1",
    ".cu",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".txt",
    ".md",
    ".cfg",
    ".ini",
}


def to_posix_relpath(target_path: str | Path, base_dir: str | Path) -> str:
    """Return a forward-slash path relative to ``base_dir``."""
    rel = os.path.relpath(os.path.abspath(str(target_path)), os.path.abspath(str(base_dir)))
    return rel.replace("\\", "/")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(path, text)


def _to_jsonable(value: Any) -> Any:
    """Recursively convert EasyDict/Path/numpy/torch-like values into JSON-safe types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_to_jsonable(v) for v in value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return _to_jsonable(value.item())
        except Exception:
            pass
    return str(value)


class _TeeStream:
    """Mirror writes to both the original console stream and the UTF-8 full.log file."""

    def __init__(self, original_stream: Any, log_file: io.TextIOWrapper):
        self._original = original_stream
        self._log_file = log_file

    @property
    def encoding(self) -> str:
        return getattr(self._original, "encoding", "utf-8") or "utf-8"

    def isatty(self) -> bool:
        try:
            return bool(self._original.isatty())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._original.fileno()

    def write(self, data: str) -> int:
        if not isinstance(data, str):
            data = str(data)
        if not data:
            return 0
        try:
            self._original.write(data)
        except UnicodeEncodeError:
            enc = self.encoding
            safe = data.encode(enc, errors="replace").decode(enc, errors="replace")
            self._original.write(safe)
        except Exception:
            pass
        try:
            self._original.flush()
        except Exception:
            pass
        if not self._log_file.closed:
            try:
                self._log_file.write(data)
                self._log_file.flush()
            except Exception:
                pass
        return len(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self._original.flush()
        except Exception:
            pass
        if not self._log_file.closed:
            try:
                self._log_file.flush()
            except Exception:
                pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


class FullLogCapture:
    """Capture stdout, stderr, and uncaught tracebacks into ``<experiment_path>/full.log``."""

    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self._orig_stdout: Any = None
        self._orig_stderr: Any = None
        self._orig_excepthook: Any = None
        self._log_file: Optional[io.TextIOWrapper] = None
        self._active = False

    def start(self) -> "FullLogCapture":
        if self._active:
            return self
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        self._orig_excepthook = sys.excepthook

        sys.stdout = _TeeStream(self._orig_stdout, self._log_file)  # type: ignore[assignment]
        sys.stderr = _TeeStream(self._orig_stderr, self._log_file)  # type: ignore[assignment]

        def _hook(exc_type: Any, exc_value: Any, exc_tb: Any) -> None:
            formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            if self._log_file is not None and not self._log_file.closed:
                try:
                    self._log_file.write(formatted)
                    self._log_file.flush()
                except Exception:
                    pass
            if self._orig_stderr is not None:
                try:
                    self._orig_stderr.write(formatted)
                    self._orig_stderr.flush()
                except Exception:
                    pass

        sys.excepthook = _hook
        self._active = True
        atexit.register(self.close)
        return self

    def close(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr
        if self._orig_excepthook is not None:
            sys.excepthook = self._orig_excepthook
        if self._log_file is not None and not self._log_file.closed:
            try:
                self._log_file.flush()
                self._log_file.close()
            except Exception:
                pass


_ACTIVE_FULL_LOG: Optional[FullLogCapture] = None


def install_full_log_capture(experiment_path: str | Path, local_rank: int = 0) -> Optional[FullLogCapture]:
    """Install UTF-8 stdout/stderr capture to ``<experiment_path>/full.log`` on rank 0."""
    global _ACTIVE_FULL_LOG
    if int(local_rank) != 0:
        return None
    target_path = Path(experiment_path) / "full.log"
    if _ACTIVE_FULL_LOG is not None and _ACTIVE_FULL_LOG._active:
        if _ACTIVE_FULL_LOG.log_path.resolve() == target_path.resolve():
            return _ACTIVE_FULL_LOG
        _ACTIVE_FULL_LOG.close()
    capture = FullLogCapture(target_path).start()
    _ACTIVE_FULL_LOG = capture
    return capture


def inject_eval_seeds(args: Any, config: Any) -> int:
    """Propagate ``args.seed`` (0 if None) into ``config.dataset.{val,test}.others.seed``.

    Follows Cross-Developer Interface Contract #4 so Student B can read
    ``getattr(config, 'seed', 0)`` for deterministic val/test sampling.
    """
    seed = 0 if getattr(args, "seed", None) is None else int(args.seed)
    dataset_cfg = config.get("dataset") if isinstance(config, Mapping) else getattr(config, "dataset", None)
    if dataset_cfg is None:
        return seed
    for split_name in ("val", "test"):
        split_cfg = (
            dataset_cfg.get(split_name)
            if isinstance(dataset_cfg, Mapping)
            else getattr(dataset_cfg, split_name, None)
        )
        if split_cfg is None:
            continue
        others_cfg = (
            split_cfg.get("others")
            if isinstance(split_cfg, Mapping)
            else getattr(split_cfg, "others", None)
        )
        if others_cfg is None:
            continue
        if isinstance(others_cfg, dict):
            others_cfg["seed"] = seed
        else:
            setattr(others_cfg, "seed", seed)
    return seed


def _merge_base_and_others(node: Any) -> Any:
    """Expand ``_base_`` and merge ``others`` overrides so only effective values remain."""
    if isinstance(node, Mapping):
        if "_base_" in node or "others" in node:
            merged: Dict[str, Any] = {}
            base_val = node.get("_base_")
            if isinstance(base_val, Mapping):
                merged.update(_merge_base_and_others(base_val))
            elif base_val is not None:
                merged["_base_"] = _to_jsonable(base_val)
            for k, v in node.items():
                if k in ("_base_", "others"):
                    continue
                merged[str(k)] = _merge_base_and_others(v)
            others_val = node.get("others")
            if isinstance(others_val, Mapping):
                for k, v in _merge_base_and_others(others_val).items():
                    merged[str(k)] = v
            return merged
        return {str(k): _merge_base_and_others(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_merge_base_and_others(v) for v in node]
    return _to_jsonable(node)


def _infer_dataset_root(expanded_datasets: Mapping[str, Any]) -> str:
    """Infer local dataset root path from effective dataset configuration."""
    for split_name in ("train", "val", "test"):
        split_cfg = expanded_datasets.get(split_name)
        if not isinstance(split_cfg, Mapping):
            continue
        for key in ("DATA_PATH", "PARTIAL_POINTS_PATH", "COMPLETE_POINTS_PATH", "PC_PATH"):
            raw = split_cfg.get(key)
            if not isinstance(raw, str) or not raw.strip():
                continue
            prefix = re.split(r"%[0-9.\-+]*[sdifoxX]|\{", raw, maxsplit=1)[0].rstrip("/\\")
            if prefix:
                return os.path.abspath(prefix)
        cat_path = split_cfg.get("CATEGORY_FILE_PATH")
        if isinstance(cat_path, str) and cat_path.strip():
            return os.path.abspath(os.path.dirname(cat_path))
    return os.path.abspath(".")


def _collect_hardware_info(args: Any) -> Dict[str, Any]:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    use_gpu = bool(getattr(args, "use_gpu", False))
    distributed = bool(getattr(args, "distributed", False))
    local_rank = int(getattr(args, "local_rank", 0))
    world_size = int(getattr(args, "world_size", 1))
    gpu_count = 0
    gpu_devices: List[Dict[str, Any]] = []
    assigned_device = "cpu"

    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None and use_gpu:
            import torch as torch_mod  # local import only when GPU info is needed

        if torch_mod is not None and torch_mod.cuda.is_available():
            gpu_count = int(torch_mod.cuda.device_count())
            for dev_idx in range(gpu_count):
                try:
                    dev_name = torch_mod.cuda.get_device_name(dev_idx)
                except Exception:
                    dev_name = f"cuda:{dev_idx}"
                gpu_devices.append({"index": dev_idx, "name": dev_name})
            if use_gpu and gpu_count > 0:
                if distributed:
                    assigned_idx = local_rank % gpu_count
                    assigned_device = f"cuda:{assigned_idx}"
                else:
                    assigned_device = (
                        f"cuda:0..{gpu_count - 1}" if gpu_count > 1 else "cuda:0"
                    )
    except Exception:
        pass

    return {
        "CUDA_VISIBLE_DEVICES": cuda_visible,
        "use_gpu": use_gpu,
        "gpu_count": gpu_count,
        "gpu_devices": gpu_devices,
        "distributed": distributed,
        "world_size": world_size,
        "local_rank": local_rank,
        "process_device_mapping": {
            "pid": os.getpid(),
            "rank": local_rank,
            "local_rank": local_rank,
            "device": assigned_device,
        },
    }


def _infer_preprocessing_config(expanded_datasets: Mapping[str, Any]) -> Dict[str, Any]:
    """Document effective point cloud preprocessing parameters used by PCN/PCNv2."""
    sample_split = (
        expanded_datasets.get("train")
        or expanded_datasets.get("val")
        or expanded_datasets.get("test")
        or {}
    )
    dataset_name = sample_split.get("NAME") if isinstance(sample_split, Mapping) else None
    n_points = sample_split.get("N_POINTS") if isinstance(sample_split, Mapping) else None

    preprocessing: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "input_num_points": 2048,
        "complete_num_points": n_points,
        "coordinate_normalization": "raw_dataset_coordinates_preserved",
    }
    if dataset_name in ("PCN", "PCNv2"):
        preprocessing["train_transforms"] = [
            {"type": "RandomSamplePoints", "n_points": 2048, "padding": "zero"},
            {"type": "RandomMirrorPoints"},
            {"type": "ToTensor"},
        ]
        preprocessing["eval_transforms"] = [
            {"type": "DeterministicSamplePoints", "n_points": 2048, "padding": "zero"},
            {"type": "ToTensor"},
        ]
    return preprocessing


def build_effective_config(args: Any, config: Any) -> Dict[str, Any]:
    """Build a self-contained effective configuration dictionary with expanded ``_base_``."""
    expanded = _merge_base_and_others(config)
    if not isinstance(expanded, dict):
        expanded = {}

    datasets_section = expanded.get("dataset", {})
    if not isinstance(datasets_section, Mapping):
        datasets_section = {}

    seed = 0 if getattr(args, "seed", None) is None else int(args.seed)
    save_freq = int(getattr(args, "save_freq", 0))
    save_val_pc = bool(getattr(args, "save_val_pc", False))
    val_freq = int(getattr(args, "val_freq", 1))
    experiment_path = os.path.abspath(str(getattr(args, "experiment_path", ".")))
    tfboard_path = os.path.abspath(str(getattr(args, "tfboard_path", "")))
    artifacts_dir = os.path.join(experiment_path, "artifacts")

    effective: Dict[str, Any] = dict(expanded)
    effective["experiment_path"] = experiment_path
    effective["tfboard_path"] = tfboard_path
    effective["artifacts_dir"] = artifacts_dir
    effective["config_source"] = os.path.abspath(str(getattr(args, "config", ""))) if getattr(args, "config", None) else None
    effective["preprocessing"] = _infer_preprocessing_config(datasets_section)
    effective["save_freq"] = save_freq
    effective["save_val_pc"] = save_val_pc
    effective["val_freq"] = val_freq
    effective["seed"] = seed
    effective["deterministic"] = bool(getattr(args, "deterministic", False))
    effective["num_workers"] = int(getattr(args, "num_workers", 0))
    effective["cli_argv"] = list(sys.argv)
    effective["cli_args"] = _to_jsonable(vars(args))
    effective["hardware"] = _collect_hardware_info(args)
    return effective


def _run_git(cmd: List[str], cwd: Path) -> Tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["git", *cmd],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip()
        return False, proc.stderr.strip()
    except Exception as exc:
        return False, str(exc)


def _create_source_snapshot(source_root: Path, snapshot_dir: Path, git_root: Optional[Path]) -> None:
    """Copy tracked/working source files into ``artifacts/source_snapshot`` safely."""
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir, ignore_errors=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    resolved_snapshot = snapshot_dir.resolve()

    for root, dirnames, filenames in os.walk(source_root):
        root_path = Path(root)
        # Prevent walking into skipped dirs or recursively into snapshot_dir itself.
        kept_dirs: List[str] = []
        for d in dirnames:
            if d in SNAPSHOT_SKIP_DIRS:
                continue
            cand = (root_path / d).resolve()
            if cand == resolved_snapshot or resolved_snapshot in cand.parents:
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in filenames:
            src_file = root_path / fname
            if src_file.suffix.lower() not in SNAPSHOT_ALLOWED_EXTS:
                continue
            try:
                if src_file.stat().st_size > 2 * 1024 * 1024:
                    continue
            except OSError:
                continue
            rel_path = src_file.relative_to(source_root)
            dst_file = snapshot_dir / rel_path
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)

    if git_root is not None:
        ok_diff, diff_text = _run_git(["diff", "HEAD"], git_root)
        if ok_diff and diff_text:
            _atomic_write_text(snapshot_dir / "git_diff.patch", diff_text + "\n")
        ok_status, status_text = _run_git(["status", "--short"], git_root)
        if ok_status and status_text:
            _atomic_write_text(snapshot_dir / "git_status.txt", status_text + "\n")


def inspect_git_and_snapshot(
    artifacts_dir: str | Path,
    search_root: Optional[str | Path] = None,
) -> Tuple[str, Optional[bool], Optional[str]]:
    """Return ``(code_revision, working_tree_dirty, source_snapshot_path)``."""
    artifacts_path = Path(artifacts_dir)
    cwd = Path(search_root) if search_root is not None else Path(__file__).resolve().parent.parent

    ok_top, top_str = _run_git(["rev-parse", "--show-toplevel"], cwd)
    if not ok_top or not top_str:
        return "unknown", None, None

    git_root = Path(top_str)
    ok_rev, rev_str = _run_git(["rev-parse", "HEAD"], git_root)
    code_revision = rev_str if ok_rev and rev_str else "unknown"

    ok_status, status_str = _run_git(["status", "--porcelain"], git_root)
    if not ok_status:
        return code_revision, None, None

    dirty = bool(status_str.strip())
    if not dirty:
        return code_revision, False, None

    snapshot_dir = artifacts_path / "source_snapshot"
    # Prefer snapshotting the code directory (e.g., PoinTr) when inside a parent repo,
    # falling back to git_root if cwd is the repo root itself.
    source_root = cwd if cwd.exists() else git_root
    _create_source_snapshot(source_root, snapshot_dir, git_root)
    return code_revision, True, "source_snapshot"


def export_run_json(
    args: Any,
    config: Any,
    artifacts_dir: str | Path,
    search_root: Optional[str | Path] = None,
) -> Path:
    """Export ``<experiment_path>/artifacts/run.json`` matching ``dev/templates/run.json``."""
    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    effective_config = build_effective_config(args, config)
    datasets_section = effective_config.get("dataset", {})
    dataset_root = _infer_dataset_root(datasets_section if isinstance(datasets_section, Mapping) else {})
    code_revision, working_tree_dirty, source_snapshot_path = inspect_git_and_snapshot(
        artifacts_path, search_root=search_root
    )

    save_val_pc = bool(getattr(args, "save_val_pc", False))
    seed = 0 if getattr(args, "seed", None) is None else int(args.seed)

    payload = {
        "run_id": str(getattr(args, "exp_name", "default")),
        "seed": seed,
        "code_revision": code_revision,
        "working_tree_dirty": working_tree_dirty,
        "source_snapshot_path": source_snapshot_path,
        "dataset_root": dataset_root,
        "model_config_path": "model_config.json",
        "metric_conventions_path": "metric_conventions.json",
        "effective_config": effective_config,
        "save_policy": {
            "validation_metrics": "every_validation",
            "validation_images": "none",
            "validation_pointclouds": "every_validation" if save_val_pc else "none",
            "test_metrics": "all_samples_final_test",
            "test_pointclouds": "all_samples_final_test",
            "test_images": "selected_cases_final_test",
            "local_error_arrays_and_images": "selected_cases_offline_after_final_test",
        },
        "case_selection": {
            "metric": "cd_l1_raw",
            "scope": "split",
            "success_direction": "asc",
            "failure_direction": "desc",
            "count_per_group": 5,
            "tie_break_fields": ["taxonomy_id", "model_id", "view_id"],
        },
    }

    run_json_path = artifacts_path / "run.json"
    _atomic_write_json(run_json_path, payload)
    return run_json_path


class ModelConfigRegistry:
    """Maintain ``<experiment_path>/artifacts/model_config.json`` and archived checkpoints."""

    def __init__(self, artifacts_dir: str | Path, run_id: str, model_config: Any):
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.artifacts_dir / "model_config.json"
        self.run_id = str(run_id)
        self.model = _merge_base_and_others(model_config)
        self.checkpoints: List[Dict[str, Any]] = []
        self._load_existing_checkpoints()
        self.save()

    def _load_existing_checkpoints(self) -> None:
        if not self.path.exists():
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            existing = data.get("checkpoints", [])
            if isinstance(existing, list):
                cleaned: List[Dict[str, Any]] = []
                for item in existing:
                    if not isinstance(item, Mapping):
                        continue
                    ckpt_path = item.get("path")
                    role = item.get("role")
                    epoch = item.get("epoch")
                    if isinstance(ckpt_path, str) and role in ("best", "last", "epoch"):
                        cleaned.append(
                            {
                                "path": ckpt_path.replace("\\", "/"),
                                "epoch": int(epoch) if epoch is not None else None,
                                "role": role,
                            }
                        )
                self.checkpoints = cleaned
        except Exception:
            self.checkpoints = []

    def register_checkpoint(self, ckpt_path: str | Path, epoch: int, role: str) -> Dict[str, Any]:
        """Register or update a checkpoint entry using a path relative to ``artifacts/``."""
        if role not in ("best", "last", "epoch"):
            raise ValueError(f"Invalid checkpoint role: {role!r}")

        ckpt_str = str(ckpt_path)
        if os.path.isabs(ckpt_str):
            rel_path = to_posix_relpath(ckpt_str, self.artifacts_dir)
        else:
            rel_path = ckpt_str.replace("\\", "/")

        entry = {
            "path": rel_path,
            "epoch": int(epoch),
            "role": role,
        }

        updated = False
        for idx, item in enumerate(self.checkpoints):
            if item.get("path") == rel_path:
                self.checkpoints[idx] = entry
                updated = True
                break
        if not updated:
            self.checkpoints.append(entry)
        self.save()
        return entry

    def archive_checkpoint(
        self,
        src_ckpt_path: str | Path,
        epoch: int,
        role: str = "epoch",
    ) -> str:
        """Copy a checkpoint to ``artifacts/checkpoints/epoch_<epoch:03d>.pth`` and register it."""
        src = Path(src_ckpt_path)
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint not found for archiving: {src}")
        safe_epoch = max(0, int(epoch))
        dst_dir = self.artifacts_dir / "checkpoints"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"epoch_{safe_epoch:03d}.pth"
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        rel_path = f"checkpoints/epoch_{safe_epoch:03d}.pth"
        self.register_checkpoint(rel_path, safe_epoch, role=role)
        return rel_path

    def save(self) -> Path:
        payload = {
            "run_id": self.run_id,
            "model": self.model,
            "checkpoints": self.checkpoints,
        }
        _atomic_write_json(self.path, payload)
        return self.path


def record_training_history(
    artifacts_dir: str | Path,
    run_id: str,
    epoch: int,
    sample_count: int,
    coarse_loss_raw: float,
    fine_loss_raw: float,
    total_loss_raw: float,
    learning_rate: float,
    fine_loss_weight_start: Optional[float] = None,
    fine_loss_weight_end: Optional[float] = None,
) -> Path:
    """Append or overwrite one epoch row in ``artifacts/training_history.csv``.

    When resuming training, an existing row with the same ``epoch`` is replaced
    instead of duplicated. Fine-loss weights are the first/last batch values;
    total_loss_raw is the epoch mean of the weighted training objective.
    """
    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    csv_path = artifacts_path / "training_history.csv"

    rows_by_epoch: Dict[int, Dict[str, Any]] = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row or row.get("epoch") in (None, ""):
                    continue
                try:
                    ep = int(row["epoch"])
                except ValueError:
                    continue
                rows_by_epoch[ep] = {field: row.get(field, "") for field in TRAINING_HISTORY_FIELDS}

    epoch_int = int(epoch)
    rows_by_epoch[epoch_int] = {
        "run_id": str(run_id),
        "epoch": str(epoch_int),
        "sample_count": str(int(sample_count)),
        "coarse_loss_raw": repr(float(coarse_loss_raw)),
        "fine_loss_raw": repr(float(fine_loss_raw)),
        "total_loss_raw": repr(float(total_loss_raw)),
        "learning_rate": repr(float(learning_rate)),
        "fine_loss_weight_start": "" if fine_loss_weight_start is None else repr(float(fine_loss_weight_start)),
        "fine_loss_weight_end": "" if fine_loss_weight_end is None else repr(float(fine_loss_weight_end)),
    }

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=TRAINING_HISTORY_FIELDS, lineterminator="\n")
    writer.writeheader()
    for ep in sorted(rows_by_epoch.keys()):
        writer.writerow(rows_by_epoch[ep])
    _atomic_write_text(csv_path, buf.getvalue())
    return csv_path


def initialize_experiment_artifacts(
    args: Any,
    config: Any,
    search_root: Optional[str | Path] = None,
) -> Optional[ModelConfigRegistry]:
    """Create ``artifacts/``, export ``run.json``, and initialize ``model_config.json`` on rank 0."""
    if int(getattr(args, "local_rank", 0)) != 0:
        return None
    artifacts_dir = Path(getattr(args, "experiment_path", ".")) / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    export_run_json(args, config, artifacts_dir, search_root=search_root)
    model_cfg = config.get("model") if isinstance(config, Mapping) else getattr(config, "model", {})
    registry = ModelConfigRegistry(
        artifacts_dir=artifacts_dir,
        run_id=str(getattr(args, "exp_name", "default")),
        model_config=model_cfg,
    )
    return registry
