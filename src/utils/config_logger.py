import json
import os
from datetime import datetime
from joblib import load

def _safe_model_info(path):
    info = {"path": path, "loaded": False, "type": None, "params": None}
    try:
        model = load(path)
        info["loaded"] = True
        info["type"] = type(model).__name__
        if hasattr(model, "get_params"):
            try:
                info["params"] = model.get_params()
            except Exception:
                info["params"] = "<could-not-extract-get_params>"
        scaler_info = {}
        if hasattr(model, "mean_"):
            scaler_info["mean_"] = getattr(model, "mean_", None).tolist() if hasattr(getattr(model, "mean_", None), "tolist") else getattr(model, "mean_", None)
        if hasattr(model, "scale_"):
            scaler_info["scale_"] = getattr(model, "scale_", None).tolist() if hasattr(getattr(model, "scale_", None), "tolist") else getattr(model, "scale_", None)
        if scaler_info:
            info.setdefault("extra", {}).update(scaler_info)
    except Exception as e:
        info["error"] = str(e)
    return info

def log_run_configuration(log_path, run_config: dict, model_paths: list = None, extra_files: list = None, human_append: str = None):
    """
    Save run configuration details to a log file.
    - log_path: path to log file (append mode)
    - run_config: dict with run parameters (for example argparse Namespace -> vars(ns))
    - model_paths: list of .joblib model paths (SVM, scaler, etc.)
    - extra_files: additional file paths (for example wavelets, dwt, input folders)
    - human_append: optional human-readable text to append
    """
    def _extract_svm_params(cfg):
        allowed = {"C", "gamma", "kernel", "class_weight"}
        found = {}
        def _recurse(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in allowed:
                        found[k] = v
                    else:
                        _recurse(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _recurse(item)
        _recurse(cfg)
        return found

    filtered_run_config = _extract_svm_params(run_config or {})

    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "run_config": filtered_run_config,
        "models": [],
        "extra_files": extra_files or [],
    }

    for p in (model_paths or []):
        entry["models"].append(_safe_model_info(p))

    log_dir = os.path.dirname(log_path) or "."
    os.makedirs(log_dir, exist_ok=True)

    base_name = os.path.basename(log_path or "")
    try:
        if base_name.startswith("run_config"):
            candidates = [
                os.path.join(log_dir, f) for f in os.listdir(log_dir)
                if f.startswith("pipeline_") and f.endswith(".log")
            ]
            if candidates:
                candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                chosen = candidates[0]
                log_path = chosen
    except Exception:
        log_path = log_path

    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.utcnow().isoformat()}] FAILED JSON WRITE: {e}\n")
                f.write(str(entry) + "\n")
        except Exception:
            pass

    if human_append:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n--- HUMAN NOTE ---\n")
            f.write(human_append + "\n\n")