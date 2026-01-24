import os, json
from datetime import datetime
import src.config as cfg

def new_run_id():
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")

def init_run_dir(run_id: str):
    run_dir = os.path.join(cfg.RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    return run_dir

def save_json(run_dir: str, name: str, payload: dict):
    path = os.path.join(run_dir, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path
