# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(ROOT, "models"))
TRACES = os.environ.get("TRACES_DIR", os.path.join(ROOT, "traces"))


def model_dir(path):
    if os.path.isdir(path): return path
    return os.path.join(MODELS_DIR, os.path.basename(path.rstrip("/")))


def trace(model, task):
    return os.path.join(TRACES, os.path.basename(str(model).rstrip("/")), f"{task}.jsonl.gz")
