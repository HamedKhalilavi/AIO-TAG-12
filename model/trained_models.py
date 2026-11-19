import os
import joblib
from typing import Any, Optional

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

def save_model(model_obj: Any, model_name: str) -> str:
    """Saves a model or vectorizer to the model directory."""
    path = os.path.join(MODEL_DIR, f"{model_name}.joblib")
    joblib.dump(model_obj, path)
    return path

def load_saved_model(model_name: str) -> Optional[Any]:
    """Loads a serialized model if it exists."""
    path = os.path.join(MODEL_DIR, f"{model_name}.joblib")
    if os.path.exists(path):
        return joblib.load(path)
    return None
