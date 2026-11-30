import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.trained_models import anomaly_classifier_manager

def main():
    print("Training models on dataset...")
    metrics_pkg = anomaly_classifier_manager.train_all_models()
    text_metrics = metrics_pkg.get("text_models", {})
    beh_metrics = metrics_pkg.get("behavioral_models", {})

    print("\n=== Supervised Text Classifiers ===")
    for model_name, m in text_metrics.items():
        print(f"\nModel: {model_name}")
        print(f"  Accuracy:  {m['accuracy']*100:.2f}%")
        print(f"  Precision: {m['precision']*100:.2f}%")
        print(f"  Recall:    {m['recall']*100:.2f}%")
        print(f"  F1-Score:  {m['f1_score']*100:.2f}%")
        print(f"  Confusion Matrix: {m['confusion_matrix']}")

    print("\n=== Behavioral Anomaly Detectors ===")
    for model_name, m in beh_metrics.items():
        print(f"\nModel: {model_name}")
        for k, v in m.items():
            print(f"  {k}: {v}")

    print("\nSaved artifacts in model/ directory:")
    model_dir = os.path.join(PROJECT_ROOT, "model")
    for f in sorted(os.listdir(model_dir)):
        if f.endswith(".joblib"):
            sz = os.path.getsize(os.path.join(model_dir, f))
            print(f"  - model/{f} ({sz:,} bytes)")

if __name__ == "__main__":
    main()
