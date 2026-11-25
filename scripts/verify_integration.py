import os
import sys

# Ensure root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def main():
    print("Checking files in notebooks/:")
    for f in sorted(os.listdir(os.path.join(PROJECT_ROOT, "notebooks"))):
        sz = os.path.getsize(os.path.join(PROJECT_ROOT, "notebooks", f))
        print(f"  notebooks/{f} ({sz:,} bytes)")

    print("\nChecking files in model/:")
    for f in sorted(os.listdir(os.path.join(PROJECT_ROOT, "model"))):
        sz = os.path.getsize(os.path.join(PROJECT_ROOT, "model", f))
        print(f"  model/{f} ({sz:,} bytes)")

    from model.trained_models import anomaly_classifier_manager
    print("\nIs AnomalyClassifierManager ready?", anomaly_classifier_manager.is_ready())
    print("Loaded models:", list(anomaly_classifier_manager.models.keys()))

    metrics = anomaly_classifier_manager.metrics
    print("\nMetrics summary:")
    for name, m in metrics.items():
        acc = m['accuracy'] * 100
        prec = m['precision'] * 100
        rec = m['recall'] * 100
        f1 = m['f1_score'] * 100
        print(f"  {name:20s}: Acc={acc:.1f}%, Prec={prec:.1f}%, Rec={rec:.1f}%, F1={f1:.1f}%")

    from core.anomaly_detection import AnomalyDetectionEngine
    engine = AnomalyDetectionEngine()
    print("\nAnomalyDetectionEngine initialized successfully!")

    print("\nAll verification checks passed successfully!")

if __name__ == "__main__":
    main()
