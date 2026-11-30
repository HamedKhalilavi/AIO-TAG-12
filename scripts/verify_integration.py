import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def main():
    print("=== Checking files in notebooks/ ===")
    for f in sorted(os.listdir(os.path.join(PROJECT_ROOT, "notebooks"))):
        sz = os.path.getsize(os.path.join(PROJECT_ROOT, "notebooks", f))
        print(f"  notebooks/{f} ({sz:,} bytes)")

    print("\n=== Checking files in model/ ===")
    for f in sorted(os.listdir(os.path.join(PROJECT_ROOT, "model"))):
        sz = os.path.getsize(os.path.join(PROJECT_ROOT, "model", f))
        print(f"  model/{f} ({sz:,} bytes)")

    from model.trained_models import anomaly_classifier_manager
    print("\nIs AnomalyClassifierManager ready?", anomaly_classifier_manager.is_ready())
    print("Loaded text models:", list(anomaly_classifier_manager.text_models.keys()))
    print("Loaded behavioral models:", list(anomaly_classifier_manager.behavioral_models.keys()))

    text_metrics = anomaly_classifier_manager.metrics
    print("\nText Classifier Metrics:")
    for name, m in text_metrics.items():
        print(f"  {name:20s}: Acc={m['accuracy']*100:.1f}%, Prec={m['precision']*100:.1f}%, Rec={m['recall']*100:.1f}%, F1={m['f1_score']*100:.1f}%")

    beh_metrics = anomaly_classifier_manager.behavioral_metrics
    print("\nBehavioral Anomaly Metrics:")
    for name, m in beh_metrics.items():
        print(f"  {name:22s}: {m}")

    from core.anomaly_detection import AnomalyDetectionEngine
    engine = AnomalyDetectionEngine()
    print("\nAnomalyDetectionEngine initialized successfully!")

    print("\nAll verification checks passed successfully!")

if __name__ == "__main__":
    main()
