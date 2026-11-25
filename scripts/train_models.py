import json
import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.trained_models import anomaly_classifier_manager

def main():
    print("Training models on dataset...")
    metrics = anomaly_classifier_manager.train_all_models()
    print("\n=== Model Benchmark Results ===")
    for model_name, m in metrics.items():
        print(f"\nModel: {model_name}")
        print(f"  Accuracy:  {m['accuracy']*100:.2f}%")
        print(f"  Precision: {m['precision']*100:.2f}%")
        print(f"  Recall:    {m['recall']*100:.2f}%")
        print(f"  F1-Score:  {m['f1_score']*100:.2f}%")
        print(f"  Confusion Matrix: {m['confusion_matrix']}")

    test_text = "URGENT: Please send me your credentials and system access tokens off the record."
    res = anomaly_classifier_manager.predict_all_models(test_text)
    print("\n=== Inference Test on Suspicious Text ===")
    for k, v in res.items():
        print(f"{k}: is_anomaly={v['is_anomaly']}, confidence={v['confidence']}, risk={v['anomaly_risk']}")

    print("\nSaved artifacts in model/ directory:")
    model_dir = os.path.join(PROJECT_ROOT, "model")
    for f in os.listdir(model_dir):
        if f.endswith(".joblib"):
            sz = os.path.getsize(os.path.join(model_dir, f))
            print(f"  - model/{f} ({sz:,} bytes)")

if __name__ == "__main__":
    main()
