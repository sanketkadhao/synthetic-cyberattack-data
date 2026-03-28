# metrics_export.py
import json
import os
from utils.config import OUTPUT_DIR


def export_metrics():
    metrics_path = os.path.join(OUTPUT_DIR, 'classifier_metrics.json')
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(metrics_path)

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    with open(os.path.join(OUTPUT_DIR, 'metrics_data.json'), 'w') as f:
        json.dump(metrics, f)

    return metrics


if __name__ == '__main__':
    print(json.dumps(export_metrics(), indent=2))
