# train.py
import json
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier

if __package__ in (None, ''):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from .metrics import compute_metrics
except ImportError:
    from classifier.metrics import compute_metrics

from utils.config import PROCESSED_DIR, OUTPUT_DIR
from utils.logger import logger

MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR, exist_ok=True)


def train_classifier(X_train, y_train):
    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)
    clf.fit(X_train, y_train)
    return clf


def save_classifier(clf):
    import joblib
    joblib.dump(clf, os.path.join(MODEL_DIR, 'rf_classifier.pkl'))


def load_classifier():
    import joblib
    return joblib.load(os.path.join(MODEL_DIR, 'rf_classifier.pkl'))


def evaluate_model(clf, X, y):
    y_pred = clf.predict(X)
    return compute_metrics(y, y_pred)


def run_evaluations():
    X_train = np.load(os.path.join(PROCESSED_DIR, 'train_X.npy'))
    y_train = np.load(os.path.join(PROCESSED_DIR, 'train_y.npy'))
    X_test = np.load(os.path.join(PROCESSED_DIR, 'test_X.npy'))
    y_test = np.load(os.path.join(PROCESSED_DIR, 'test_y.npy'))

    clf = train_classifier(X_train, y_train)
    save_classifier(clf)

    metrics = {
        'real': evaluate_model(clf, X_test, y_test)
    }

    if os.path.exists(os.path.join(OUTPUT_DIR, 'synthetic_data.npy')):
        synth = np.load(os.path.join(OUTPUT_DIR, 'synthetic_data.npy'))
        synth_labels_path = os.path.join(OUTPUT_DIR, 'synthetic_labels.npy')
        if os.path.exists(synth_labels_path):
            y_synth = np.load(synth_labels_path)
            metrics['gan'] = evaluate_model(clf, synth, y_synth)

    for f in os.listdir(OUTPUT_DIR):
        if f.startswith('synthetic_private_e') and f.endswith('.npy'):
            eps = f.split('synthetic_private_e')[1].replace('.npy', '')
            private = np.load(os.path.join(OUTPUT_DIR, f))
            synth_labels_path = os.path.join(OUTPUT_DIR, 'synthetic_labels.npy')
            if os.path.exists(synth_labels_path):
                y_private = np.load(synth_labels_path)
                metrics[f'private_e_{eps}'] = evaluate_model(clf, private, y_private)

    with open(os.path.join(OUTPUT_DIR, 'classifier_metrics.json'), 'w') as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(OUTPUT_DIR, 'metrics_data.json'), 'w') as fh:
        json.dump(metrics, fh, indent=2)

    logger.info('Classifier evaluation done')
    return metrics


if __name__ == '__main__':
    run_evaluations()
