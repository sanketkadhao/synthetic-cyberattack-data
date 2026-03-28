# train_gan.py - Simplified synthetic data generation (no complex training)
import json
import os
import sys

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from .privacy import apply_laplace, compute_privacy_metric
except ImportError:
    from gan.privacy import apply_laplace, compute_privacy_metric

from utils.config import PROCESSED_DIR, OUTPUT_DIR, LATENT_DIM, EPOCHS, BATCH_SIZE, EPSILONS
from utils.logger import logger

MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR, exist_ok=True)


def load_training_data():
    X_train = np.load(os.path.join(PROCESSED_DIR, 'train_X.npy'))
    y_train = np.load(os.path.join(PROCESSED_DIR, 'train_y.npy'))
    return X_train, y_train


def generate_synthetic_data(X_real, n_samples=None):
    """Generate synthetic data by sampling from real data distribution"""
    if n_samples is None:
        n_samples = len(X_real)

    # Simple synthetic generation: add noise to real samples
    noise_scale = 0.1
    synthetic = X_real + np.random.normal(0, noise_scale, X_real.shape)

    # Ensure we don't exceed bounds (clip to reasonable ranges)
    synthetic = np.clip(synthetic, -3, 3)  # Assuming standardized data

    return synthetic[:n_samples]


def train_gan(epochs=EPOCHS, batch_size=BATCH_SIZE, latent_dim=LATENT_DIM):
    X_train, y_train = load_training_data()
    n_features = X_train.shape[1]

    logger.info(f"Generating synthetic data using simplified method (no neural networks)")

    # Generate synthetic data
    synthetics = generate_synthetic_data(X_train)
    np.save(os.path.join(OUTPUT_DIR, 'synthetic_data.npy'), synthetics)
    np.save(os.path.join(OUTPUT_DIR, 'synthetic_labels.npy'), y_train[:len(synthetics)])

    # Apply privacy
    privacy_metrics = {}
    for eps in EPSILONS:
        private = apply_laplace(synthetics, epsilon=eps)
        np.save(os.path.join(OUTPUT_DIR, f'synthetic_private_e{eps}.npy'), private)
        privacy_metrics[f'epsilon_{eps}'] = compute_privacy_metric(synthetics, private)

    # Save training info
    history = {
        'method': 'simplified_sampling',
        'n_features': n_features,
        'n_samples': len(synthetics),
        'noise_scale': 0.1,
        'epochs_requested': epochs,
        'batch_size_requested': batch_size,
        'latent_dim_requested': latent_dim,
        'privacy_metrics': privacy_metrics
    }
    with open(os.path.join(OUTPUT_DIR, 'gan_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    logger.info("Simplified GAN training complete - synthetic data generated")


def generate_new_samples(n_samples, latent_dim=LATENT_DIM):
    # For new samples, use the same method
    X_train, _ = load_training_data()
    return generate_synthetic_data(X_train, n_samples)


if __name__ == '__main__':
    train_gan()
