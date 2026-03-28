# privacy.py
import numpy as np
from utils.logger import logger


def apply_laplace(X, epsilon=1.0):
    if epsilon <= 0:
        raise ValueError('Epsilon must be > 0')
    logger.info(f"Applying Laplace noise with epsilon={epsilon}")
    sensitivity = 1.0
    scale = sensitivity / epsilon
    noise = np.random.laplace(loc=0.0, scale=scale, size=X.shape)
    return X + noise


def compute_privacy_metric(X_real, X_private):
    dist = np.mean(np.abs(X_real - X_private))
    return {
        'mean_absolute_difference': float(dist)
    }
