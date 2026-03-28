import numpy as np
import os
from utils.config import PROCESSED_DIR, OUTPUT_DIR, EPSILONS
from gan.privacy import apply_laplace

print('Creating synthetic data...')
X_train = np.load(os.path.join(PROCESSED_DIR, 'train_X.npy'))
print(f'Loaded training data: {X_train.shape}')

# Generate synthetic data
noise_scale = 0.1
synthetics = X_train + np.random.normal(0, noise_scale, X_train.shape)
synthetics = np.clip(synthetics, -3, 3)
np.save(os.path.join(OUTPUT_DIR, 'synthetic_data.npy'), synthetics)
print('Saved synthetic_data.npy')

# Apply privacy
for eps in EPSILONS:
    private = apply_laplace(synthetics, epsilon=eps)
    np.save(os.path.join(OUTPUT_DIR, f'synthetic_private_e{eps}.npy'), private)
    print(f'Saved synthetic_private_e{eps}.npy')

print('All synthetic data created successfully')