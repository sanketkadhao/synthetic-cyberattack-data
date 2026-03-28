# distribution.py
import numpy as np
import os
import json
from utils.config import PROCESSED_DIR, OUTPUT_DIR


def get_feature_histograms(bins=30):
    X_test = np.load(os.path.join(PROCESSED_DIR, 'test_X.npy'))
    hist, edges = np.histogram(X_test.ravel(), bins=bins)

    output = {
        'real': {'bins': edges.tolist(), 'counts': hist.tolist()}
    }

    if os.path.exists(os.path.join(OUTPUT_DIR, 'synthetic_data.npy')):
        synth = np.load(os.path.join(OUTPUT_DIR, 'synthetic_data.npy'))
        hist, _ = np.histogram(synth.ravel(), bins=edges)
        output['gan'] = {'bins': edges.tolist(), 'counts': hist.tolist()}

    for f in os.listdir(OUTPUT_DIR):
        if f.startswith('synthetic_private_e') and f.endswith('.npy'):
            eps = f.split('synthetic_private_e')[1].replace('.npy', '')
            private = np.load(os.path.join(OUTPUT_DIR, f))
            hist, _ = np.histogram(private.ravel(), bins=edges)
            output[f'private_e_{eps}'] = {'bins': edges.tolist(), 'counts': hist.tolist()}

    with open(os.path.join(OUTPUT_DIR, 'distribution_data.json'), 'w') as fh:
        json.dump(output, fh)

    return output


if __name__ == '__main__':
    print(json.dumps(get_feature_histograms(), indent=2))
