# pca.py
import numpy as np
import os
import json
from sklearn.decomposition import PCA

from utils.config import OUTPUT_DIR, PROCESSED_DIR


def generate_pca():
    X_test = np.load(os.path.join(PROCESSED_DIR, 'test_X.npy'))
    pca = PCA(n_components=2)
    real_2d = pca.fit_transform(X_test)

    output = {'real': real_2d.tolist()}

    if os.path.exists(os.path.join(OUTPUT_DIR, 'synthetic_data.npy')):
        synth = np.load(os.path.join(OUTPUT_DIR, 'synthetic_data.npy'))
        output['gan'] = pca.transform(synth).tolist()

    for f in os.listdir(OUTPUT_DIR):
        if f.startswith('synthetic_private_e') and f.endswith('.npy'):
            eps = f.split('synthetic_private_e')[1].replace('.npy', '')
            private = np.load(os.path.join(OUTPUT_DIR, f))
            output[f'private_e_{eps}'] = pca.transform(private).tolist()

    with open(os.path.join(OUTPUT_DIR, 'pca_data.json'), 'w') as f:
        json.dump(output, f)

    return output


if __name__ == '__main__':
    print(json.dumps(generate_pca(), indent=2))
