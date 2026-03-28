# Privacy-Preserving Synthetic Cyber-Attack Data Generation using GANs and Differential Privacy

## Overview
This final-year project uses NSL-KDD cyber-attack dataset to build a full ML pipeline that:
- Preprocesses data
- Trains a GAN for synthetic data
- Applies differential privacy (Laplace noise)
- Trains an IDS classifier (Random Forest)
- Compares real vs synthetic vs private data
- Visualizes with an interactive dashboard (Express + Chart.js)

## Folder Structure
```
gan-ids-project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── outputs/
├── gan/
├── classifier/
├── visualization/
├── dashboard/
├── static/
└── utils/
```

## Setup
1. Install Python dependencies:
   ```bash
   pip install numpy pandas scikit-learn joblib
   ```
2. Install Node dependencies:
   ```bash
   npm install
   ```

## Data
Place NSL-KDD files in `data/raw/`:
- `KDDTrain+.txt`
- `KDDTest+.txt`

Generated arrays, trained models, logs, and dashboard output files are intentionally ignored by Git so the repository stays lightweight for GitHub.

## Run Order
1. Preprocess:
   ```bash
   python -m utils.preprocessing
   ```
2. Train GAN:
   ```bash
   python -m gan.train_gan
   ```
3. Train and evaluate classifier:
   ```bash
   python -m classifier.train
   python -m classifier.evaluate
   ```
4. Start dashboard:
   ```bash
   node dashboard/server.js
   ```
5. Open `http://localhost:4000` in browser.

## API Endpoints
- `GET /api/pca`
- `GET /api/distribution`
- `GET /api/metrics`
- `GET /api/status`

## Advanced features
- Synthetic sample generation in `gan/train_gan.py`
- Privacy module in `gan/privacy.py`
- Configurable epsilon values in `utils/config.py`
- Logging to `logs/`
- Model persistence in `data/outputs/models`
- Dashboard insights and metric switching in `static/js/app.js`
