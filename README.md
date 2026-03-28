# Privacy-Preserving Synthetic Cyber-Attack Data Dashboard

Privacy-preserving synthetic cyber-attack data generation and IDS evaluation pipeline built with Python, Express, and Chart.js.

## Overview

This project uses the NSL-KDD intrusion detection dataset to build an end-to-end workflow for:

- preprocessing raw network intrusion data
- generating synthetic cyber-attack samples
- applying differential privacy with multiple epsilon values
- training and evaluating an IDS classifier
- visualizing outputs in a local interactive dashboard

The project is useful for studying the tradeoff between privacy and model utility when working with sensitive cybersecurity datasets.

## Features

- NSL-KDD preprocessing pipeline
- synthetic data generation from processed attack data
- privacy-preserving variants using Laplace noise
- IDS evaluation with a Random Forest classifier
- real vs synthetic vs private metric comparison
- local dashboard with PCA, distribution, status, and insights views

## Project Structure

```text
.
|-- classifier/      # Model training, metrics, evaluation
|-- dashboard/       # Express server and API
|-- data/            # Raw, processed, and generated data
|-- gan/             # Synthetic generation and privacy logic
|-- static/          # Frontend assets
|-- utils/           # Config, logging, preprocessing
|-- visualization/   # JSON export helpers for dashboard charts
|-- package.json
|-- requirements.txt
`-- README.md
```

## Tech Stack

- Python
- NumPy
- Pandas
- scikit-learn
- joblib
- Node.js
- Express
- Chart.js

## Dataset

Place the NSL-KDD dataset files in `data/raw/`:

- `KDDTrain+.txt`
- `KDDTest+.txt`

Raw data, processed arrays, generated outputs, logs, and trained model artifacts are intentionally excluded from Git so the repository stays lightweight and GitHub-friendly.

## Installation

### Python

```bash
pip install -r requirements.txt
```

### Node.js

```bash
npm install
```

## Run Locally

1. Preprocess the raw dataset:

```bash
python -m utils.preprocessing
```

2. Generate synthetic and privacy-preserving datasets:

```bash
python -m gan.train_gan
```

3. Train and evaluate the classifier:

```bash
python -m classifier.evaluate
```

4. Start the dashboard:

```bash
npm start
```

5. Open:

```text
http://localhost:4000
```

## API Endpoints

- `GET /api/pca`
- `GET /api/distribution`
- `GET /api/metrics`
- `GET /api/status`

## Key Files

- `utils/preprocessing.py`: dataset loading, encoding, scaling, and processed output creation
- `gan/train_gan.py`: synthetic sample generation and privacy artifact creation
- `gan/privacy.py`: Laplace noise logic and privacy-difference metric
- `classifier/train.py`: classifier training and evaluation pipeline
- `classifier/evaluate.py`: command-line evaluation entry point
- `dashboard/server.js`: Express app entry point
- `dashboard/routes/api.js`: dashboard API layer
- `static/js/app.js`: frontend chart rendering and dashboard behavior

## Notes

- The current generator is a simplified synthetic-data pipeline, not a full neural GAN implementation.
- Dashboard data depends on generated JSON and NumPy artifacts created by the preprocessing and evaluation steps.
- The repository is set up for local development and academic/demo use.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
