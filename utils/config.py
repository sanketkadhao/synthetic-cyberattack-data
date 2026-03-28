# config.py
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

DATA_DIR = os.path.join(PROJECT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")

GAN_DIR = os.path.join(PROJECT_DIR, "gan")
CLASSIFIER_DIR = os.path.join(PROJECT_DIR, "classifier")
VIS_DIR = os.path.join(PROJECT_DIR, "visualization")

NSL_KDD_TRAIN = os.path.join(RAW_DIR, "KDDTrain+.txt")
NSL_KDD_TEST = os.path.join(RAW_DIR, "KDDTest+.txt")

BATCH_SIZE = 128
EPOCHS = 60
LATENT_DIM = 32
LEARNING_RATE = 1e-4

EPSILONS = [0.1, 0.5, 1.0]
