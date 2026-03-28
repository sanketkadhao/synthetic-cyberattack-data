# evaluate.py
import json
import os
import sys

if __package__ in (None, ''):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from .train import run_evaluations
except ImportError:
    from classifier.train import run_evaluations


def main():
    metrics = run_evaluations()
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
