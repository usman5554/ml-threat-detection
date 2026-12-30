# ML Threat Detection — Privacy-Aware Demo

A small, readable demo of machine-learning-based network threat detection, built around the question from my MSc thesis: how can a detection system protect an organisation without becoming a privacy risk itself?

## Features
- Generates synthetic network-flow features — no real personal data, no payloads, no user identifiers
- Trains a PyTorch neural-network classifier (8 → 32 → 16 → 2) to flag anomalous flows
- Uses aggregate flow statistics only: duration, bytes in/out, packets, distinct ports, failed logins, hour of day, protocol
- Reports per-class precision/recall/F1 with scikit-learn so detection quality can be audited
- Fully reproducible: fixed random seeds, runs end-to-end in seconds on CPU

## Tech stack
- Python 3
- PyTorch (neural network)
- scikit-learn (train/test split, classification report)
- NumPy (synthetic data generation)

## Run
```bash
pip install -r requirements.txt
python detect.py
```

## Sample output
Sample run on the built-in synthetic dataset (results vary slightly between runs):

```text
              precision    recall  f1-score   support

      normal       0.99      0.99      0.99      1002
      attack       0.97      0.97      0.97       248

    accuracy                           0.98      1250
   macro avg       0.98      0.98      0.98      1250
weighted avg       0.98      0.98      0.98      1250
```

The model detects roughly **97% of attack flows** (attack recall ≈ 0.97) while keeping false alarms low — using only aggregate statistics, with no payload inspection.

## Why privacy-aware?
This demo deliberately uses aggregate flow statistics only — no payloads, no user identifiers — and measures how much detection quality survives that minimisation. That trade-off between detection quality, privacy, and auditability is the core of my MSc research direction in trustworthy AI for cybersecurity.

## Roadmap
- [ ] Evaluate on a public flow dataset (e.g. CIC-IDS2017) alongside the synthetic data
- [ ] Add feature-attribution output so each alert shows which signals drove it
- [ ] Compare privacy levels: measure accuracy as features are progressively removed
- [ ] Add a confusion-matrix plot and ROC curve to the output
- [ ] Package as a small CLI with configurable thresholds

Author: Usman Saleem — MSc Cyber Security, Bath Spa University (UK)
