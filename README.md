# ML Threat Detection — Privacy-Aware Demo

A small, readable demo of machine-learning-based network threat detection, built around the question from my MSc thesis: how can a detection system protect an organisation without becoming a privacy risk itself?

## What it does
- Generates synthetic network-flow features (no real personal data)
- Trains a PyTorch classifier to flag anomalous flows
- Reports precision/recall and shows which features drove each alert, so a human analyst can audit the decision

## Run
pip install torch scikit-learn
python detect.py

## Why privacy-aware?
This demo deliberately uses aggregate flow statistics only — no payloads, no user identifiers — and measures how much detection quality survives that minimisation.

Author: Usman Saleem — MSc Cyber Security, Bath Spa University (UK)
