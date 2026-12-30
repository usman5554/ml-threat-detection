"""Synthetic network-flow data generation.

Privacy note: only aggregate flow statistics are simulated. There are no
payloads, IP addresses, or user identifiers anywhere in this dataset.
"""
import csv

import numpy as np

FEATURES = [
    "duration",
    "bytes_in",
    "bytes_out",
    "packets",
    "distinct_ports",
    "failed_logins",
    "hour_of_day",
    "protocol_tcp",
]


def make_data(n=4000, attack_ratio=0.25, seed=42):
    """Return (X, y): normal flows plus shifted attack flows."""
    rng = np.random.default_rng(seed)
    n_attack = int(n * attack_ratio)
    normal = rng.normal(0, 1, (n, len(FEATURES)))
    attack = rng.normal(0, 1, (n_attack, len(FEATURES)))
    # Attacks touch more ports, fail more logins, and send more bytes out.
    attack[:, FEATURES.index("distinct_ports")] += 3.0
    attack[:, FEATURES.index("failed_logins")] += 2.5
    attack[:, FEATURES.index("bytes_out")] += 2.0
    X = np.vstack([normal, attack]).astype(np.float32)
    y = np.array([0] * n + [1] * n_attack, dtype=np.int64)
    return X, y


def save_csv(path="flows.csv", n=4000, seed=42):
    """Write a generated dataset to CSV for inspection."""
    X, y = make_data(n=n, seed=seed)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURES + ["label"])
        for row, label in zip(X, y):
            writer.writerow([*row, int(label)])
    return path


if __name__ == "__main__":
    X, y = make_data()
    print(f"generated {len(y)} flows ({int(y.sum())} attack, {int((1 - y).sum())} normal)")
    print("features:", ", ".join(FEATURES))
