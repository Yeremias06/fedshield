"""Logika FedGuard: data pemain sintetis dan federated learning anti-cheat.

Agregasi model memakai fungsi bawaan Flower (flwr).
"""
import numpy as np
from flwr.server.strategy.aggregate import (
    aggregate,
    aggregate_krum,
    aggregate_median,
    aggregate_trimmed_avg,
)

# (nama, nilai acuan pemain biasa, rentang skala, minimum, maksimum, desimal)
STATS = (
    ("Akurasi tembakan (%)", 22, 12, 0, 100, 0),
    ("Rasio headshot (%)", 18, 12, 0, 100, 0),
    ("Waktu reaksi (ms)", 260, 70, 20, 600, 0),
    ("Kecepatan snap bidikan (derajat/detik)", 250, 150, 0, 1500, 0),
    ("Rasio kill/death", 1.1, 0.8, 0, 15, 1),
    ("Kill menembus dinding (%)", 4, 5, 0, 100, 0),
    ("Membidik musuh tak terlihat (%)", 8, 7, 0, 100, 0),
    ("Kecepatan gerak (x normal)", 1.0, 0.12, 0.5, 3.0, 2),
    ("Konsistensi kontrol recoil (%)", 50, 18, 0, 100, 0),
    ("Laporan pemain lain per match", 0.4, 0.8, 0, 10, 1),
)
FEATURES = [s[0] for s in STATS]

AGGREGATORS = ("FedAvg", "Median", "Trimmed Mean", "Krum")
ATTACKS = ("Tidak ada", "Label flipping", "Sign flipping", "Gaussian noise")


# ---------------------------------------------------------------- fitur
def scale_features(raw) -> np.ndarray:
    """Selisih dari pemain biasa. Skala tetap, tidak dihitung dari data klien."""
    raw = np.asarray(raw, dtype=float)
    if raw.shape[-1] != len(STATS) or not np.all(np.isfinite(raw)):
        raise ValueError("Statistik pemain tidak valid")
    reference = np.array([s[1] for s in STATS], dtype=float)
    spread = np.array([s[2] for s in STATS], dtype=float)
    return np.clip((raw - reference) / spread, -4, 6)


# ------------------------------------------------------------- data sintetis
CHEAT_TYPES = ("aimbot", "wallhack", "speedhack", "triggerbot", "no-recoil")
NORMAL_STD = (7, 7, 45, 90, 0.45, 3, 4, 0.04, 12, 0.5)
# nilai rata-rata statistik yang berubah akibat tiap cheat: {indeks: (mean, std)}
PROFILES = {
    "aimbot": {0: (55, 12), 1: (58, 14), 2: (130, 40), 3: (800, 180),
               4: (3.5, 1.2), 9: (2.0, 1.1)},
    "wallhack": {4: (2.6, 0.9), 5: (22, 8), 6: (38, 10), 9: (1.8, 1.0)},
    "speedhack": {7: (1.45, 0.17), 4: (2.0, 0.8), 9: (2.2, 1.1)},
    "triggerbot": {0: (42, 10), 2: (95, 30), 4: (2.4, 0.8), 9: (1.4, 0.9)},
    "no-recoil": {0: (38, 9), 8: (92, 5), 4: (2.2, 0.8), 9: (1.4, 0.9)},
}
# pemain jago: statistiknya tinggi tetapi bukan cheater
PRO = {0: (34, 7), 1: (32, 8), 2: (200, 30), 3: (420, 90), 4: (2.2, 0.7),
       8: (68, 8), 9: (0.8, 0.7)}


def player_stats(rng, profile=None):
    mean = np.array([s[1] for s in STATS], dtype=float)
    std = np.array(NORMAL_STD, dtype=float)
    for index, (m, s) in (profile or {}).items():
        mean[index], std[index] = m, s
    low = [s[3] for s in STATS]
    high = [s[4] for s in STATS]
    return np.clip(rng.normal(mean, std), low, high)


def make_dataset(rng, n, type_probs, noise=0.02):
    """Dataset kira-kira seimbang dengan sedikit label keliru."""
    y = (rng.random(n) < 0.5).astype(float)
    rows = []
    for label in y:
        if label:
            profile = PROFILES[CHEAT_TYPES[rng.choice(len(CHEAT_TYPES), p=type_probs)]]
        else:
            profile = PRO if rng.random() < 0.1 else None
        rows.append(player_stats(rng, profile))
    X = scale_features(np.stack(rows))
    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]
    return X, y


# ------------------------------------------------------- federated learning
def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def predict_proba(params, X):
    w, b = params
    return _sigmoid(X @ w + b[0])


def local_train(params, X, y, epochs, lr):
    """Regresi logistik dengan gradient descent di sisi klien."""
    w, b = params[0].copy(), params[1].copy()
    for _ in range(epochs):
        error = predict_proba([w, b], X) - y
        w -= lr * (X.T @ error / len(y) + 0.001 * w)
        b -= lr * error.mean()
    return [w, b]


def evaluate(params, X, y):
    pred = predict_proba(params, X) >= 0.5
    truth = y == 1
    tp, fp = np.sum(pred & truth), np.sum(pred & ~truth)
    return {
        "Akurasi": float(np.mean(pred == truth)),
        "Recall cheater": float(tp / max(truth.sum(), 1)),
        "Presisi": float(tp / max(pred.sum(), 1)),
        "False positive rate": float(fp / max((~truth).sum(), 1)),
    }


def max_attackers(n_clients: int) -> int:
    """Krum mensyaratkan n >= 2f + 3."""
    return (n_clients - 3) // 2


def server_aggregate(results, method, f):
    n = len(results)
    if method == "FedAvg":
        return aggregate(results)
    if method == "Median":
        return aggregate_median(results)
    if method == "Trimmed Mean":
        # +0.5 mencegah pembulatan ke bawah; buang f nilai di tiap ujung
        return aggregate_trimmed_avg(results, (f + 0.5) / n if f else 0.0)
    if method == "Krum":
        return aggregate_krum(results, num_malicious=f, to_keep=0)
    raise ValueError(f"Metode tidak dikenal: {method}")


def run_federation(n_clients=10, n_attackers=3, attack="Sign flipping",
                   method="FedAvg", tolerated=3, rounds=20, local_epochs=5,
                   lr=0.5, scale=4.0, samples=300, seed=42):
    """Jalankan simulasi. Hasil: riwayat metrik per ronde dan model akhir."""
    if not 0 <= n_attackers <= max_attackers(n_clients):
        raise ValueError("Jumlah penyerang di luar batas")
    if not 0 <= tolerated <= max_attackers(n_clients):
        raise ValueError("Toleransi server di luar batas")
    if attack not in ATTACKS:
        raise ValueError(f"Serangan tidak dikenal: {attack}")

    rng = np.random.default_rng(seed)
    k = len(CHEAT_TYPES)
    # non-IID: tiap server melihat campuran jenis cheat yang berbeda
    clients = [make_dataset(rng, samples, rng.dirichlet(np.full(k, 0.7)))
               for _ in range(n_clients)]
    X_test, y_test = make_dataset(rng, 2000, np.full(k, 1 / k), noise=0.0)
    attackers = set(range(n_attackers)) if attack != "Tidak ada" else set()

    params = [np.zeros(len(FEATURES)), np.zeros(1)]
    history = []
    for r in range(1, rounds + 1):
        results = []
        for cid, (X, y) in enumerate(clients):
            bad = cid in attackers
            if bad and attack == "Label flipping":
                y = 1 - y
            update = local_train(params, X, y, local_epochs, lr)
            if bad and attack == "Sign flipping":
                update = [g - scale * (u - g) for g, u in zip(params, update)]
            elif bad and attack == "Gaussian noise":
                update = [g + rng.normal(0, scale, g.shape) for g in params]
            results.append((update, len(y)))
        params = server_aggregate(results, method, tolerated)
        history.append({"Ronde": r, **evaluate(params, X_test, y_test)})
    return history, params
