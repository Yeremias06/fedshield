"""Logika FedShield: data sintetis, fitur URL, dan federated learning.

Agregasi model memakai fungsi bawaan Flower (flwr).
Aplikasi ini tidak pernah membuka atau mengunduh URL yang dianalisis.
"""
import ipaddress
from urllib.parse import urlsplit

import numpy as np
from flwr.server.strategy.aggregate import (
    aggregate,
    aggregate_krum,
    aggregate_median,
    aggregate_trimmed_avg,
)

FEATURES = [
    "Panjang URL", "Jumlah titik di host", "Tanda hubung di host",
    "Porsi angka di host", "Host berupa alamat IP", "Ada '@' di alamat",
    "Tanpa HTTPS", "Jumlah subdomain", "Kata mencurigakan", "TLD berisiko",
    "Kedalaman path", "Punycode (xn--)", "Pemendek URL", "Jumlah parameter",
]
KEYWORDS = ("login", "verify", "verifikasi", "secure", "update", "account",
            "akun", "hadiah", "bonus", "konfirmasi", "password")
RISKY_TLDS = ("top", "xyz", "click", "tk", "zip")
SHORTENERS = ("bit.ly", "tinyurl.com", "s.id", "t.co")
SECOND_LEVEL = ("co", "ac", "go", "or", "web", "sch")

AGGREGATORS = ("FedAvg", "Median", "Trimmed Mean", "Krum")
ATTACKS = ("Tidak ada", "Label flipping", "Sign flipping", "Gaussian noise")


# ---------------------------------------------------------------- fitur URL
def extract_features(url: str) -> np.ndarray:
    """Ubah teks URL menjadi vektor fitur berskala 0..1."""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)  # ValueError bila format rusak
    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise ValueError("URL tidak memiliki nama host")

    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False

    labels = host.split(".")
    if labels[0] == "www":
        labels = labels[1:]
    suffix = 2 if len(labels) > 2 and labels[-2] in SECOND_LEVEL else 1
    subdomains = 0 if is_ip else max(len(labels) - suffix - 1, 0)
    lower = url.lower()

    def cap(value, maximum):
        return min(value / maximum, 1.0)

    return np.array([
        cap(len(url), 100),
        cap(host.count("."), 5),
        cap(host.count("-"), 4),
        sum(c.isdigit() for c in host) / len(host),
        float(is_ip),
        float("@" in parts.netloc),
        float(parts.scheme.lower() != "https"),
        cap(subdomains, 4),
        cap(sum(k in lower for k in KEYWORDS), 3),
        float(not is_ip and labels[-1] in RISKY_TLDS),
        cap(len([p for p in parts.path.split("/") if p]), 5),
        float("xn--" in host),
        float(host in SHORTENERS),
        cap(len([q for q in parts.query.split("&") if q]), 5),
    ])


# ------------------------------------------------------------- data sintetis
PHISHING_TYPES = ("ip", "subdomain", "typosquat", "at", "shortener", "punycode")
WORDS = ("toko", "bank", "kampus", "berita", "klinik", "pasar", "data",
         "maju", "sentosa", "nusantara", "digital", "karya")


def _pick(rng, items):
    return items[int(rng.integers(len(items)))]


def _token(rng, n=6):
    return "".join(_pick(rng, "abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(n))


def legit_url(rng) -> str:
    scheme = "https" if rng.random() < 0.93 else "http"
    name = _pick(rng, WORDS) + _pick(rng, WORDS)
    if rng.random() < 0.08:
        name = f"{_pick(rng, WORDS)}-{_pick(rng, WORDS)}"
    host = f"{name}.{_pick(rng, ('com', 'co.id', 'ac.id', 'org', 'id'))}"
    if rng.random() < 0.4:
        host = "www." + host
    elif rng.random() < 0.2:
        host = f"{_pick(rng, ('mail', 'portal', 'blog'))}.{host}"
    path = "".join("/" + _pick(rng, WORDS) for _ in range(int(rng.integers(0, 4))))
    if rng.random() < 0.08:
        path += "/login"
    query = f"?id={int(rng.integers(1000))}" if rng.random() < 0.15 else ""
    return f"{scheme}://{host}{path}{query}"


def phishing_url(rng, kind: str) -> str:
    scheme = "http" if rng.random() < 0.55 else "https"
    brand, key = _pick(rng, WORDS) + _pick(rng, WORDS), _pick(rng, KEYWORDS)
    tld = _pick(rng, RISKY_TLDS) if rng.random() < 0.65 else "com"
    evil = f"{_token(rng)}.{tld}"
    if kind == "ip":  # rentang IP khusus dokumentasi (RFC 5737)
        return f"{scheme}://203.0.113.{int(rng.integers(1, 255))}/{brand}/{key}"
    if kind == "subdomain":
        return f"{scheme}://{brand}.{key}.{_pick(rng, KEYWORDS)}.{evil}/{_token(rng)}"
    if kind == "typosquat":
        return f"{scheme}://{brand}-{key}-{_token(rng, 3)}.{tld}/{key}?session={_token(rng, 16)}"
    if kind == "at":
        return f"{scheme}://{brand}.com@{evil}/{key}"
    if kind == "shortener":
        return f"{scheme}://{_pick(rng, SHORTENERS)}/{_token(rng)}"
    return f"{scheme}://xn--{brand}-{_token(rng, 3)}.{tld}/{key}"


def make_dataset(rng, n, type_probs, noise=0.02):
    """Dataset seimbang (kurang lebih) dengan sedikit label keliru."""
    y = (rng.random(n) < 0.5).astype(float)
    urls = [
        phishing_url(rng, PHISHING_TYPES[rng.choice(len(PHISHING_TYPES), p=type_probs)])
        if label else legit_url(rng)
        for label in y
    ]
    X = np.stack([extract_features(u) for u in urls])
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
        "Recall phishing": float(tp / max(truth.sum(), 1)),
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
    k = len(PHISHING_TYPES)
    # non-IID: tiap organisasi melihat campuran jenis phishing yang berbeda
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
