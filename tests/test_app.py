from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import core


def accuracy(**kw):
    return core.run_federation(**kw)[0][-1]["Akurasi"]


def test_belajar_tanpa_serangan():
    assert accuracy(attack="Tidak ada", n_attackers=0) > 0.85


@pytest.mark.parametrize("method", ["Median", "Trimmed Mean", "Krum"])
def test_pertahanan_lebih_baik_dari_fedavg(method):
    assert accuracy(method=method) > accuracy(method="FedAvg") + 0.2


def test_statistik_tidak_valid():
    with pytest.raises(ValueError):
        core.scale_features([1, 2, 3])


def test_aplikasi_berjalan():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"),
                            default_timeout=120).run()
    assert not app.exception
    app.button[2].click().run()
    assert not app.exception
