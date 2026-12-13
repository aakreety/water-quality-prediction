"""Downloader tests: a local HTTP server stands in for the UCI site."""

import functools
import http.server
import threading
import zipfile

import numpy as np
import pytest
import scipy.io

from src.data import load_water_mat
from src.download_data import download


def write_fake_mat(path, n_rows=3, n_tr=20, n_te=10):
    rng = np.random.default_rng(0)

    def cells(n):
        X = np.empty((1, n), dtype=object)
        for s in range(n):
            X[0, s] = rng.random((n_rows, 11))
        return X

    features = np.empty((1, 11), dtype=object)
    for i in range(11):
        features[0, i] = np.array([f"feature {i}"])
    scipy.io.savemat(path, {
        "X_tr": cells(n_tr), "X_te": cells(n_te),
        "Y_tr": rng.random((n_rows, n_tr)), "Y_te": rng.random((n_rows, n_te)),
        "features": features,
    })


@pytest.fixture
def server(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    mat = tmp_path / "water_dataset.mat"
    write_fake_mat(mat)
    # same layout as the UCI zip, including the macOS metadata entry
    with zipfile.ZipFile(site / "dataset.zip", "w") as zf:
        zf.writestr("__MACOSX/._water_dataset.mat", b"junk")
        zf.write(mat, "water_dataset.mat")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_download_extracts_mat_from_zip(server, tmp_path, monkeypatch):
    monkeypatch.setenv("WATER_DATA_URL", f"{server}/dataset.zip")
    dest = download(tmp_path / "data" / "water_dataset.mat")
    X_tr, X_te, Y_tr, Y_te, names = load_water_mat(dest)
    assert X_tr.shape == (1, 20) and Y_te.shape == (3, 10) and len(names) == 11


def test_download_skips_existing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("WATER_DATA_URL", "http://127.0.0.1:9/unreachable.zip")
    dest = tmp_path / "water_dataset.mat"
    dest.write_bytes(b"already here")
    assert download(dest) == dest and dest.read_bytes() == b"already here"


def test_download_failure_explains_manual_step(tmp_path, monkeypatch):
    monkeypatch.setenv("WATER_DATA_URL", "http://127.0.0.1:9/unreachable.zip")
    with pytest.raises(RuntimeError, match="Download it by hand"):
        download(tmp_path / "water_dataset.mat")
