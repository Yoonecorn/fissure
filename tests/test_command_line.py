"""What the command line writes, which matrix it takes, and what it says when it can't go on."""

from __future__ import annotations

import csv
import gzip
import os
import subprocess
import sys

import numpy as np
import pytest

import fissure
from fissure import Fissure
from fissure.__main__ import main


def _two(seed=0, n=60, d=6, apart=9.0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(0.0, 1.0, (n, d)), rng.normal(apart, 1.0, (n, d))]).astype(np.float32)


@pytest.fixture
def table(tmp_path):
    np.save(tmp_path / "in.npy", _two())
    return str(tmp_path / "in.npy")


@pytest.mark.parametrize("name", ["out.tsv", "out.csv", "OUT.TSV.GZ", "out.csv.gz", "out.txt", "out.v2.tsv.gz"])
def test_the_name_of_the_output_decides_its_format(tmp_path, table, name):
    path = tmp_path / "new folder" / name
    assert main([table, "--device", "cpu", "-o", str(path)]) == 0
    packed = name.lower().endswith(".gz")
    assert (path.read_bytes()[:2] == b"\x1f\x8b") == packed
    with (gzip.open if packed else open)(path, "rt", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file, delimiter="," if ".csv" in name else "\t"))
    assert rows[0] == ["index", "cluster"]
    np.testing.assert_array_equal(np.array(rows[1:], int), np.c_[np.arange(120), Fissure("cpu").fit(_two()).labels_])


@pytest.mark.parametrize("name", ["out.json", "out", "out.gz", "out.npy.gz", "out.tsv.zip"])
def test_an_unknown_output_is_refused_before_the_fit(tmp_path, table, name, monkeypatch, capsys):
    monkeypatch.setattr(Fissure, "fit", lambda *_: pytest.fail("fitted first"))
    assert main([table, "-o", str(tmp_path / name)]) == 2
    assert "Unknown output format" in capsys.readouterr().err and not (tmp_path / name).exists()


@pytest.mark.skipif(not os.path.exists("/dev/null"), reason="needs a device file")
def test_a_device_takes_the_table(table):
    assert main([table, "--device", "cpu", "-o", "/dev/null"]) == 0


def test_the_matrix_that_was_asked_for_is_taken_or_missed(tmp_path, capsys):
    one = np.random.default_rng(1).normal(size=(120, 6)).astype(np.float32)
    np.savez(tmp_path / "in.npz", X=one, other=_two())
    source, out = str(tmp_path / "in.npz"), str(tmp_path / "out.npy")
    assert main([source, "--device", "cpu", "-o", out]) == 0 and np.load(out).max() == 0
    assert main([source, "--rep", "other", "--device", "cpu", "-o", out]) == 0 and np.load(out).max() == 1
    os.remove(out)
    assert main([source, "--rep", "nonexistent", "-o", out]) == 2
    said = capsys.readouterr().err
    assert "'nonexistent'" in said and "X, other" in said and not os.path.exists(out)
    np.save(tmp_path / "in.npy", one)
    assert main([str(tmp_path / "in.npy"), "--rep", "other", "-o", out]) == 2


@pytest.mark.parametrize("case", ["missing", "not numpy", "nan", "text", "threads", "clusters", "input format", "empty archive"])
def test_a_mistake_gives_one_line_and_no_traceback(tmp_path, table, case, capsys):
    source, more = str(tmp_path / f"{case}.npy"), []
    if case in ("threads", "clusters"):
        source, more = table, ["--threads" if case == "threads" else "--n-clusters", "0"]
    elif case == "not numpy":
        (tmp_path / "not numpy.npy").write_bytes(b"something else")
    elif case == "nan":
        np.save(source, np.where(np.arange(720).reshape(120, 6) == 7, np.nan, _two()))
    elif case == "text":
        np.save(source, np.array([["a", "b"], ["c", "d"]]))
    elif case == "input format":
        source = str(tmp_path / "in.xlsx")
    elif case == "empty archive":
        source = str(tmp_path / "in.npz")
        np.savez(source)
    assert main([source, *more, "-o", str(tmp_path / "out.tsv")]) == 2
    said = capsys.readouterr()
    assert said.err.startswith("fissure: error: ") and said.err.count("\n") == 1 and not said.out


def test_a_reader_that_stops_early_is_no_error(tmp_path):
    np.save(tmp_path / "in.npy", np.zeros((200000, 1), np.float32))
    with subprocess.Popen([sys.executable, "-m", "fissure", str(tmp_path / "in.npy"), "--device", "cpu"], stdout=subprocess.PIPE, stderr=subprocess.PIPE) as run:
        assert run.stdout.readline().strip() == b"index\tcluster"
        run.stdout.close()
        assert run.stderr.read() == b"" and run.wait() == 1


@pytest.mark.parametrize("name", ["gpu", "cuda"])
def test_both_names_of_the_gpu_are_known(table, tmp_path, name, capsys):
    if fissure._BACKEND == "native":
        from fissure._native._device import resolve_device
    else:
        from fissure._knn import resolve_device
    try:
        assert resolve_device(name) == "cuda"
    except (RuntimeError, ImportError):
        assert main([table, "--device", name, "-o", str(tmp_path / "out.tsv")]) == 2
        said = capsys.readouterr().err
        assert "device" in said.lower() or "torch" in said and "Unsupported" not in said
    else:
        assert main([table, "--device", name, "-o", str(tmp_path / "out.tsv")]) == 0


def test_a_coarser_level_is_placed_once_and_keeps_its_scores(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    centre = np.array([[0, 0], [7, 0], [40, 0], [47, 0]], float) @ np.eye(2, 5)
    X = np.repeat(centre, 80, axis=0) + rng.normal(size=(320, 5))
    np.save(tmp_path / "ref.npy", X)
    np.save(tmp_path / "new.npy", X[::3] + 0.1)
    model = Fissure("cpu").fit(X)
    assert model.n_clusters_ == 4
    asked, transfer = [], Fissure._transfer
    monkeypatch.setattr(Fissure, "_transfer", lambda self, *a, **k: asked.append(1) or transfer(self, *a, **k))
    for level in (None, 2, 4):
        asked.clear()
        more = [] if level is None else ["--n-clusters", str(level)]
        assert main([str(tmp_path / "new.npy"), "--predict-ref", str(tmp_path / "ref.npy"), "--device", "cpu", "-o", str(tmp_path / "out.csv"), *more]) == 0
        assert len(asked) == 1
        found = np.genfromtxt(tmp_path / "out.csv", delimiter=",", names=True)
        assert found.dtype.names == ("index", "cluster", "confidence", "novelty")
        np.testing.assert_array_equal(found["cluster"], model.predict(X[::3] + 0.1, n_clusters=level))
        probs, novelty = model.predict_proba(X[::3] + 0.1)
        np.testing.assert_allclose(found["novelty"], novelty, rtol=1e-5)
        np.testing.assert_allclose(found["confidence"], probs.max(axis=1), rtol=1e-5)


def test_a_flag_is_no_number_of_clusters():
    model = Fissure("cpu").fit(_two())
    for wrong in (True, False, np.True_):
        with pytest.raises(ValueError, match="positive integer"):
            model.cut(wrong)
        with pytest.raises(ValueError, match="positive integer"):
            model.predict(_two(), n_clusters=wrong)


@pytest.mark.parametrize("rows", [10.0 * np.eye(5), np.array([[0.0], [10.0], [30.0], [70.0], [200.0]]), np.eye(12)], ids=["orthogonal", "line", "one-hot"])
def test_a_table_of_a_few_repeated_rows_says_so(rows):
    """One-hot categories are such a table at another scale, so both have to give the same answer."""
    X = np.repeat(rows, 100, axis=0)
    with pytest.warns(UserWarning, match=f"only {len(rows)} distinct rows"):
        model = Fissure("cpu").fit(X)
    assert model.n_clusters_ == 1
    assert Fissure("cpu").fit(X + np.random.default_rng(0).normal(0.0, 1e-4, X.shape)).n_clusters_ == len(rows)


@pytest.mark.parametrize("case", ["cloud", "constant", "few rows", "cloud twice", "two groups", "counts"])
def test_other_tables_give_no_such_warning(case, recwarn):
    rng = np.random.default_rng(1)
    X = {"cloud": rng.normal(size=(300, 4)), "constant": np.ones((300, 4)), "few rows": rng.normal(size=(3, 4)), "two groups": _two(),
         "cloud twice": np.repeat(rng.normal(size=(200, 4)), 2, axis=0), "counts": rng.poisson(1.0, (300, 12)).astype(float)}[case]
    Fissure("cpu").fit(X)
    assert not [w for w in recwarn if "distinct rows" in str(w.message)]


@pytest.mark.skipif(fissure._BACKEND != "native", reason="needs the compiled library")
def test_an_intel_mac_gets_the_library_for_its_processor(monkeypatch):
    from fissure._native import _native

    has, tried = {"hw.optional.avx2_0", "hw.optional.fma", "hw.optional.bmi2"}, []

    class System:
        @staticmethod
        def sysctlbyname(name, value, size, new, length):
            if name.decode() not in has:
                return -1
            value._obj.value = 1
            return 0

    monkeypatch.setattr(_native.sys, "platform", "darwin")
    monkeypatch.setattr(_native.ctypes, "CDLL", lambda name: tried.append(name) or System)
    monkeypatch.delenv("FISSURE_LIBRARY", raising=False)
    monkeypatch.setattr(_native.Path, "exists", lambda self: True)
    _native._load()
    assert "x86-64-v3" in tried[-1]
    has |= {f"hw.optional.avx512{part}" for part in ("f", "bw", "vl", "dq", "cd")}
    _native._load()
    assert "x86-64-v4" in tried[-1]
    has.clear()
    _native._load()
    assert tried[-1].endswith(("libfissure.so", "libfissure.dylib"))
