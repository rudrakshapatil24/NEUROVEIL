"""Sub-phase 6A security tests for strict skops allowlist and unsafe pickle controls."""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import skops.io as skops_io
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from autopsy_core.adapters import (
    TRUSTED_SKOPS_TYPES,
    UNSAFE_PICKLE_DISCLOSURE,
    load_model_securely,
)
from autopsy_core.exceptions import (
    ModelLoadSecurityError,
    SchemaValidationError,
    UnsupportedTaskError,
)


def _sample_xy() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "num_a": rng.normal(0, 1, 60),
            "num_b": rng.normal(5, 2, 60),
            "cat_c": rng.choice(["A", "B", "C"], size=60),
        }
    )
    y = (X["num_a"] + 0.5 * X["num_b"] > 2.5).astype(int).to_numpy()
    return X, y


def _custom_scale(arr: np.ndarray) -> np.ndarray:
    return arr * 2.0


class _HangingUnpickle:
    """Test helper that sleeps on unpickle to verify enforceable subprocess termination."""

    def __reduce__(self):  # type: ignore[no-untyped-def]
        import time

        return (time.sleep, (10,))


def test_trusted_skops_allowlist_has_no_wildcards_or_broad_prefixes() -> None:
    assert len(TRUSTED_SKOPS_TYPES) > 0
    for entry in TRUSTED_SKOPS_TYPES:
        assert "*" not in entry
        assert not entry.endswith(".")
        assert entry not in ("sklearn", "numpy", "scipy", "builtins")


@pytest.mark.parametrize("model_kind", ["lr", "rf", "hgb"])
def test_valid_skops_pipelines_load_with_strict_allowlist(tmp_path: Path, model_kind: str) -> None:
    X, y = _sample_xy()
    dense = model_kind == "hgb"
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), ["num_a", "num_b"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), ["cat_c"]),
        ]
    )
    if model_kind == "lr":
        clf = LogisticRegression(random_state=42)
    elif model_kind == "rf":
        clf = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
    else:
        clf = HistGradientBoostingClassifier(max_iter=10, random_state=42)

    pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X, y)
    path = tmp_path / f"{model_kind}.skops"
    skops_io.dump(pipe, path)

    art = load_model_securely(path)
    assert art.format == "skops"
    assert art.security_status == "verified_skops_allowlist"
    assert art.expected_features == ["num_a", "num_b", "cat_c"]
    assert len(art.classes) == 2
    assert len(art.sha256) == 64


def test_skops_with_unreviewed_custom_callable_is_blocked(tmp_path: Path) -> None:
    X, y = _sample_xy()
    pipe = Pipeline(
        [
            ("custom", FunctionTransformer(_custom_scale)),
            ("clf", LogisticRegression(random_state=42)),
        ]
    ).fit(X[["num_a", "num_b"]], y)

    path = tmp_path / "custom_func.skops"
    skops_io.dump(pipe, path)

    with pytest.raises(ModelLoadSecurityError) as exc_info:
        load_model_securely(path)
    assert "_custom_scale" in str(exc_info.value) or "strict allowlist" in str(exc_info.value)


def test_skops_rejects_corrupt_zip_and_zip_bomb(tmp_path: Path) -> None:
    fake = tmp_path / "not_a_zip.skops"
    fake.write_bytes(b"this is not a zip archive")
    with pytest.raises(ModelLoadSecurityError, match="not a valid ZIP"):
        load_model_securely(fake)

    # Create a tiny compressed ZIP whose uncompressed size triggers the zip-bomb guard
    bomb = tmp_path / "bomb.skops"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 260 MB of zeros compresses to ~260 KB on disk
        zf.writestr("zeros.bin", b"\x00" * (260 * 1024 * 1024))
    with pytest.raises(ModelLoadSecurityError, match="uncompressed size"):
        load_model_securely(bomb)


def test_joblib_and_pkl_blocked_by_default_and_warn_when_opted_in(tmp_path: Path) -> None:
    X, y = _sample_xy()
    clf = LogisticRegression(random_state=42).fit(X[["num_a", "num_b"]], y)

    jl_path = tmp_path / "model.joblib"
    pkl_path = tmp_path / "model.pkl"
    joblib.dump(clf, jl_path)
    with pkl_path.open("wb") as fh:
        pickle.dump(clf, fh)

    with pytest.raises(ModelLoadSecurityError, match="explicit unsafe-loading acknowledgement"):
        load_model_securely(jl_path, allow_unsafe_pickle=False)
    with pytest.raises(ModelLoadSecurityError, match="explicit unsafe-loading acknowledgement"):
        load_model_securely(pkl_path, allow_unsafe_pickle=False)

    art_jl = load_model_securely(jl_path, allow_unsafe_pickle=True)
    assert art_jl.security_status == "unsafe_pickle_opt_in"
    assert UNSAFE_PICKLE_DISCLOSURE in art_jl.warnings

    art_pkl = load_model_securely(pkl_path, allow_unsafe_pickle=True)
    assert art_pkl.security_status == "unsafe_pickle_opt_in"
    assert UNSAFE_PICKLE_DISCLOSURE in art_pkl.warnings


def test_subprocess_timeout_terminates_hanging_pickle(tmp_path: Path) -> None:
    hang_path = tmp_path / "hang.pkl"
    with hang_path.open("wb") as fh:
        pickle.dump(_HangingUnpickle(), fh)

    with pytest.raises(ModelLoadSecurityError, match="timed out"):
        load_model_securely(hang_path, allow_unsafe_pickle=True, probe_timeout_sec=1)


def test_rejects_regressor_multiclass_and_unfitted_models(tmp_path: Path) -> None:
    X, _y = _sample_xy()

    # Regressor
    reg = LinearRegression().fit(X[["num_a", "num_b"]], X["num_a"] * 2.0)
    reg_p = tmp_path / "reg.skops"
    skops_io.dump(reg, reg_p)
    with pytest.raises(UnsupportedTaskError):
        load_model_securely(reg_p)

    # Multiclass classifier (3 classes)
    y_multi = np.array([0, 1, 2] * 20)
    mc = LogisticRegression(random_state=42).fit(X[["num_a", "num_b"]], y_multi)
    mc_p = tmp_path / "multi.skops"
    skops_io.dump(mc, mc_p)
    with pytest.raises(UnsupportedTaskError, match="3 classes"):
        load_model_securely(mc_p)

    # Unfitted classifier
    unf = LogisticRegression()
    unf_p = tmp_path / "unfitted.skops"
    skops_io.dump(unf, unf_p)
    with pytest.raises(SchemaValidationError, match="not fitted"):
        load_model_securely(unf_p)
