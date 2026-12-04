"""Unit tests for the DownloadBackend orchestration logic.

Covers retries, the NaN-border write behavior, and ThreadedBackend's concurrent
write path and crash handling.

`_download_from_source_with_retries` only ever calls the injected `f`, so it is
tested directly against a bare SimpleBackend with `repo=None` — no icechunk store
needed. The write-path tests use FakeGEEAccessor (see conftest.py) for a real,
local-filesystem icechunk store.
"""

import logging
import threading
from typing import ClassVar, cast

import icechunk
import numpy as np
import odc.geo.xr
import pytest
import xarray as xr
import zarr
from conftest import FakeGEEAccessor, patch_value
from numpy.testing import assert_array_equal

from smart_geocubes.backends.simple import SimpleBackend
from smart_geocubes.core.patches import PatchIndex

BACKEND_LOGGER = "smart_geocubes.core.backend"


class ExtraVarFakeGEEAccessor(FakeGEEAccessor):
    """FakeGEEAccessor whose patches carry a variable the datacube does not store."""

    def download_patch(self, idx: PatchIndex) -> xr.Dataset:
        patch = super().download_patch(idx)
        patch["extra_band"] = patch["value"] * 0 - 1
        return patch


class TwoChannelFakeGEEAccessor(FakeGEEAccessor):
    """FakeGEEAccessor whose datacube stores two channels, "a" and "b"."""

    channels: ClassVar[list] = ["a", "b"]
    _channels_meta: ClassVar[dict] = {"a": {}, "b": {}}
    _channels_encoding: ClassVar[dict] = {"a": {"dtype": "float32"}, "b": {"dtype": "float32"}}


def _make_idx(id_: str = "p1") -> PatchIndex:
    # `geometry` is unused by the code under test here; ty otherwise wants a real
    # `Geometry` since PatchIndex's field isn't declared optional.
    return PatchIndex(id_, geometry=None, time=None, item=None)  # ty:ignore[invalid-argument-type]


def _make_backend(f) -> SimpleBackend:
    # `repo` is unused by `_download_from_source_with_retries`, which is all these
    # retry tests exercise; ty otherwise wants a real `icechunk.Repository`.
    return SimpleBackend(repo=None, f=f)  # ty:ignore[invalid-argument-type]


def _open_writable_zcube(session: icechunk.Session) -> zarr.Group:
    zcube = zarr.open(store=session.store, mode="r+")
    assert isinstance(zcube, zarr.Group), "Expected the zarr store to be a zarr Group."
    return zcube


def _array(zcube: zarr.Group, name: str) -> zarr.Array:
    arr = zcube[name]
    assert isinstance(arr, zarr.Array), f"Expected {name!r} to be a zarr Array."
    return arr


def _read_all(arr: zarr.Array) -> np.ndarray:
    # zarr's Array.__getitem__ is typed to return a large union of possible scalar
    # and array-like results; a plain full-array slice always yields a real ndarray
    # though. The codebase works around the same zarr-typeshed limitation elsewhere,
    # see e.g. `_write_patch_variable` in src/smart_geocubes/core/backend.py.
    return cast(np.ndarray, arr[:])


def _make_patch(accessor, patch_id: str = "test-patch", **variables: float) -> xr.Dataset:
    # A full-extent patch with one constant-valued data variable per keyword.
    base = odc.geo.xr.xr_zeros(accessor.extent, dtype="float32", always_yx=True)
    patch = xr.Dataset({name: base + value for name, value in variables.items()})
    patch.attrs["patch_id"] = patch_id
    return patch


# --- _download_from_source_with_retries -------------------------------------------


def test_retries_succeeds_on_first_try():
    calls = []

    def f(idx):
        calls.append(idx.id)
        return xr.Dataset()

    backend = _make_backend(f)
    result = backend._download_from_source_with_retries(_make_idx("p1"))

    assert calls == ["p1"]
    assert result.attrs["patch_id"] == "p1"


def test_retries_succeeds_after_transient_failures():
    calls = []

    def f(idx):
        calls.append(idx.id)
        if len(calls) < 3:
            raise RuntimeError("transient")
        return xr.Dataset()

    backend = _make_backend(f)
    result = backend._download_from_source_with_retries(_make_idx("p1"))

    assert len(calls) == 3
    assert result.attrs["patch_id"] == "p1"


def test_retries_raises_after_five_failures_with_cause():
    calls = []

    def f(idx):
        calls.append(idx.id)
        raise RuntimeError("permanent")

    backend = _make_backend(f)
    with pytest.raises(RuntimeError, match="5 tries to download the tile failed") as excinfo:
        backend._download_from_source_with_retries(_make_idx("p1"))

    assert len(calls) == 5
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert str(excinfo.value.__cause__) == "permanent"


def test_retries_propagates_keyboard_interrupt_immediately():
    calls = []

    def f(idx):
        calls.append(idx.id)
        raise KeyboardInterrupt()

    backend = _make_backend(f)
    with pytest.raises(KeyboardInterrupt):
        backend._download_from_source_with_retries(_make_idx("p1"))

    assert len(calls) == 1  # not retried


def test_retries_propagates_interpreter_shutdown_immediately():
    calls = []

    def f(idx):
        calls.append(idx.id)
        raise RuntimeError("cannot schedule new futures after interpreter shutdown")

    backend = _make_backend(f)
    with pytest.raises(RuntimeError, match="interpreter shutdown") as excinfo:
        backend._download_from_source_with_retries(_make_idx("p1"))

    assert len(calls) == 1  # not retried
    assert excinfo.value.__cause__ is None  # not wrapped in the "5 tries" error


# --- _write_patch_variable: NaN-border preservation ---------------------------------


def test_write_patch_variable_preserves_existing_data_under_nan_borders(make_fake_accessor):
    accessor = make_fake_accessor()
    accessor.create()

    session = accessor.repo.writable_session("main")
    zcube = _open_writable_zcube(session)
    shape = _array(zcube, "value").shape

    baseline = np.full(shape, 7.0, dtype="float32")
    _array(zcube, "value")[:] = baseline
    session.commit("seed baseline")

    session = accessor.repo.writable_session("main")
    zcube = _open_writable_zcube(session)
    new_data = np.full(shape, 42.0, dtype="float32")
    new_data[0, :] = np.nan  # top row: simulate a tile with a NaN border
    new_data[:, 0] = np.nan  # left column: simulate a tile with a NaN border

    target = (slice(0, shape[0]), slice(0, shape[1]))
    accessor.backend._write_patch_variable(zcube, new_data, "value", target, "test-patch")

    result = _read_all(_array(zcube, "value"))
    assert_array_equal(result[0, :], 7.0)  # NaN border: baseline preserved
    assert_array_equal(result[:, 0], 7.0)  # NaN border: baseline preserved
    assert_array_equal(result[1:, 1:], 42.0)  # interior: overwritten


# --- _variables_to_write: patches whose variables differ from the datacube ---------


@pytest.mark.parametrize("backend", ["simple", "threaded"])
def test_write_patch_with_extra_variable_succeeds(tmp_path, backend):
    # Regression test: writing used to fail when a downloaded patch contained a
    # variable the datacube does not store.
    storage = icechunk.local_filesystem_storage(str(tmp_path / "extra.icechunk"))
    accessor = ExtraVarFakeGEEAccessor(storage, backend=backend)
    accessor.create()

    ds = accessor.load(accessor.extent, persist=True)

    assert sorted(accessor.loaded_patches()) == ["0-0", "0-1", "1-0", "1-1"]
    assert "extra_band" not in ds.data_vars
    assert np.all(ds.value.values[:10, :10] == patch_value("0-0"))
    assert np.all(ds.value.values[10:, 10:] == patch_value("1-1"))


def test_variables_to_write_warns_on_extra_and_missing(tmp_path, caplog):
    storage = icechunk.local_filesystem_storage(str(tmp_path / "two.icechunk"))
    accessor = TwoChannelFakeGEEAccessor(storage, backend="simple")
    accessor.create()
    zcube = _open_writable_zcube(accessor.repo.writable_session("main"))
    patch = _make_patch(accessor, a=1.0, extra_band=2.0)

    with caplog.at_level(logging.WARNING, logger=BACKEND_LOGGER):
        variables = accessor.backend._variables_to_write(zcube, patch, "test-patch")

    assert variables == ["a"]
    messages = [r.getMessage() for r in caplog.records if r.name == BACKEND_LOGGER and r.levelno >= logging.WARNING]
    assert any("extra variables ['extra_band']" in m for m in messages)
    assert any("does not provide datacube variables ['b']" in m for m in messages)
    # Coordinate arrays stored in the cube (x, y, spatial_ref) must not be reported.
    assert not any("spatial_ref" in m for m in messages)


def test_variables_to_write_raises_when_no_overlap(make_fake_accessor):
    accessor = make_fake_accessor()
    accessor.create()
    zcube = _open_writable_zcube(accessor.repo.writable_session("main"))
    patch = _make_patch(accessor, not_a_real_channel=1.0)

    with pytest.raises(RuntimeError, match="none of the datacube's variables") as excinfo:
        accessor.backend._variables_to_write(zcube, patch, "test-patch")

    # Lists the cube's data variables only, not its coordinate arrays.
    assert "['value']" in str(excinfo.value)


# --- ThreadedBackend: crash handling and lifecycle ----------------------------------


def test_threaded_backend_write_failure_surfaces_and_does_not_mark_loaded(make_fake_accessor, monkeypatch):
    accessor = make_fake_accessor(backend="threaded")
    accessor.create()

    # A valid patch whose write fails inside the writing_pool.
    def failing_write(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(accessor.backend, "_write_patch_variable", failing_write)
    patch = _make_patch(accessor, "bad-patch", value=1.0)

    with pytest.raises(RuntimeError, match=r"Writing patch bad-patch failed\.") as excinfo:
        accessor.backend._write_patch(patch)

    assert isinstance(excinfo.value.__cause__, OSError)
    assert accessor.loaded_patches() == []


def test_threaded_backend_close_shuts_down_cleanly(make_fake_accessor, monkeypatch):
    # close() shuts the write queue down to unblock the writer thread's pending
    # get(); _writer() must catch the resulting queue.ShutDown itself rather than
    # let it escape as an unhandled exception in that thread (regression test for
    # a bug where this wasn't the case).
    thread_exceptions = []
    monkeypatch.setattr(threading, "excepthook", thread_exceptions.append)

    accessor = make_fake_accessor(backend="threaded")
    accessor.create()
    accessor.procedural_download(accessor.extent, None)

    assert accessor.backend.close() is True
    assert not accessor.backend.writer.is_alive()
    assert accessor.backend.write_queue.is_shutdown
    assert thread_exceptions == []
