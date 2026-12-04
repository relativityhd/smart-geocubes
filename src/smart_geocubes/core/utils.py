"""Utility functions for smart geocubes."""

import importlib.util
import logging
import sys
from collections import Counter, namedtuple
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import xarray as xr
from odc.geo import CRS, Resolution
from odc.geo.geobox import GeoBox
from odc.geo.geom import Geometry

from smart_geocubes.core.patches import PatchIndex

if TYPE_CHECKING:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        pass

logger = logging.getLogger(__name__)


def _check_python_version(min_major: int, min_minor: int) -> bool:
    """Check the current Python version against a minimum required version.

    Args:
        min_major (int): The minimum required major version.
        min_minor (int): The minimum required minor version.

    Returns:
        bool: True if the current Python version is greater than or equal to the minimum required

    """
    return sys.version_info.major > min_major or (
        sys.version_info.major == min_major and sys.version_info.minor >= min_minor
    )


def _require_extra(extra: str, modules: list[str], used_by: str) -> None:
    """Raise an error if the required modules for an extra are not installed.

    Args:
        extra (str): The name of the extra.
        modules (list[str]): A list of module names that are required for the extra.
        used_by (str): The name of the class or function that requires the extra.

    Raises:
        ModuleNotFoundError: If any of the required modules are not installed.

    """
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        raise ModuleNotFoundError(
            f"{used_by} requires the '{extra}' extra (missing: {', '.join(missing)}). "
            f"Install it with: pip install 'smart-geocubes[{extra}]'",
            name=missing[0],
        )


def _geobox_repr(geobox: GeoBox) -> str:
    if geobox.crs is not None:
        crs = f"EPSG:{geobox.crs.epsg}" if geobox.crs is not None and geobox.crs.epsg else "Non-EPSG CRS"

        is_degrees = geobox.crs.units[0].startswith("degree")
        is_meter = geobox.crs.units[0].startswith("metre") or geobox.crs.units[0].startswith("meter")
    else:
        crs = "Unknown CRS"
        res = f"{abs(geobox.affine.a)} x {abs(geobox.affine.e)}"
        is_degrees = is_meter = False

    if is_degrees:
        res = f"{abs(geobox.affine.a):.5f}° x {abs(geobox.affine.e):.5f}°"
    elif is_meter:
        res = f"{abs(geobox.affine.a):.1f}m x {abs(geobox.affine.e):.1f}m"
    else:
        res = f"{abs(geobox.affine.a)} x {abs(geobox.affine.e)}"
    return f"GeoBox({geobox.shape}, {res} @ [{geobox.affine.c}, {geobox.affine.f}] in {crs})"


def _geometry_repr(geometry: Geometry) -> str:
    if geometry.crs is not None:
        crs = f"EPSG:{geometry.crs.epsg}" if geometry.crs.epsg else "Non-EPSG CRS"

        is_degrees = geometry.crs.units[0].startswith("degree")
        is_meter = geometry.crs.units[0].startswith("metre") or geometry.crs.units[0].startswith("meter")
    else:
        crs = "Unknown CRS"
        is_degrees = is_meter = False

    x, y = geometry.centroid.xy
    x, y = x[0], y[0]
    if is_meter:
        center_str = f"({x:.1f}m, {y:.1f}m)"
    elif is_degrees:
        center_str = f"({x:.5f}°, {y:.5f}°)"
    else:
        center_str = f"({x}, {y})"
    return f"Geometry({center_str} in {crs})"


_Extent = namedtuple("_Extent", ["min", "max"])


def _log_xcube_stats(xcube: xr.Dataset, prefix: str = "xcube"):
    is_degrees = xcube.odc.geobox.crs.units[0].startswith("degree")
    is_meter = xcube.odc.geobox.crs.units[0].startswith("metre") or xcube.odc.geobox.crs.units[0].startswith("meter")

    x_extent = _Extent(xcube.x[0].item(), xcube.x[-1].item())
    y_extent = _Extent(xcube.y[0].item(), xcube.y[-1].item())
    x_res = abs(xcube.x[1] - xcube.x[0]).item()
    y_res = abs(xcube.y[1] - xcube.y[0]).item()
    if is_degrees:
        x_extent = f"{x_extent.min:.5f}° - {x_extent.max:.5f}°"
        y_extent = f"{y_extent.min:.5f}° - {y_extent.max:.5f}°"
        x_res = f"{x_res:.5f}°"
        y_res = f"{y_res:.5f}°"
    elif is_meter:
        x_extent = f"{x_extent.min:.1f}m - {x_extent.max:.1f}m"
        y_extent = f"{y_extent.min:.1f}m - {y_extent.max:.1f}m"
        x_res = f"{x_res:.1f}m"
        y_res = f"{y_res:.1f}m"
    else:
        x_extent = f"{x_extent.min} - {x_extent.max}"
        y_extent = f"{y_extent.min} - {y_extent.max}"
        x_res = str(x_res)
        y_res = str(y_res)

    logger.debug(f"{prefix}.sizes={xcube.sizes}")
    logger.debug(f"{prefix} X Extent: {x_extent} ({x_res})")
    logger.debug(f"{prefix} Y Extent: {y_extent} ({y_res})")

    if "time" in xcube.dims:
        time_extent = _Extent(xcube.time[0].item(), xcube.time[-1].item())
        time_res = (xcube.time[1] - xcube.time[0]).item()
        logger.debug(f"{prefix} Time Extent: {time_extent.min} - {time_extent.max} ({time_res})")


def _add_cartopy_features(ax: "plt.Axes"):
    import cartopy.feature as cfeature

    # Add features
    ax.add_feature(cfeature.LAND, zorder=0, edgecolor="black", facecolor="white")  # ty:ignore[unresolved-attribute]
    ax.add_feature(cfeature.OCEAN, zorder=0, facecolor="lightgrey")  # ty:ignore[unresolved-attribute]
    ax.add_feature(cfeature.COASTLINE)  # ty:ignore[unresolved-attribute]
    ax.add_feature(cfeature.BORDERS, linestyle=":")  # ty:ignore[unresolved-attribute]
    ax.add_feature(cfeature.LAKES, alpha=0.5)  # ty:ignore[unresolved-attribute]
    ax.add_feature(cfeature.RIVERS)  # ty:ignore[unresolved-attribute]

    # Add gridlines
    gl = ax.gridlines(draw_labels=True)  # ty:ignore[unresolved-attribute]
    gl.top_labels = False
    gl.right_labels = False


def _human_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1000:
            return f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} PB"


@dataclass(frozen=True)
class _DownloadEstimate:
    patches: list[PatchIndex]
    res: Resolution
    crs: CRS
    variable_bytes: dict[str, int]

    @cached_property
    def avg_patch_px(self) -> int:
        if len(self.patches) == 0:
            return 0
        pixel_area = abs(self.res.x * self.res.y)
        patch_px = [p.geometry.to_crs(self.crs).area / pixel_area for p in self.patches]
        avg_patch_px = sum(patch_px) / len(self.patches)
        return round(avg_patch_px)

    @cached_property
    def bytes_per_pixel(self) -> int:
        return sum(self.variable_bytes.values())

    @cached_property
    def total_bytes(self) -> int:
        return self.avg_patch_px * self.bytes_per_pixel * len(self.patches)

    def log_msg(self, formula: bool = False) -> str:
        total_bytes_human = _human_bytes(self.total_bytes)
        if formula:
            if len(self.variable_bytes) > 3:
                n_vars_of_bytesize = Counter(self.variable_bytes.values())
                vb = " + ".join(f"{n} x {bsize} B" for bsize, n in n_vars_of_bytesize.items())
            else:
                vb = " + ".join(f"{var}: {bsize} B" for var, bsize in self.variable_bytes.items())
            bpp = f"({vb} = {self.bytes_per_pixel} B/px)"
            n_pixel = f"{self.avg_patch_px:,} px/patch"
            n_patch = f"{len(self.patches)} patches"
            return f"Estimated download size: {n_patch} x {n_pixel} x {bpp} = {total_bytes_human}"
        else:
            return f"Estimated download size: {total_bytes_human}"
