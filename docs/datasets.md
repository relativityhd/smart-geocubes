# Datasets

A collection of examples on how to work with the different datasets Smart-Geocubes provides.

!!! tip Estimate download size
    Each accessor has an `estimate_download_size` helper:

    ```py
    nbytes = accessor.estimate_download_size(roi, toi="2024", log=True)
    ```

    `load()` logs the estimated download size without details to `INFO` before a download starts.

## ArcticDEM (STAC)

??? note "Install the `stac` and `viz` dependencies"
    The ArcticDEM is downloaded through the [PGC STAC API](https://stac.pgc.umn.edu/api/v1/), so it needs the `stac` dependencies installed.

    ```sh
    # With uv
    uv add "smart-geocubes[stac,viz]"
    # With pip
    pip install "smart-geocubes[stac,viz]"
    ```

```py
import smart_geocubes
from odc.geo.geobox import GeoBox

# ArcticDEM is downloaded via STAC, so this needs the "stac" extra dependencies installed
accessor = smart_geocubes.ArcticDEM32m("datacubes/arcticdem_32m.icechunk")

roi = GeoBox.from_bbox((150, 65, 151, 65.5), shape=(1000, 1000), crs="EPSG:4326")

arcticdem_at_roi = accessor.load(roi, create=True)

# In a jupyter or marimo notebook:
m = roi.explore()
arcticdem_at_roi["dem"].odc.explore(map=m)
m
```

!!! note "Estimated download size"
    **The example above will download ~147MB**: 3 tiles × 3131 × 3131 px × (4 B + 1 B) = 3 × 9.8 M px × 5 B ≈ 147 MB.

## Tasseled Cap Trends (GEE)

??? note "Install the `gee` and `viz` dependencies"
    The Tasseled Cap Trends are downloaded through Google Earth Engine, so they need the `gee` dependencies installed.

    ```sh
    # With uv
    uv add "smart-geocubes[gee,viz]"
    # With pip
    pip install "smart-geocubes[gee,viz]"
    ```

!!! info "Time in the `TCTrend` datasets"
    While other datasets, e.g. AlphaEarth have published data continuously for their supported time range, `TCTrend` data is only available for certain years with irregular spacing.
    That is the reason why this library creates multiple dataset accessors, one for each year, instead of a single accessor with a temporal axis.

```py
import ee
import smart_geocubes
from odc.geo.geobox import GeoBox

# Don't forget to authenticate Earth Engine!
ee.Authenticate()
ee.Initialize(project='my-project')  # replace the project name!

# TCTrend2019 is downloaded via Google Earth Engine, so this needs the "gee" extra dependencies installed
accessor = smart_geocubes.TCTrend2019("datacubes/tctrend2019.icechunk")

roi = GeoBox.from_bbox((150, 65, 151, 65.5), shape=(1000, 1000), crs="EPSG:4326")

tctrend_at_roi = accessor.load(roi, create=True)

# In a jupyter or marimo notebook:
m = roi.explore()
tctrend_at_roi.odc.explore(bands=("TCB_slope", "TCG_slope", "TCW_slope"), vmin=0, vmax=255, map=m)
m
```

!!! note "Estimated download size"
    **The example above will download ~78MB**: 2 patches × 3600 × 3600 px × 3 variables (`TCB_slope`, `TCG_slope`, `TCW_slope`) × 1 B (uint8) = 2 × 13 M px × 3 B ≈ 78 MB.

## AlphaEarth Embeddings (GEE)


??? note "Install the `gee` and `viz` dependencies"
    The AlphaEarth Embeddings are downloaded through Google Earth Engine, so they need the `gee` dependencies installed.

    ```sh
    # With uv
    uv add "smart-geocubes[gee,viz]"
    # With pip
    pip install "smart-geocubes[gee,viz]"
    ```

!!! danger "Large download"
    AlphaEarth Embeddings have a spatial resolution of 10m and 64 bands. This results in massive amounts of data being downloaded and can take a long time. For comparison: the ArcticDEM from above downloads 2 variables at 32m resolution, the size of AlphaEarth Embeddings data for the same region of interest is ~300x.
    **The following example will download ~40GB**: 12 patches × 3600 × 3600 px × 64 variables × 4 B (float32) = 12 × 13 M px × 256 B ≈ 40 GB.

```py
import ee
import smart_geocubes
from odc.geo.geobox import GeoBox

# Don't forget to authenticate Earth Engine!
ee.Authenticate()
ee.Initialize(project='my-project')  # replace the project name!

# AlphaEarthEmbeddings is downloaded via Google Earth Engine, so this needs the "gee" extra dependencies installed
accessor = smart_geocubes.AlphaEarthEmbeddings("datacubes/ae-embeddings.icechunk")

roi = GeoBox.from_bbox((150, 65, 151, 65.5), shape=(1000, 1000), crs="EPSG:4326")

aee_at_roi = accessor.load(roi, toi="2024", create=True)

# In a jupyter or marimo notebook:
m = roi.explore()
aee_at_roi.odc.explore(bands=("A04", "A42", "A51"), vmin=-0.2, vmax=0.2, map=m)
m
```

!!! danger "Earth Engine limits"
    Due to the large amount of data downloaded, it sometimes happens that `ee` returns [429 Too Many Requests](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status/429) and [503 Service Unavailable](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status/503) responses, which are unfortunately hidden by `xee` and `ee` and therefore let `accessor.load` fail silently.
    This can be inspected by setting the default log level to debug.
    Switching to the `SimpleBackend` via `smart_geocubes.AlphaEarthEmbeddings(backend="simple", ...)` may help here, but reduces download speed by ~4x.

### Only use a subset of bands

In case not all bands are needed, it is possible to overwrite the accessor's class metadata to pull only a subset of bands:

```py
class AlphaEarthEmbeddingsSubset(smart_geocubes.AlphaEarthEmbeddings):
    """Accessor for a subset of AlphaEarth Embeddings data."""

    channels = ["A04", "A42", "A51"]
    _channels_meta = {
        f"A{i:02d}": {
            "long_name": f"AlphaEarth Embedding Band {i}",
            "data_source": "ee:GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
        }
        for i in [4, 42, 51]
    }
    _channels_encoding = {f"A{i:02d}": {"dtype": "float32"} for i in [4, 42, 51]}
accessor = AlphaEarthEmbeddingsSubset("datacubes/ae-embeddings.icechunk")
... # Rest is the same
```

## Troubleshooting

Some tips and tricks if problems are encountered.

### Set Logger to DEBUG

Smart-Geocubes logs a lot of stuff, so sometimes it can be helpful to set the log level to debug:

```py
import logging

handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logging.basicConfig(level=logging.INFO, handlers=[handler])
logger = logging.getLogger("smart_geocubes")
logger.setLevel(logging.DEBUG)
```

### SimpleBackend for rate-limited sources

For rate-limited sources, e.g. Google Earth Engine, it can help to switch to the `SimpleBackend` (`Accessor(backend="simple", ...)`), as this drastically reduces concurrency (~4x).
However, this may decrease download speed.
