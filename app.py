"""Convert Olympus cellSens slides into pyramided RGB ``ArrayDataset``s.

The input is a zip of ``Image_N.vsi`` + ``_Image_N_/``. The ``.vsi`` (read by Bio-Formats,
metadata only) gives each ETS its name, pixel size, true extent, stage position, objective
and camera. Pixels are read natively: the SIS/ETS header, its tile table, and Pillow for
the JPEG tiles. Only level 0 is read; the pyramid is rebuilt, never taken from the
scanner's own. Every image is cropped, calibrated and placed at its stage position in one
micrometer space, and all are staged in one scene, finest on top.

Only what has been seen is read: 8-bit, RGB, JPEG-tiled, no z/channel/time coordinate.
Anything else (a cellSens label blob, a 16-bit fluorescence ETS) is refused.
"""

from __future__ import annotations

import datetime
import glob
import io
import json
import logging
import os
import re
import struct
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import xarray as xr

from arkitekt import App, DescriptorOperator, Requires, Task, run
from converter_metadata import device, devices, setting, text
from logos import declare_logos, logo_of
from mikro import Mikro, build_pyramid, canonical, scales_from, space_3d
from mikro.api.schema import (
    AcquisitionWindowInput,
    ArrayDataset,
    AxisAnchorInput,
    Blending,
    CoordinateAnchorInput,
    File,
    LabelInput,
    OmeMetadataInput,
    OptikitStateInput,
    PlacementValidity,
    PreferredView,
    SourceFileInput,
    StageStateInput,
    ValueHistogramInput,
    ValueRelation,
)
from mikro.arkitekt.specs import EXTENSION
from mikro.pyramid import axes_for
from ome_metadata import find_detector, find_objective, qty, to_micrometer, um

logger = logging.getLogger(__name__)

# The version of the app. A release is the commit tagged with it (v1.2.3).
__version__ = "0.1.0"

app = App(
    "vsi-converter",
    __version__,
    description=(
        "Converts Olympus cellSens slides (a zip of the .vsi and its _Image_N_ folder) "
        "into calibrated, stage-placed mikro datasets, one per scanned image."
    ),
    author="jhnnsrs",
)
app.register_client(Mikro)
declare_logos(app)


SIS_MAGIC = b"SIS\0"
ETS_MAGIC = b"ETS\0"

# ETS header codes, as Bio-Formats' CellSensReader names them.
PIXEL_TYPES = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    9: np.float32,
    10: np.float64,
}
COMPRESSIONS = {0: "raw", 2: "jpeg", 3: "jpeg2000", 5: "jpeg-lossless", 8: "png", 9: "bmp"}
COLORSPACE_RGB = 4

AXIS_LONG_NAMES = {"c": "channel", "y": "height", "x": "width"}
CHANNEL_NAMES = ("Red", "Green", "Blue")

# `ValueHistogramInput.from_array` forces what it is given; above this per channel the
# histogram comes from the finest pyramid level that fits.
HISTOGRAM_BUDGET_BYTES = 256 * 1024 * 1024
PYRAMID_TOP_PIXELS = 512
SNAPSHOT_PIXELS = 1024


# ---------------------------------------------------------------------------
# The ETS file
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EtsHeader:
    version: int
    ndim: int
    pixel_type: int
    samples: int
    colorspace: int
    compression: int
    quality: int
    tile: tuple[int, int, int]
    background: tuple[int, ...]
    component_order: int
    use_pyramid: int

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(PIXEL_TYPES.get(self.pixel_type, np.uint8))

    def record(self) -> dict[str, Any]:
        return {
            "ets_version": f"{self.version >> 16}.{self.version & 0xFFFF}",
            "dimensions": self.ndim,
            "pixel_type": self.pixel_type,
            "samples_per_pixel": self.samples,
            "colorspace": self.colorspace,
            "compression": COMPRESSIONS.get(self.compression, self.compression),
            "quality": self.quality,
            "tile": list(self.tile),
            "background": list(self.background),
            "component_order": self.component_order,
            "use_pyramid": self.use_pyramid,
        }


@dataclass(frozen=True)
class EtsFile:
    path: str
    header: EtsHeader
    #: ``coords -> (offset, nbytes)``; coords are the file's, level last.
    tiles: dict[tuple[int, ...], tuple[int, int]]

    def levels(self) -> list[int]:
        return sorted({c[-1] for c in self.tiles})

    def grid(self, level: int) -> tuple[int, int]:
        """``(rows, columns)`` of tiles at `level`."""
        at = [c for c in self.tiles if c[-1] == level]
        return max(c[1] for c in at) + 1, max(c[0] for c in at) + 1


def read_ets(path: str) -> EtsFile:
    """The header and tile table of `path`. Reads no pixels."""
    with open(path, "rb") as f:
        sis = f.read(64)
        magic, _, _, ndim, ets_offset, _, _, table_offset, count, _ = struct.unpack(
            "<4sIIIQIIQII", sis[:48]
        )
        if magic != SIS_MAGIC:
            raise ValueError(f"{path} is not an ETS file (no SIS header)")

        f.seek(ets_offset)
        ets = f.read(228)
        if ets[:4] != ETS_MAGIC:
            raise ValueError(f"{path} has a SIS header but no ETS header")
        version, pixel_type, samples, colorspace, compression, quality, tx, ty, tz = (
            struct.unpack("<9I", ets[4:40])
        )
        # 17 ints of pixel-info hints, then a 10-int background, then two flags.
        width = np.dtype(PIXEL_TYPES.get(pixel_type, np.uint8)).itemsize
        raw = ets[108:148]
        background = tuple(
            int.from_bytes(raw[i * width : (i + 1) * width], "little")
            for i in range(min(samples, 40 // width))
        )
        component_order, use_pyramid = struct.unpack("<iI", ets[148:156])
        header = EtsHeader(
            version, ndim, pixel_type, samples, colorspace, compression, quality,
            (tx, ty, tz), background, component_order, use_pyramid,
        )

        record = 4 + 4 * ndim + 16
        f.seek(table_offset)
        table = f.read(count * record)
        if len(table) != count * record:
            raise ValueError(f"{path}: the tile table is truncated")

    tiles: dict[tuple[int, ...], tuple[int, int]] = {}
    for i in range(count):
        entry = table[i * record : (i + 1) * record]
        coords = struct.unpack(f"<{ndim}i", entry[4 : 4 + 4 * ndim])
        offset, nbytes = struct.unpack("<QI", entry[4 + 4 * ndim : 16 + 4 * ndim])
        tiles[coords] = (offset, nbytes)
    return EtsFile(path, header, tiles)


def check_readable(ets: EtsFile) -> None:
    """Refuse every ETS this converter has not been checked against."""
    h = ets.header
    problems = []
    if h.ndim != 4:
        problems.append(f"{h.ndim} coordinate dimensions (only x, y, z, level is read)")
    if h.dtype != np.uint8 or h.pixel_type not in PIXEL_TYPES:
        problems.append(f"pixel type {h.pixel_type} (only 8-bit is read)")
    if h.samples != 3 or h.colorspace != COLORSPACE_RGB:
        problems.append(
            f"{h.samples} sample(s) in colourspace {h.colorspace} (only RGB is read)"
        )
    if h.compression != 2:
        problems.append(
            f"{COMPRESSIONS.get(h.compression, h.compression)} tiles (only JPEG is read)"
        )
    if h.tile[2] != 1 or h.tile[0] > 8192 or h.tile[1] > 8192:
        problems.append(f"tiles of {h.tile} (a label blob, not an image?)")
    if any(c[2] != 0 for c in ets.tiles):
        problems.append("a third coordinate other than 0 (z, channel or time)")
    if 0 not in ets.levels():
        problems.append("no level 0")
    if problems:
        raise ValueError(f"{os.path.basename(ets.path)} is not readable: " + "; ".join(problems))


class EtsLevel:
    """One level of an ETS as a ``(y, x, sample)`` array-like, decoded tile by tile.

    Thread-safe: every read is a ``pread`` on one descriptor. A tile missing from the
    table is the header's background colour, which is what cellSens skips.
    """

    def __init__(self, ets: EtsFile, level: int, fd: int) -> None:
        self.ets = ets
        self.level = level
        self.fd = fd
        tx, ty, _ = ets.header.tile
        rows, cols = ets.grid(level)
        self.tile = (ty, tx)
        self.shape = (rows * ty, cols * tx, ets.header.samples)
        self.dtype = ets.header.dtype
        self.ndim = 3
        self.background = np.asarray(ets.header.background, dtype=self.dtype)

    def decode(self, row: int, col: int) -> np.ndarray:
        from PIL import Image

        ty, tx = self.tile
        found = self.ets.tiles.get((col, row, 0, self.level))
        if found is None:
            return np.broadcast_to(self.background, (ty, tx, self.shape[2]))
        offset, nbytes = found
        with Image.open(io.BytesIO(os.pread(self.fd, nbytes, offset))) as image:
            tile = np.asarray(image.convert("RGB"), dtype=self.dtype)
        if tile.shape[:2] != (ty, tx):
            raise ValueError(f"tile {(col, row)} decodes to {tile.shape}, not {(ty, tx)}")
        return tile

    def __getitem__(self, key: Any) -> np.ndarray:
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (3 - len(key))
        (y0, y1, ys), (x0, x1, xs), _ = (
            k.indices(n) for k, n in zip(key, self.shape)
        )
        if ys != 1 or xs != 1:
            raise IndexError("an ETS level reads contiguous windows only")
        ty, tx = self.tile
        out = np.empty((max(0, y1 - y0), max(0, x1 - x0), self.shape[2]), self.dtype)
        for row in range(y0 // ty, -(-y1 // ty)):
            for col in range(x0 // tx, -(-x1 // tx)):
                tile = self.decode(row, col)
                ty0, tx0 = row * ty, col * tx
                sy = slice(max(y0, ty0), min(y1, ty0 + ty))
                sx = slice(max(x0, tx0), min(x1, tx0 + tx))
                out[sy.start - y0 : sy.stop - y0, sx.start - x0 : sx.stop - x0] = tile[
                    sy.start - ty0 : sy.stop - ty0, sx.start - tx0 : sx.stop - tx0
                ]
        return out[:, :, key[2]]


def level_array(ets: EtsFile, level: int, fd: int) -> xr.DataArray:
    """`level` lazily, one chunk per tile, as ``(c, y, x)``."""
    import dask.array as da

    source = EtsLevel(ets, level, fd)
    data = da.from_array(
        source,
        chunks=(*source.tile, source.shape[2]),
        lock=False,
        asarray=False,
        meta=np.empty((0, 0, 0), dtype=source.dtype),
        name=f"ets-{os.path.basename(ets.path)}-{level}-{os.stat(fd).st_mtime_ns}",
    )
    return canonical(xr.DataArray(data, dims=("y", "x", "c")))


# ---------------------------------------------------------------------------
# Pyramid, channels, preview
# ---------------------------------------------------------------------------


def auto_levels(sizes: Any) -> int:
    """Halvings until the longer side fits `PYRAMID_TOP_PIXELS`, base included, ≥ 2."""
    side = max(int(sizes.get("y", 1)), int(sizes.get("x", 1)))
    levels = 1
    while side > PYRAMID_TOP_PIXELS or levels < 2:
        side = -(-side // 2)
        levels += 1
    return levels


def image_pyramid(
    data: xr.DataArray, levels: int, method: str, scratch: str
) -> list[xr.DataArray]:
    """The pyramid with level 1 persisted, so coarser levels do not re-decode level 0."""
    import dask.array as da

    pyramid = build_pyramid(data, levels=levels, method=method, materialize=False)
    if len(pyramid) <= 2:
        return pyramid
    path = tempfile.mkdtemp(prefix="level1-", dir=scratch)
    pyramid[1].data.to_zarr(path, overwrite=True)
    level1 = xr.DataArray(da.from_zarr(path), dims=pyramid[1].dims)
    return [
        pyramid[0],
        *build_pyramid(level1, levels=len(pyramid) - 1, method=method, materialize=False),
    ]


def finest_within(pyramid: Sequence[xr.DataArray], budget: int) -> xr.DataArray:
    return next((level for level in pyramid if level.nbytes <= budget), pyramid[-1])


def channel_anchors(pyramid: Sequence[xr.DataArray]) -> list[CoordinateAnchorInput]:
    """Red, green and blue, each with its histogram."""
    level = finest_within(pyramid, HISTOGRAM_BUDGET_BYTES * 3)
    values = np.asarray(level)
    return [
        CoordinateAnchorInput(
            axis_anchors=(AxisAnchorInput(axis="c", value=index),),
            value_histogram=ValueHistogramInput.from_array(values[index]),
            label=LabelInput(label=name),
        )
        for index, name in enumerate(CHANNEL_NAMES)
    ]


def preview(pyramid: Sequence[xr.DataArray]) -> np.ndarray:
    """The image as ``(y, x, 3)`` uint8, at most `SNAPSHOT_PIXELS` on its longer side."""
    level = next(
        (lv for lv in pyramid if max(lv.sizes["y"], lv.sizes["x"]) <= SNAPSHOT_PIXELS),
        pyramid[-1],
    )
    step = -(-max(level.sizes["y"], level.sizes["x"]) // SNAPSHOT_PIXELS)
    level = level.isel(y=slice(None, None, step), x=slice(None, None, step))
    return np.moveaxis(np.asarray(level), 0, -1)


def encode_png(rgb: np.ndarray) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(out, format="PNG")
    return out.getvalue()


@dataclass(frozen=True)
class Placed:
    """A preview at its place in a space: ``(y, x)`` origin and pixel size, in µm."""

    rgb: np.ndarray
    origin_um: tuple[float, float]
    pixel_um: tuple[float, float]


def mosaic(previews: Sequence[Placed]) -> np.ndarray:
    """`previews` laid out in their space, later ones over earlier ones."""
    top = min(p.origin_um[0] for p in previews)
    left = min(p.origin_um[1] for p in previews)
    bottom = max(p.origin_um[0] + p.rgb.shape[0] * p.pixel_um[0] for p in previews)
    right = max(p.origin_um[1] + p.rgb.shape[1] * p.pixel_um[1] for p in previews)
    pixel = max(bottom - top, right - left) / SNAPSHOT_PIXELS
    shape = (max(1, round((bottom - top) / pixel)), max(1, round((right - left) / pixel)))
    canvas = np.full((*shape, 3), 255, dtype=np.uint8)
    for p in previews:
        y0 = min(round((p.origin_um[0] - top) / pixel), shape[0] - 1)
        x0 = min(round((p.origin_um[1] - left) / pixel), shape[1] - 1)
        rows = min(max(1, round(p.rgb.shape[0] * p.pixel_um[0] / pixel)), shape[0] - y0)
        cols = min(max(1, round(p.rgb.shape[1] * p.pixel_um[1] / pixel)), shape[1] - x0)
        canvas[y0 : y0 + rows, x0 : x0 + cols] = p.rgb[
            (np.arange(rows) * p.rgb.shape[0] // rows)[:, None],
            np.arange(cols) * p.rgb.shape[1] // cols,
        ]
    return canvas


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------


def compose_scene(
    mikro: Mikro,
    name: str,
    system: Any,
    datasets: Sequence[ArrayDataset],
    snapshot: np.ndarray | None,
    scratch: str,
) -> None:
    """One RGB layer per dataset over `system`, in order (the last on top): the three
    samples of a pixel are one picture."""
    scene = mikro.create_scene(
        name=name,
        coordinate_system=system.id,
        # Brightfield photographs cover what is beneath them; summing them would whiten.
        blending=Blending.NORMAL,
        preferred_view=PreferredView.TWO_D,
    )
    for order, dataset in enumerate(datasets):
        mikro.create_rgb_layer(
            lens=dataset.lens().id,
            scene=scene.id,
            red_lens=dataset.lens(c=0).id,
            green_lens=dataset.lens(c=1).id,
            blue_lens=dataset.lens(c=2).id,
            clim_min=0.0,
            clim_max=255.0,
            visible=True,
            order=order,
        )
        mikro.set_lens_default_scene(lens=dataset.lens().id, scene=scene.id)

    if snapshot is None:
        return
    try:
        path = os.path.join(scratch, f"snapshot-{scene.id}.png")
        with open(path, "wb") as out:
            out.write(encode_png(snapshot))
        with open(path, "rb") as picture:
            mikro.create_scene_snapshot(file=picture, scene=scene.id, name=f"{name} (snapshot)")
    except Exception:  # the scene stands; its picture is not worth failing for
        logger.exception("Could not snapshot %s", name)


# ---------------------------------------------------------------------------
# The VSI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VsiImage:
    """One VSI series: what the ``.vsi`` says of an image whose pixels are an ETS."""

    series: int
    name: str
    #: ``(y, x)``: the true extent, inside the ETS tile grid.
    size: tuple[int, int]
    #: ``(y, x)`` µm per pixel, or None.
    pixel_um: tuple[float, float] | None
    #: ``(y, x)`` stage position of pixel (0, 0) in µm, or None.
    origin_um: tuple[float, float] | None
    resolutions: int
    image: Any
    objective: Any | None
    detector: Any | None
    #: Bio-Formats' original metadata for this series.
    original: dict[str, str]


def _start_bioformats() -> None:
    """Points scyjava at the image's prewarmed jars (``JGO_CACHE_DIR``) before bffile
    loads. scyjava derives its cache from ``$HOME`` otherwise; unset, the defaults stand."""
    cache_dir = os.environ.get("JGO_CACHE_DIR")
    if cache_dir:
        import scyjava.config

        scyjava.config.set_cache_dir(cache_dir)


def read_vsi(path: str) -> tuple[list[VsiImage], dict[str, str]]:
    """Every series of `path` and the file's global metadata, through Bio-Formats.

    Metadata only: Bio-Formats never reads a pixel here.
    """
    _start_bioformats()
    import bffile

    with bffile.BioFile(path) as bf:
        ome = bf.ome_metadata
        reader = bf._java_reader
        everywhere = {str(k): str(v) for k, v in bf.global_metadata().items()}
        instrument = ome.instruments[0] if ome.instruments else None
        images = []
        for series, image in enumerate(ome.images):
            reader.setSeries(series)
            meta = reader.getSeriesMetadata()
            original = {str(k): str(meta.get(k)) for k in meta.keySet()}
            pixels = image.pixels
            size_um = (
                to_micrometer(pixels.physical_size_y, pixels.physical_size_y_unit),
                to_micrometer(pixels.physical_size_x, pixels.physical_size_x_unit),
            )
            plane = pixels.planes[0] if pixels.planes else None
            origin = (
                (
                    to_micrometer(plane.position_y, plane.position_y_unit),
                    to_micrometer(plane.position_x, plane.position_x_unit),
                )
                if plane is not None
                else (None, None)
            )
            images.append(
                VsiImage(
                    series=series,
                    name=text(image.name) or f"series {series}",
                    size=(pixels.size_y, pixels.size_x),
                    pixel_um=size_um if None not in size_um else None,
                    origin_um=origin if None not in origin else None,
                    resolutions=int(reader.getResolutionCount()),
                    image=image,
                    objective=find_objective(instrument, image),
                    detector=(
                        find_detector(instrument, pixels.channels[0])
                        if pixels.channels
                        else None
                    ),
                    original=original,
                )
            )
    return images, everywhere


def fits(image: VsiImage, ets: EtsFile) -> bool:
    """Whether `ets` holds `image`: its level-0 grid is the image padded by less than a
    tile, and it has as many levels as the series has resolutions."""
    rows, cols = ets.grid(0)
    tx, ty, _ = ets.header.tile
    pad_y, pad_x = rows * ty - image.size[0], cols * tx - image.size[1]
    return (
        0 <= pad_y < ty and 0 <= pad_x < tx and len(ets.levels()) == image.resolutions
    )


def match_stacks(
    images: Sequence[VsiImage], stacks: Sequence[EtsFile]
) -> dict[int, EtsFile]:
    """Series index → its ETS, where exactly one stack fits and no other series claims it.

    Bio-Formats lists every ETS as used by every series, so the match is made on
    geometry rather than on the order of the stack folders.
    """
    candidates = {
        image.series: [ets for ets in stacks if fits(image, ets)] for image in images
    }
    claims: dict[str, int] = {}
    for found in candidates.values():
        for ets in found:
            claims[ets.path] = claims.get(ets.path, 0) + 1
    matched = {}
    for image in images:
        found = candidates[image.series]
        if len(found) == 1 and claims[found[0].path] == 1:
            matched[image.series] = found[0]
        elif found:
            logger.warning(
                "%s fits %s stacks ambiguously; not converted",
                image.name, [e.path for e in found],
            )
    return matched


def numbered(original: dict[str, str], key: str) -> dict[int, str]:
    """``{n: value}`` for every ``"<key> #n"`` in `original`."""
    found = {}
    for name, value in original.items():
        match = re.fullmatch(re.escape(key) + r" #(\d+)", name)
        if match:
            found[int(match.group(1))] = value
    return found


def number(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def vsi_window(image: VsiImage) -> AcquisitionWindowInput | None:
    """From the image's creation time, which cellSens stamps when the scan starts,
    for its scanning time."""
    start = image.image.acquisition_date
    if start is None:
        return None
    if start.tzinfo is None:  # cellSens records it as "Creation time (UTC)"
        start = start.replace(tzinfo=datetime.UTC)
    seconds = number(image.original.get("Scanning Time (seconds)"))
    end = start + datetime.timedelta(seconds=seconds) if seconds else None
    return AcquisitionWindowInput(start=start, end=end)


def vsi_optikit(
    file: File, vsi_name: str, image: VsiImage, everywhere: dict[str, str]
) -> OptikitStateInput:
    """The scanner's state for one image: the run, objective, camera, and every device
    the VSI lists."""
    o = image.original
    pixels = image.image.pixels
    plane = pixels.planes[0] if pixels.planes else None
    channel = pixels.channels[0] if pixels.channels else None
    detector_settings = getattr(channel, "detector_settings", None)
    objective, detector = image.objective, image.detector

    stage = None
    if image.origin_um is not None:
        stage = StageStateInput(
            y=f"{image.origin_um[0]:g} um", x=f"{image.origin_um[1]:g} um"
        )

    hardware = [
        device(
            name,
            numbered(o, "Microscope Device Subtype").get(n, "device").lower(),
            setting("manufacturer", string=text(numbered(o, "Microscope Device Manufacturer").get(n))),
            setting("model", string=text(numbered(o, "Microscope Device Model").get(n))),
            setting("unit-id", string=text(numbered(o, "Microscope Device Unit ID").get(n))),
        )
        for n, name in sorted(numbered(o, "Microscope Device Name").items())
    ]

    return OptikitStateInput(
        stage=stage,
        devices=devices(
            device(
                "acquisition",
                "software",
                setting("source-file", string=file.name),
                setting("source-file-id", string=str(file.id)),
                setting("vsi-file", string=vsi_name),
                setting("vsi-series", number=float(image.series)),
                setting("image-name", string=image.name),
                setting("product", string=text(everywhere.get("Product Name #1"))),
                setting("product-version", string=text(everywhere.get("Product Version #1"))),
                setting("author", string=text(everywhere.get("Document Author #1"))),
                setting("size-y", number=float(image.size[0])),
                setting("size-x", number=float(image.size[1])),
                setting("physical-size-y", quantity=um(pixels.physical_size_y, pixels.physical_size_y_unit)),
                setting("physical-size-x", quantity=um(pixels.physical_size_x, pixels.physical_size_x_unit)),
                setting(
                    "scanning-time",
                    quantity=qty(number(o.get("Scanning Time (seconds)")), None, "s"),
                ),
                setting("snapshot-count", number=number(o.get("Snapshot Count"))),
            ),
            device(
                "objective",
                "objective",
                setting("model", string=text(getattr(objective, "model", None))),
                setting("magnification", number=getattr(objective, "nominal_magnification", None)),
                setting("numerical-aperture", number=getattr(objective, "lens_na", None)),
                setting(
                    "working-distance",
                    quantity=um(
                        getattr(objective, "working_distance", None),
                        getattr(objective, "working_distance_unit", None),
                    ),
                ),
                setting(
                    "tv-adapter-magnification",
                    number=number(o.get("Microscope TV Adapter Magnification")),
                ),
            ),
            device(
                "camera",
                "detector",
                setting("manufacturer", string=text(getattr(detector, "manufacturer", None))),
                setting("model", string=text(getattr(detector, "model", None))),
                setting("serial-number", string=text(getattr(detector, "serial_number", None))),
                setting("gain", number=getattr(detector_settings, "gain", None)),
                setting("binning", string=text(getattr(detector_settings, "binning", None))),
                setting(
                    "bit-depth", number=number(o.get("Microscope Camera Actual Bit Depth"))
                ),
                setting(
                    "exposure-time",
                    quantity=qty(plane.exposure_time, plane.exposure_time_unit, "s")
                    if plane is not None
                    else None,
                ),
            ),
            *hardware,
        ),
    )


@dataclass(frozen=True)
class Converted:
    image: VsiImage
    dataset: ArrayDataset
    preview: np.ndarray | None
    registered: bool


def convert_vsi_image(
    mikro: Mikro,
    file: File,
    vsi_path: str,
    image: VsiImage,
    ets: EtsFile,
    everywhere: dict[str, str],
    world: Any,
    levels: int,
    method: str,
    scratch: str,
    with_preview: bool,
) -> Converted:
    """Upload one VSI image, cropped to its true extent, and place it in `world`."""
    vsi_name = os.path.basename(vsi_path)
    stack = os.path.relpath(ets.path, os.path.dirname(vsi_path))
    fd = os.open(ets.path, os.O_RDONLY)
    try:
        data = level_array(ets, 0, fd).isel(
            y=slice(0, image.size[0]), x=slice(0, image.size[1])
        )
        pyramid = image_pyramid(data, levels or auto_levels(data.sizes), method, scratch)

        record = {
            "format": "olympus-vsi",
            "source_file": file.name,
            "source_file_id": str(file.id),
            "vsi": vsi_name,
            "series": image.series,
            "name": image.name,
            "ets": stack,
            "ets_header": ets.header.record(),
            "original": image.original,
            "global": everywhere,
        }
        dataset = mikro.create_array_dataset(
            data=pyramid[0],
            scales=scales_from(pyramid, method),
            name=f"{os.path.splitext(vsi_name)[0]} - {image.name}",
            axes=axes_for(data, long_names=AXIS_LONG_NAMES),
            anchors=[
                CoordinateAnchorInput(
                    axis_anchors=(),
                    ome_metadata=OmeMetadataInput(metadata_string=json.dumps(record)),
                    microscope=vsi_optikit(file, vsi_name, image, everywhere),
                    acquisition_window=vsi_window(image),
                ),
                *channel_anchors(pyramid),
            ],
            source_files=[
                SourceFileInput(
                    file=file.id,
                    series_identifier=f"{vsi_name}:{image.series}",
                    value_relation=ValueRelation.IDENTICAL,
                )
            ],
        )
        picture = preview(pyramid) if with_preview else None
    finally:
        os.close(fd)

    if image.pixel_um is None:
        logger.info("%s has no pixel size; staged in its own pixel grid", image.name)
        return Converted(image, dataset, picture, False)
    if image.origin_um is None:
        logger.info("%s has no stage position; not placed in the slide space", image.name)
        return Converted(image, dataset, picture, False)
    world.register(
        dataset,
        validity=PlacementValidity.INFERRED,
        scale={"y": image.pixel_um[0], "x": image.pixel_um[1]},
        y=image.origin_um[0],
        x=image.origin_um[1],
    )
    return Converted(image, dataset, picture, True)


def convert_vsi(
    mikro: Mikro,
    file: File,
    vsi_path: str,
    task: Task,
    levels: int,
    method: str,
    stage_scene: bool,
    world_name: str,
    snapshot: bool,
    scratch: str,
) -> list[ArrayDataset]:
    """Every image of one ``.vsi`` whose ETS is beside it, placed and staged together."""
    stem = os.path.splitext(os.path.basename(vsi_path))[0]
    folder = os.path.join(os.path.dirname(vsi_path), f"_{stem}_")
    if not os.path.isdir(folder):
        raise ValueError(f"{os.path.basename(vsi_path)} has no _{stem}_ folder beside it")

    images, everywhere = read_vsi(vsi_path)
    stacks = []
    for path in sorted(glob.glob(os.path.join(folder, "*", "*.ets"))):
        if os.path.basename(path).startswith("._"):  # macOS AppleDouble debris
            continue
        try:
            ets = read_ets(path)
            check_readable(ets)
        except (ValueError, struct.error) as exc:  # struct.error: a file too short to be one
            logger.info("Skipping %s", exc)
            continue
        stacks.append(ets)
    matched = match_stacks(images, stacks)
    for image in images:
        if image.series not in matched:
            logger.info("%s (series %s) has no ETS here; not converted", image.name, image.series)

    world = space_3d(mikro, world_name or f"{stem} (micrometers)", unit="micrometer")
    entries: list[Converted] = []
    for done, image in enumerate(i for i in images if i.series in matched):
        task.progress(10 + int(80 * done / len(matched)), f"Converting {image.name}")
        try:
            entries.append(
                convert_vsi_image(
                    mikro, file, vsi_path, image, matched[image.series], everywhere,
                    world, levels, method, scratch, snapshot and stage_scene,
                )
            )
        except Exception:  # one image must not cost the others
            logger.exception("%s failed", image.name)

    if stage_scene:
        stage_vsi(mikro, stem, world, entries, scratch)
    return [entry.dataset for entry in entries]


def stage_vsi(
    mikro: Mikro, stem: str, world: Any, entries: Sequence[Converted], scratch: str
) -> None:
    """The placed images in one scene, coarsest first so the finest scan is on top; any
    other image in a scene of its own pixel grid."""
    placed = sorted(
        (e for e in entries if e.registered), key=lambda e: -min(e.image.pixel_um)
    )
    try:
        if placed:
            picture = None
            if all(e.preview is not None for e in placed):
                picture = mosaic(
                    [
                        Placed(
                            e.preview,
                            e.image.origin_um,
                            (
                                e.image.pixel_um[0] * e.image.size[0] / e.preview.shape[0],
                                e.image.pixel_um[1] * e.image.size[1] / e.preview.shape[1],
                            ),
                        )
                        for e in placed
                    ]
                )
            compose_scene(
                mikro, f"{stem} (slide)", world, [e.dataset for e in placed], picture, scratch
            )
        for e in entries:
            if not e.registered and e.dataset.intrinsic_system is not None:
                compose_scene(
                    mikro,
                    e.dataset.name,
                    e.dataset.intrinsic_system,
                    [e.dataset],
                    e.preview,
                    scratch,
                )
    except Exception:  # the datasets are uploaded; a scene is not worth them
        logger.exception("Could not stage %s", stem)


@app.action(
    name="Convert Olympus VSI archive to Datasets",
    description=(
        "Read a zip of an Olympus cellSens .vsi and its _Image_N_ folder, and upload every "
        "image (label, overview, scans) as a pyramided RGB dataset: cropped to its true "
        "extent, calibrated, placed at its stage position in one micrometer space, with "
        "the objective, camera and scanner state, and staged together in one scene."
    ),
    collections=["conversion"],
    logo=logo_of("convert_vsi_archive_to_datasets"),
)
def convert_vsi_archive_to_datasets(
    file: Annotated[File, Requires(key=EXTENSION, operator=DescriptorOperator.IN, value=["zip"])],
    mikro: Mikro,
    task: Task,
    levels: int = 0,
    method: str = "mean",
    stage_scene: bool = True,
    world_name: str = "",
    snapshot: bool = True,
) -> list[ArrayDataset]:
    """Every ``.vsi`` in the archive, each with the ``_<name>_`` folder beside it."""
    assert file.store, "No file provided"
    task.progress(0, "Downloading archive")
    with file.as_path() as path:
        scratch = os.path.dirname(path)
        root = os.path.join(scratch, "archive")
        task.progress(3, "Unpacking")
        with zipfile.ZipFile(path) as archive:
            archive.extractall(root)  # zipfile drops absolute and ".." components
        os.remove(path)

        vsis = sorted(
            path
            for path in glob.glob(os.path.join(root, "**", "*.vsi"), recursive=True)
            if "__MACOSX" not in path.split(os.sep)
            and not os.path.basename(path).startswith("._")
        )
        if not vsis:
            raise ValueError(f"{file.name} holds no .vsi file")
        datasets = []
        for vsi in vsis:
            datasets += convert_vsi(
                mikro, file, vsi, task, levels, method, stage_scene, world_name,
                snapshot, scratch,
            )
    if not datasets:
        raise RuntimeError(f"No image of {file.name} converted")
    task.progress(100, f"Converted {len(datasets)} dataset(s)")
    return datasets


if __name__ == "__main__":
    run(app)
