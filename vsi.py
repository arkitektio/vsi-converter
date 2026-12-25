"""The ``.vsi`` of an Olympus cellSens slide, read natively.

A ``.vsi`` is a TIFF (its own IFDs hold only the macro image) whose metadata is a binary
tag tree after the 8-byte header. This walks that tree as Bio-Formats' CellSensReader
(8.5.0) ``readTags`` does, keeping what the converter uses: one :class:`VsiImage` per
image that has pixels in an ETS, and the original metadata under the same keys.
"""

from __future__ import annotations

import datetime
import math
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vsi_devices import Device, FocusMap, Slide, read_slide
from vsi_tags import TAG_NAMES

# Field types.
CHAR, UCHAR, SHORT, USHORT, INT, UINT, LONG, ULONG = 1, 2, 3, 4, 5, 6, 7, 8
FLOAT, DOUBLE, BOOLEAN, TCHAR, DWORD, TIMESTAMP, DATE = 9, 10, 12, 13, 14, 17, 18
RGB, BGR, UNICODE_TCHAR = 269, 270, 8192
INTS = {INT, UINT, DWORD, 271, 272, 273}
LONGS = {LONG, ULONG, TIMESTAMP}
INT_ARRAYS = {256, 257, 258, 259, 267, 274, 275, 276, 277, 8195, 8199, 8200, 8470}
DOUBLE_ARRAYS = {11, 260, 261, 262, 263, 264, 265, 266, 268, 279, 280}

# Volume kinds.
NEW_VOLUME_HEADER, PROPERTY_SET_VOLUME, NEW_MDIM_VOLUME_HEADER = 0, 1, 2

# Tags.
IMAGE_FRAME_VOLUME = 2002
DIMENSION_DESCRIPTION_VOLUME = 2007
EXTERNAL_FILE_PROPERTIES = 2018
DOCUMENT_PROPERTIES = 2109
SLIDE_PROPERTIES = 2062
DOCUMENT_TIME = 14
CREATION_TIME = 2015
IMAGE_BOUNDARY = 2053
TILE_ORIGIN = 2410
RWC_FRAME_ORIGIN = 2018
RWC_FRAME_SCALE = 2019
STACK_NAME = 2030
STACK_TYPE = 2074
CHANNEL_NAME = 2419
DIMENSION_MEANING = 2023
HAS_EXTERNAL_FILE = 20005
EXPOSURE_TIME = 100002
CAMERA_GAIN = 100003
CAMERA_OFFSET = 100004
RED_GAIN = 100007
X_BINNING = 100015
Y_BINNING = 100016
OBJECTIVE_MAG = 120060
NUMERICAL_APERTURE = 120061
WORKING_DISTANCE = 120062
OBJECTIVE_NAME = 120063
OBJECTIVE_TYPE = 120064
REFRACTIVE_INDEX = 120079
DEVICE_NAME = 120116
DEVICE_ID = 120129
DEVICE_SUBTYPE = 120130
DEVICE_MANUFACTURER = 120133
VALUE = 268435458
END_OF_VOLUME = -494804095

VOLUME_PREFIXES = {
    2043: "Microscope ",
    2417: "Channel Wavelength ",
    WORKING_DISTANCE: "Objective Working Distance ",
    2017: "Timestamp ",
    20051: "Calibration Function ",
}
MDIM_PREFIXES = {2012: "Z start position", 2013: "Z increment", 2014: "Z value"}
DEVICE_SUBTYPES = {
    0: "Camera", 10000: "Stage", 20000: "Objective revolver", 20001: "TV Adapter",
    20002: "Filter Wheel", 20003: "Lamp", 20004: "Aperture Stop", 20005: "Shutter",
    20006: "Objective", 20007: "Objective Changer", 20008: "TopLens", 20009: "Prism",
    20010: "Zoom", 20011: "DSU", 20012: "ZDC", 20050: "Stage Insert",
    30000: "Slide Loader", 40000: "Manual Control", 40500: "Microscope Frame",
}
STACK_TYPES = {
    0: "Default image", 1: "Overview image", 2: "Sample mask", 4: "Focus image",
    8: "EFI sharpness map", 16: "EFI height map", 32: "EFI texture map", 64: "EFI stack",
    256: "Macro image",
}


@dataclass
class VsiImage:
    """One image of a ``.vsi``: what it says of an image whose pixels are an ETS."""

    series: int
    name: str
    #: ``(y, x)``: the true extent, inside the ETS tile grid.
    size: tuple[int, int]
    #: ``(y, x)`` µm per pixel, or None.
    pixel_um: tuple[float, float] | None = None
    #: ``(y, x)`` stage position of pixel (0, 0) in µm, or None.
    origin_um: tuple[float, float] | None = None
    acquired: datetime.datetime | None = None
    objective: str | None = None
    magnification: float | None = None
    numerical_aperture: float | None = None
    working_distance_um: float | None = None
    camera_manufacturer: str | None = None
    camera_model: str | None = None
    camera_serial: str | None = None
    #: The red channel's gain, which Bio-Formats reports as the detector's.
    gain: float | None = None
    binning: str | None = None
    exposure_s: float | None = None
    #: The image's original metadata, keyed as Bio-Formats keys it.
    original: dict[str, str] = field(default_factory=dict)
    #: What cellSens calls its channel, "BF".
    channel: str | None = None
    #: Every device of the scanner, as it stood for this image.
    devices: tuple[Device, ...] = ()
    #: Where the stage and the focus were for each of its snapshots.
    focus: FocusMap | None = None


class _Pyramid:
    """What the tag tree says of one image, as it is walked."""

    def __init__(self) -> None:
        self.name: str | None = None
        self.width: int | None = None
        self.height: int | None = None
        self.origin: tuple[float, float] | None = None
        self.scale: tuple[float, float] | None = None
        self.acquired: int | None = None
        self.magnification: float | None = None
        self.numerical_aperture: float | None = None
        self.working_distance: float | None = None
        self.objective_names: list[str] = []
        self.objective_types: list[int] = []
        self.device_types: list[str] = []
        self.device_ids: list[str] = []
        self.device_names: list[str] = []
        self.device_manufacturers: list[str] = []
        self.binning: list[int | None] = [None, None]
        self.red_gain: float | None = None
        self.exposures: list[int] = []
        self.other_exposures: list[int] = []
        self.default_exposure: int | None = None
        self.original: dict[str, list[str]] = {}


class _Stop(Exception):
    """Ends the current volume, as any exception in Bio-Formats' ``readTags`` does."""


def java_double(value: float, single: bool = False) -> str:
    """`value` as Java's ``String.valueOf`` writes a double (or a float)."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if value == 0:
        return "-0.0" if math.copysign(1, value) < 0 else "0.0"
    number = np.float32(value) if single else np.float64(value)
    if 1e-3 <= abs(value) < 1e7:
        return np.format_float_positional(number, unique=True, trim="0")
    mantissa, exponent = np.format_float_scientific(number, unique=True, trim="0").split("e")
    return f"{mantissa}E{int(exponent)}"


def _iso(seconds: int) -> str:
    return datetime.datetime.fromtimestamp(seconds, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S")


def _double(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _add(table: dict[str, list[str]], key: str, value: str) -> None:
    table.setdefault(key.strip(), []).append(value)


def flatten(table: dict[str, list[str]]) -> dict[str, str]:
    """One value as ``key``, several as ``key #1`` …, zero-padded, as Bio-Formats does."""
    flat = {}
    for key, values in table.items():
        if len(values) == 1:
            flat[key] = values[0]
            continue
        width = len(str(len(values)))
        for i, value in enumerate(values, 1):
            flat[f"{key} #{i:0{width}d}"] = value
    return flat


class _TagReader:
    def __init__(self, data: bytes, order: str) -> None:
        self.data = data
        self.order = order
        self.pos = 0
        self.pyramids: list[_Pyramid] = []
        self.global_meta: dict[str, list[str]] = {}
        self.index = -1
        self.previous_tag = 0
        self.in_dimensions = False

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise _Stop
        (value,) = struct.unpack_from(self.order + fmt, self.data, self.pos)
        self.pos += size
        return value

    def read_tags(self, populate: bool, prefix: str) -> None:
        try:
            self._read_tags(populate, prefix)
        except (_Stop, ValueError, IndexError, struct.error):
            pass

    def _read_tags(self, populate: bool, prefix: str) -> None:
        length = len(self.data)
        fp = self.pos
        if fp + 24 >= length:
            return
        self.unpack("h")  # header size, 24
        self.unpack("h")  # version
        self.unpack("i")  # volume version
        data_offset = self.unpack("q")
        flags = self.unpack("i")
        self.pos += 4
        count = flags & 0xFFFFFFF
        if fp + data_offset < 0:
            return
        self.pos = fp + data_offset
        if self.pos >= length or count > length:
            return

        for _ in range(count):
            if self.pos + 16 >= length:
                break
            field_type = self.unpack("i")
            tag = self.unpack("i")
            next_field = self.unpack("I")
            data_size = self.unpack("i")

            extra_tag = bool(field_type & 0x8000000)
            extended = bool(field_type & 0x10000000)
            inline = bool(field_type & 0x40000000)
            real_type = field_type & 0xFFFFFF
            if extra_tag:
                self.unpack("i")  # a second tag, which nothing here reads

            if tag < 0:
                if not inline and data_size + self.pos < length:
                    self.pos += data_size
                return

            if tag == EXTERNAL_FILE_PROPERTIES and self.previous_tag == IMAGE_FRAME_VOLUME:
                self.index += 1
            elif tag in (DOCUMENT_PROPERTIES, SLIDE_PROPERTIES):
                self.index = -1
            self.previous_tag = tag
            while self.index >= len(self.pyramids):
                self.pyramids.append(_Pyramid())

            stored = None
            if extended and real_type == NEW_VOLUME_HEADER:
                if tag == DIMENSION_DESCRIPTION_VOLUME:
                    self.in_dimensions = True
                end = self.pos + data_size
                while self.pos < end and self.pos < length:
                    start = self.pos
                    self.read_tags(populate or self.in_dimensions, VOLUME_PREFIXES.get(tag, ""))
                    if start >= self.pos:
                        break
                if tag == DIMENSION_DESCRIPTION_VOLUME:
                    self.in_dimensions = False
            elif extended and real_type in (PROPERTY_SET_VOLUME, NEW_MDIM_VOLUME_HEADER):
                name = prefix
                if real_type == NEW_MDIM_VOLUME_HEADER:
                    name = VOLUME_PREFIXES.get(tag, "") or MDIM_PREFIXES.get(tag, "")
                self.read_tags(tag != 2037, name)
            else:
                stored = self._field(tag, real_type, inline, data_size, populate, prefix)

            if self.in_dimensions:
                if self.index < 0:  # Bio-Formats indexes pyramid -1 here, and stops
                    raise _Stop
                if tag == DIMENSION_MEANING and stored is not None:
                    try:
                        dimension = int(stored)
                    except ValueError:
                        dimension = -1
                    if dimension not in (1, 2, 3, 4):
                        raise _Stop

            if next_field == 0 or tag == END_OF_VOLUME:
                if 0 <= fp + data_size and fp + data_size + 32 < length:
                    self.pos = fp + data_size + 32
                return
            if 0 <= fp + next_field < length:
                self.pos = fp + next_field
            else:
                break

    def _field(
        self, tag: int, kind: int, inline: bool, size: int, populate: bool, prefix: str
    ) -> str:
        pyramid = self.pyramids[self.index] if self.index >= 0 else None
        value = str(size) if inline else " "
        if not inline and size > 0:
            value = self._value(tag, kind, size, pyramid)

        if pyramid is not None:
            try:
                value = self._note(pyramid, tag, value, prefix)
            except ValueError:
                pass
        if tag in (DOCUMENT_TIME, CREATION_TIME):
            value = _iso(int(value))

        name = TAG_NAMES.get(tag)
        if name is not None and populate:
            if pyramid is not None:
                _add(pyramid.original, prefix + name, value)
            elif tag != VALUE or prefix:
                _add(self.global_meta, prefix + name, value)
        return value

    def _value(self, tag: int, kind: int, size: int, pyramid: _Pyramid | None) -> str:
        if kind in (CHAR, UCHAR):
            return str(self.unpack("B"))
        if kind in (SHORT, USHORT):
            return str(self.unpack("h"))
        if kind in INTS:
            return str(self.unpack("i"))
        if kind in LONGS:
            return str(self.unpack("q"))
        if kind == FLOAT:
            return java_double(self.unpack("f"), single=True)
        if kind in (DOUBLE, DATE):
            return java_double(self.unpack("d"))
        if kind == BOOLEAN:
            return "true" if self.unpack("B") else "false"
        if kind in (TCHAR, UNICODE_TCHAR):
            raw = self.data[self.pos : self.pos + size]
            self.pos += size
            encoding = "utf-16-le" if kind == UNICODE_TCHAR and size % 2 == 0 else "utf-8"
            value = raw.decode(encoding, errors="replace").replace("\0", "").strip()
            if pyramid is not None and tag == STACK_NAME and value != "0" and pyramid.name is None:
                pyramid.name = value
            return value
        if kind in INT_ARRAYS:
            values = [self.unpack("i") for _ in range(size // 4)]
            if pyramid is not None and tag == IMAGE_BOUNDARY and pyramid.width is None:
                pyramid.width, pyramid.height = values[2], values[3]
            return _sequence([str(v) for v in values])
        if kind in DOUBLE_ARRAYS:
            values = [self.unpack("d") for _ in range(size // 8)]
            if pyramid is not None and tag == RWC_FRAME_SCALE and pyramid.scale is None:
                pyramid.scale = (values[0], values[1])
            elif pyramid is not None and tag == RWC_FRAME_ORIGIN and pyramid.origin is None:
                pyramid.origin = (values[0], values[1])
            return _sequence([java_double(v) for v in values])
        if kind in (RGB, BGR):
            first, second, third = (self.unpack("B") for _ in range(3))
            red, green, blue = (first, second, third) if kind == RGB else (third, second, first)
            return f"red = {red}, green = {green}, blue = {blue}"
        return " "

    def _note(self, p: _Pyramid, tag: int, value: str, prefix: str) -> str:
        """Keep what the converter uses; the stack type and device subtype are renamed."""
        if tag == STACK_TYPE:
            return STACK_TYPES.get(int(value), value)
        if tag == DEVICE_SUBTYPE:
            value = DEVICE_SUBTYPES.get(int(value), value)
            p.device_types.append(value)
        elif tag == DEVICE_ID:
            p.device_ids.append(value)
        elif tag == DEVICE_NAME:
            p.device_names.append(value)
        elif tag == DEVICE_MANUFACTURER:
            p.device_manufacturers.append(value)
        elif tag == EXPOSURE_TIME and not prefix:
            p.exposures.append(int(value))
        elif tag == EXPOSURE_TIME:
            p.default_exposure = int(value)
            p.other_exposures.append(p.default_exposure)
        elif tag == CREATION_TIME and p.acquired is None:
            p.acquired = int(value)
        elif tag == OBJECTIVE_MAG:
            p.magnification = _double(value)
        elif tag == NUMERICAL_APERTURE:
            p.numerical_aperture = _double(value)
        elif tag == WORKING_DISTANCE:
            p.working_distance = _double(value)
        elif tag == OBJECTIVE_NAME:
            p.objective_names.append(value)
        elif tag == OBJECTIVE_TYPE:
            p.objective_types.append(int(value))
        elif tag == X_BINNING:
            p.binning[0] = int(value)
        elif tag == Y_BINNING:
            p.binning[1] = int(value)
        elif tag == RED_GAIN:
            p.red_gain = _double(value)
        elif tag == VALUE and prefix.startswith("Objective Working Distance"):
            p.working_distance = _double(value)
        return value


def _sequence(values: list[str]) -> str:
    return f"({', '.join(values)})" if len(values) > 1 else "".join(values)


def _image(series: int, p: _Pyramid, names: list[str | None], slide: Slide) -> VsiImage:
    name = p.name or f"series {series}"
    if name in ("Overview", "Label"):
        name = name.lower()
    elif names.count(p.name) > 1:
        name += f" #{series}"
    camera = next((q for q, kind in enumerate(p.device_types) if kind == "Camera"), None)

    def device(values: list[str]) -> str | None:
        return values[camera] if camera is not None and camera < len(values) else None

    exposure = (p.exposures or p.other_exposures or [p.default_exposure])[0]
    said = next(
        (one for one in slide.images if (one.name, one.acquired) == (p.name, p.acquired)), None
    )
    pixel_um = (p.scale[1], p.scale[0]) if p.scale and min(p.scale) > 0 else None
    origin_um = (p.origin[1], p.origin[0]) if p.origin else None
    extent_um = pixel_um and (p.height * pixel_um[0], p.width * pixel_um[1])
    return VsiImage(
        series=series,
        name=name,
        size=(p.height, p.width),
        pixel_um=pixel_um,
        origin_um=origin_um,
        acquired=(
            datetime.datetime.fromtimestamp(p.acquired, datetime.UTC)
            if p.acquired is not None
            else None
        ),
        objective=next(
            (n for n, kind in zip(p.objective_names, p.objective_types) if kind == 1), None
        ),
        magnification=p.magnification,
        numerical_aperture=p.numerical_aperture,
        working_distance_um=p.working_distance,
        camera_manufacturer=device(p.device_manufacturers),
        camera_model=device(p.device_names),
        camera_serial=device(p.device_ids),
        gain=p.red_gain,
        binning=f"{p.binning[0]}x{p.binning[1]}" if None not in p.binning else None,
        exposure_s=exposure / 1e6 if exposure is not None else None,
        original=flatten(p.original),
        channel=said and said.channel,
        devices=said.devices if said else (),
        focus=next(
            (one for one in slide.focus_maps if extent_um and one.covers(origin_um, extent_um)),
            None,
        ),
    )


def read_vsi(path: str) -> tuple[list[VsiImage], dict[str, str], Slide]:
    """Every image of `path` that has an extent, the file's global metadata, and what it says
    of the slide beside that."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] not in (b"II", b"MM"):
        raise ValueError(f"{path} is not a VSI file (no TIFF header)")
    reader = _TagReader(data, "<" if data[:2] == b"II" else ">")
    reader.pos = 8
    reader.read_tags(False, "")

    slide = read_slide(data)
    names = [p.name for p in reader.pyramids]
    images = [
        _image(series, p, names, slide)
        for series, p in enumerate(reader.pyramids)
        if p.width and p.height
    ]
    return images, flatten(reader.global_meta), slide
