"""What the ``.vsi`` says of the scanner for each image, device by device.

`vsi.py` reads the tag tree as Bio-Formats does, into flat keys: ``Device Position #3`` is the
third device that has a position, and which one that is, nobody can tell any more. This keeps
each device with its own properties, the tags Bio-Formats has no name for with their number,
and the focus map cellSens lays over the snapshots of a scan.

Every volume of the tree begins with the same four bytes, so the few that matter here are found
without walking all of it.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vsi_tags import TAG_NAMES

# Tags.
FRAME_DATA, FRAME_PROPERTIES, FRAME_EXTENT = 2016, 2037, 2053
CREATION_TIME, ORIGIN, SCALE, NAME, IMAGE_TYPE = 2015, 2018, 2019, 2030, 2074
DEVICES, CHANNEL, SLIDE = 2043, 2419, 2062
VALUE_SCALE, VALUE_RANGE = 20054, 20051
DEVICE_NAME, DEVICE_UNIT, DEVICE_KIND = 120116, 120129, 120130
DEVICE_PROPERTIES, DEVICE_MODEL, DEVICE_MAKER = 120114, 120132, 120133
POSITION, LAMP_INTENSITY, INTENSITY_PERCENT = 120001, 121131, 121132
SLOT_HOLDS, REFRACTIVE_INDEX = 120063, 120079
PREAMP_GAIN, EXPOSURE_US, EXPOSURE_NS = 100085, 100002, 100100
#: A focus point: where on the slide, and how high the focus was found there.
POINT_AT, POINT_HEIGHT = 183521, 183520
#: A value with its unit is a small set of its own.
UNIT_OF, VALUE_OF = 268435456, 268435458

FOCUS_MAP = 4  # an `IMAGE_TYPE`

#: What tags are that Bio-Formats has no name for, as far as the slides show.
OWN_NAMES = {INTENSITY_PERCENT: "Intensity", EXPOSURE_NS: "Exposure time (nanoseconds)"}

#: What a device is.
CAMERA, NOSEPIECE, ADAPTER, TURRET, LAMP, APERTURE, SHUTTER, POLARIZER, TOP_LENS = (
    0, 20000, 20001, 20002, 20003, 20004, 20005, 20006, 20008,
)  # fmt: skip

KINDS = {
    CAMERA: "camera", NOSEPIECE: "nosepiece", ADAPTER: "camera adapter", TURRET: "turret or wheel",
    LAMP: "lamp", APERTURE: "aperture stop", SHUTTER: "shutter", POLARIZER: "polarizer",
    TOP_LENS: "condenser top lens", 20050: "sample holder", 40500: "microscope",
}  # fmt: skip

_ONE = {
    1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "q", 8: "Q", 9: "f", 10: "d",
    14: "I", 17: "q", 18: "d", 271: "i", 272: "i", 273: "i",
}  # fmt: skip
_INTS = {256, 257, 258, 259, 267, 274, 275, 276, 277, 8195, 8199, 8200, 8470}
_DOUBLES = {11, 260, 261, 262, 263, 264, 265, 266, 268, 279, 280}

Tags = dict[int, Any]


@dataclass(frozen=True)
class Device:
    """One device of the scanner, as it stood when an image was made."""

    name: str
    kind: int | None = None
    maker: str | None = None
    model: str | None = None
    unit: int | None = None
    tags: Mapping[int, Any] = field(default_factory=dict)

    @property
    def on(self) -> bool | None:
        """Whether it was switched on, or swung in; None where it has no such position."""
        return {0: False, 1: True}.get(self.tags.get(POSITION))

    @property
    def intensity(self) -> float | None:
        """A lamp's share of full power, 0-1."""
        said = self.tags.get(INTENSITY_PERCENT)
        percent = said.get(VALUE_OF) if isinstance(said, dict) else None
        return None if percent is None else round(percent / 100, 6)

    @property
    def holds(self) -> str | None:
        """What a turret or wheel had where the light goes."""
        return self.tags.get(SLOT_HOLDS) if self.kind == TURRET else None

    def record(self) -> dict[str, Any]:
        """All that is said of it, for the image's metadata."""
        properties = named(self.tags)
        if self.kind == TURRET:  # Bio-Formats knows this tag from the nosepiece only
            properties.pop(TAG_NAMES[SLOT_HOLDS], None)
        said = {
            "name": self.name,
            "kind": KINDS.get(self.kind, self.kind),
            "manufacturer": self.maker,
            "model": self.model,
            "unit_id": self.unit,
            "holds": self.holds,
            "properties": properties,
        }
        return {name: value for name, value in said.items() if value not in (None, {})}


@dataclass(frozen=True)
class FocusMap:
    """One cell per snapshot of a scan: where the stage stood for it, and the focus."""

    #: ``(y, x)`` of the first cell's corner, and from one cell to the next, in µm.
    origin_um: tuple[float, float]
    pitch_um: tuple[float, float]
    #: By row and column, in µm.
    heights_um: tuple[tuple[float, ...], ...]

    @property
    def cells(self) -> tuple[int, int]:
        return len(self.heights_um), len(self.heights_um[0])

    def record(self, points: Sequence[tuple[float, float, float]]) -> dict[str, Any]:
        """The map, and the points it was made from, for the image's metadata."""
        return {
            "origin_yx_um": self.origin_um,
            "pitch_yx_um": self.pitch_um,
            "heights_um": self.heights_um,
            "points": [{"x_um": x, "y_um": y, "height_um": height} for x, y, height in points],
        }

    def covers(self, origin_um: Sequence[float] | None, extent_um: Sequence[float]) -> bool:
        """Whether its cells are the snapshots of an image that begins there and is that big."""
        return origin_um is not None and all(
            abs(mine - its) < 1 and abs(step * count - size) < step / 10
            for mine, its, step, count, size in zip(
                self.origin_um, origin_um, self.pitch_um, self.cells, extent_um, strict=True
            )
        )


@dataclass(frozen=True)
class Said:
    """What the file says of an image beside what Bio-Formats reads."""

    name: str | None
    acquired: int | None
    channel: str | None
    devices: tuple[Device, ...]


@dataclass(frozen=True)
class Slide:
    """What the file says of the whole slide."""

    images: tuple[Said, ...] = ()
    focus_maps: tuple[FocusMap, ...] = ()
    #: ``(x, y, height)`` in µm of each point the focus was found at.
    focus_points: tuple[tuple[float, float, float], ...] = ()
    tags: Mapping[int, Any] = field(default_factory=dict)


def named(tags: Mapping[int, Any]) -> dict[str, Any]:
    """Tags by their name, and by their number where nobody named them."""
    out = {}
    for tag, value in tags.items():
        if isinstance(value, dict):
            value = quantity(value) or named(value)
        elif isinstance(value, bytes):
            continue
        if value not in (None, "", {}):
            out[OWN_NAMES.get(tag) or TAG_NAMES.get(tag) or f"tag {tag}"] = value
    return out


def quantity(value: Mapping[int, Any]) -> str | float | None:
    """A value with its unit, "60 %"; None for a set that is no such thing."""
    if VALUE_OF not in value:
        return None
    number, unit = value[VALUE_OF], value.get(UNIT_OF)
    said = re.fullmatch(r"10\^(-?\d+)(.+)\^1", unit or "")
    if said is None or not isinstance(number, (int, float)):
        return number
    prefix = {"-9": "n", "-6": "u", "-3": "m", "0": ""}.get(said[1])
    if prefix is None or said[2] in ("#", "x"):
        return number
    return f"{number:.9g} {prefix}{said[2]}"


class _Volumes:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.order = "<" if data[:2] == b"II" else ">"
        #: The size of its header, 24, and "SI".
        self.mark = struct.pack(self.order + "h", 24) + (b"IS" if self.order == "<" else b"SI")

    def _at(self, fmt: str, at: int) -> Any:
        return struct.unpack_from(self.order + fmt, self.data, at)[0]

    def volumes(self) -> Iterator[int]:
        at = self.data.find(self.mark)
        while at >= 0:
            yield at
            at = self.data.find(self.mark, at + 1)

    def fields(self, at: int) -> Iterator[tuple[int, int, int, int, bool]]:
        """The fields of the volume here: tag, type, where its data is and how much, and
        whether that is a set of its own."""
        try:
            place = at + self._at("q", at + 8)
            for _ in range(self._at("i", at + 16) & 0xFFFFFFF):
                kind, tag = self._at("i", place), self._at("i", place + 4)
                following, size = self._at("I", place + 8), self._at("i", place + 12)
                data = place + (20 if kind & 0x8000000 else 16)
                if tag < 0:
                    return
                if kind & 0x40000000:  # the value stands where its size would
                    yield tag, -(kind & 0xFFFFFF), size, 0, False
                else:
                    set_ = bool(kind & 0x10000000) and kind & 0xFFFFFF in (1, 2)
                    yield tag, kind & 0xFFFFFF, data, size, set_
                if not following:
                    return
                place = at + following
        except struct.error:
            return

    def read(self, at: int, depth: int = 0) -> Tags:
        """The fields of a property set, and of those in it."""
        out: Tags = {}
        for tag, kind, data, size, set_ in self.fields(at):
            if set_:
                value = self.read(data, depth + 1) if depth < 8 else None
            elif kind < 0:
                value = bool(data) if kind == -12 else data
            else:
                value = self._value(kind, data, size)
            out.setdefault(tag, value)
        return out

    def _value(self, kind: int, at: int, size: int) -> Any:
        if size <= 0:
            return None
        try:
            if kind in _ONE:
                return self._at(_ONE[kind], at)
        except struct.error:
            return None
        raw = self.data[at : at + size]
        if kind == 12:
            return bool(raw[0])
        if kind in (13, 8192):
            wide = kind == 8192 or b"\0" in raw[1:2]
            text = raw.decode("utf-16-le" if wide else "utf-8", "replace")
            return text.split("\0")[0].strip() or None
        for kinds, fmt, width in ((_INTS, "i", 4), (_DOUBLES, "d", 8)):
            if kind in kinds and len(raw) == size:
                return list(struct.unpack(f"{self.order}{size // width}{fmt}", raw[: size // width * width]))
        return raw


def _devices(tags: Mapping[int, Any]) -> tuple[Device, ...]:
    return tuple(
        Device(
            name=one[DEVICE_NAME],
            kind=one.get(DEVICE_KIND),
            maker=one.get(DEVICE_MAKER),
            model=one.get(DEVICE_MODEL),
            unit=one.get(DEVICE_UNIT),
            tags=one.get(DEVICE_PROPERTIES) or {},
        )
        for one in tags.values()
        if isinstance(one, dict) and one.get(DEVICE_NAME)
    )


def read_slide(data: bytes) -> Slide:
    """What the scanner said of each image, and of the slide."""
    file = _Volumes(data)
    images: list[Said] = []
    maps: list[FocusMap] = []
    points: list[tuple[float, float, float]] = []
    slide: Tags = {}
    frame: tuple[int, int, int] | None = None  # the last one kept in the file itself
    for at in file.volumes():
        tags = {tag: (kind, place, size, set_) for tag, kind, place, size, set_ in file.fields(at)}
        if FRAME_PROPERTIES in tags and FRAME_DATA in tags:
            extent = file.read(tags[FRAME_PROPERTIES][1]).get(FRAME_EXTENT)
            _, place, _, _ = tags[FRAME_DATA]
            frame = (place, extent[2], extent[3]) if extent and len(extent) == 4 else None
        elif SCALE in tags and ORIGIN in tags and NAME in tags:
            own = file.read(at)
            if own.get(IMAGE_TYPE) == FOCUS_MAP and frame is not None:
                if (found := _focus_map(file, own, frame)) is not None and found not in maps:
                    maps.append(found)
            elif own.get(DEVICES):
                said = Said(
                    own.get(NAME), own.get(CREATION_TIME), own.get(CHANNEL), _devices(own[DEVICES])
                )
                if said not in images:
                    images.append(said)
        elif POINT_AT in tags and POINT_HEIGHT in tags:
            own = file.read(at)
            there, height = own[POINT_AT].get(VALUE_OF), own[POINT_HEIGHT].get(VALUE_OF)
            if there and len(there) == 2 and height is not None:
                point = (*(round(one, 3) for one in there), round(height, 3))
                if point not in points:
                    points.append(point)
        elif SLIDE in tags and tags[SLIDE][3] and not slide:
            slide = file.read(tags[SLIDE][1])
    return Slide(tuple(images), tuple(maps), tuple(points), slide)


def _focus_map(file: _Volumes, tags: Tags, frame: tuple[int, int, int]) -> FocusMap | None:
    """The map, in the units its scale says: of the lowest value a pixel can have, and of the
    highest."""
    place, width, height = frame
    span = ((tags.get(VALUE_SCALE) or {}).get(VALUE_RANGE) or {}).get(VALUE_OF)
    raw = file.data[place : place + width * height * 2]
    if not (width and height and span and len(span) == 4) or len(raw) < width * height * 2:
        return None
    low, at_low, high, at_high = span
    if high <= low:
        return None
    values = [
        round(at_low + (pixel - low) * (at_high - at_low) / (high - low), 3)
        for pixel in struct.unpack(f"{file.order}{width * height}H", raw)
    ]
    (x, y), (step_x, step_y) = tags[ORIGIN], tags[SCALE]
    return FocusMap(
        origin_um=(y, x),
        pitch_um=(step_y, step_x),
        heights_um=tuple(
            tuple(values[row * width : (row + 1) * width]) for row in range(height)
        ),
    )
