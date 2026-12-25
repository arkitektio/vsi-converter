"""How an image of a slide was recorded, as its ``.vsi`` says.

For each image cellSens writes down every device of the scanner as it stood then: which lamp was
on and how bright, what was swung in, what each wheel held, the objective, the TV adapter and
the camera with its exposure and gains. A scan has a focus map beside it, with one cell per
snapshot, which is also the grid the stage went over.

The blocks: what was held, around loops over the rows and columns of snapshots, and in them one
read of the camera. Without a focus map it is one loop, over as many snapshots as the file says.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mikro.api.schema import (
    ApertureInput,
    CameraInput,
    ChangerInput,
    ConstantValueInput,
    FilterInput,
    InstrumentSlotInput,
    KnownBy,
    LampInput,
    LensInput,
    LensNominalInput,
    LightRole,
    LinearValueInput,
    ListValueInput,
    LoopInput,
    ObjectiveInput,
    ObjectiveNominalInput,
    PartIdentifierInput,
    PartScope,
    PolarizerInput,
    ReadInput,
    RecordedWithInput,
)

from recorded import (
    MAX_LISTED,
    Block,
    PathBuilder,
    around,
    constant,
    identifier,
    kinds_of,
    repeated,
    seconds,
    settings,
    slug,
    text,
)
from vsi import VsiImage
from vsi_devices import (
    APERTURE,
    CAMERA,
    EXPOSURE_NS,
    LAMP,
    NOSEPIECE,
    POLARIZER,
    POSITION,
    PREAMP_GAIN,
    REFRACTIVE_INDEX,
    TOP_LENS,
    TURRET,
    VALUE_OF,
    Device,
    FocusMap,
)

#: The lamp under the slide, whose light goes through the condenser. The others are above it.
FROM_BELOW = "VS200 LED"
CONDENSER = "Condenser"

ROW, COLUMN = "row of snapshots", "column of snapshots"


@dataclass(frozen=True)
class Recorded:
    """What `create_array_dataset` takes of how a dataset came to be."""

    recorded_with: RecordedWithInput | None = None
    recording: Block | None = None
    started_at: datetime.datetime | None = None
    ended_at: datetime.datetime | None = None


def numbered(original: Mapping[str, str], key: str) -> dict[int, str]:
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


def frame_of(original: Mapping[str, str]) -> list[PartIdentifierInput]:
    """Which scanner it is, by its design. The unit ids cellSens gives its devices are its own
    and name no instrument."""
    kinds = numbered(original, "Microscope Device Subtype")
    frames = [n for n, kind in sorted(kinds.items()) if kind == "Microscope Frame"]
    if len(frames) != 1:
        return []
    maker = text(numbered(original, "Microscope Device Manufacturer").get(frames[0]))
    model = text(numbered(original, "Microscope Device Model").get(frames[0]))
    return identifier(PartScope.PRODUCT, f"{maker} {model}" if maker and model else model)


def _swung(device: Device) -> ConstantValueInput | None:
    """Whether something that swings in and out was in the light."""
    if device.on is None:
        return None
    return ConstantValueInput(
        flag=device.on,
        known_by=KnownBy.INFERRED,
        reason=f"cellSens has it at position {device.tags[POSITION]}",
    )


def _lighting(path: PathBuilder, devices: tuple[Device, ...]) -> list[str]:
    """The lamps, and what lay between the slide and the one below it; returns the stations of
    the light that was on, as far as the slide."""
    ways: list[list[str]] = []
    for lamp in (one for one in devices if one.kind == LAMP):
        # At zero a lamp gave no light: the brightness of one that is off is what it would have.
        intensity = 0.0 if lamp.on is False else lamp.intensity
        ways.append([path.add(_part(LampInput, lamp), intensity=intensity)])
        if not lamp.on:
            ways.pop()
        elif lamp.name == FROM_BELOW:
            ways[-1] += _below(path, devices)
    return ways[0] if len(ways) == 1 else []


def _below(path: PathBuilder, devices: tuple[Device, ...]) -> list[str]:
    out = []
    for device in (one for one in devices if one.kind == POLARIZER):
        out.append(path.add(_part(PolarizerInput, device), in_beam=_swung(device)))
    for device in (one for one in devices if one.kind == APERTURE):
        # In a unit of its own, which the file does not name.
        named = {"Position": device.tags.get(POSITION)}
        out.append(path.add(_part(ApertureInput, device), named=named))
    for device in (one for one in devices if CONDENSER in one.name):
        out.append(path.add(_part(LensInput, device)))
    for device in (one for one in devices if one.kind == TOP_LENS):
        out.append(path.add(_part(LensInput, device), in_beam=_swung(device)))
    return out


def _wheels(path: PathBuilder, devices: tuple[Device, ...]) -> None:
    """The filter wheels and what they stood at. They are for fluorescence, and where in the
    light they stand the file does not say, so no light is drawn through them."""
    for device in devices:
        if device.kind == TURRET and device.holds:
            name = slug(device.name)
            inside = FilterInput(id=f"{name}-filter", label=device.holds)
            slot = InstrumentSlotInput(name=device.holds, holds=inside.id)
            path.add(
                ChangerInput(id=name, slots=(slot,), **_who(device)),
                slot=ConstantValueInput(text=device.holds),
            )
            path.elements.append(inside)


def _who(device: Device) -> dict[str, str | None]:
    return {"label": device.name, "manufacturer": device.maker, "model": device.model}


def _part(kind: Any, device: Device) -> Any:
    return kind(id=slug(device.name), **_who(device))


def _objective(path: PathBuilder, image: VsiImage) -> str | None:
    model = text(image.objective)
    far = image.working_distance_um
    nominal = {
        "magnification": image.magnification or None,
        "numerical_aperture": image.numerical_aperture or None,
        "working_distance": f"{far:g} um" if far else None,
    }
    sold = {name: value for name, value in nominal.items() if value is not None}
    if model is None and not sold:
        return None
    return path.add(
        ObjectiveInput(
            id="objective",
            label=model,
            model=model,
            nominal=ObjectiveNominalInput(**sold) if sold else None,
        )
    )


def _adapter(path: PathBuilder, image: VsiImage) -> str | None:
    """The lens between the microscope and the camera."""
    magnification = number(image.original.get("Microscope TV Adapter Magnification"))
    if not magnification:
        return None
    return path.add(
        LensInput(
            id="tv-adapter",
            label="TV adapter",
            nominal=LensNominalInput(magnification=magnification),
        )
    )


def _camera(path: PathBuilder, image: VsiImage) -> str | None:
    maker, model, serial = (
        text(said)
        for said in (image.camera_manufacturer, image.camera_model, image.camera_serial)
    )
    if not any((maker, model, serial)):
        return None

    def said(name: str) -> float | None:
        return number(image.original.get(f"Microscope {name}"))

    preamp = next((one.tags.get(PREAMP_GAIN) for one in image.devices if one.kind == CAMERA), None)
    binning = re.fullmatch(r"(\d+)x\1", image.binning or "")
    unit = f"{maker} {serial}" if maker and identifier(PartScope.UNIT, serial) else None
    return path.add(
        CameraInput(
            id="camera",
            label=model,
            manufacturer=maker,
            model=model,
            serial_number=serial,
            identifiers=tuple(identifier(PartScope.UNIT, unit)) or None,
        ),
        gain=said("Camera gain"),
        binning=int(binning[1]) if binning else None,
        named={
            "Red channel gain": said("Red channel gain"),
            "Green channel gain": said("Green channel gain"),
            "Blue channel gain": said("Blue channel gain"),
            "Preamp gain": preamp.get(VALUE_OF) if isinstance(preamp, dict) else None,
            "Bit depth": said("Camera Actual Bit Depth"),
        },
    )


def _when(image: VsiImage) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """From the image's creation time, which cellSens stamps when the scan starts, for its
    scanning time."""
    start = image.acquired
    took = number(image.original.get("Scanning Time (seconds)"))
    if start is None or not took or took < 0:
        return start, None
    return start, start + datetime.timedelta(seconds=took)


def _exposure(image: VsiImage) -> str | None:
    """In whole microseconds, or in nanoseconds where the camera said so too."""
    exact = next((one.tags.get(EXPOSURE_NS) for one in image.devices if one.kind == CAMERA), None)
    if exact and image.exposure_s and abs(exact / 1e9 - image.exposure_s) <= 1e-6:
        return seconds(exact / 1e9)
    return seconds(image.exposure_s or None)


def _stage(focus: FocusMap) -> dict[str, Any]:
    """Where the stage was for each snapshot: at the middle of its cell of the focus map."""
    (y, x), (down, right) = focus.origin_um, focus.pitch_um
    grid = {
        "known_by": KnownBy.INFERRED,
        "reason": "the middle of the snapshot's cell in the scan's focus map",
    }
    heights = tuple(height for row in focus.heights_um for height in row)
    out: dict[str, Any] = {
        "x": LinearValueInput(
            axis=COLUMN, start=f"{x + right / 2:.9g} um", step=f"{right:.9g} um", **grid
        ),
        "y": LinearValueInput(
            axis=ROW, start=f"{y + down / 2:.9g} um", step=f"{down:.9g} um", **grid
        ),
    }
    if len(heights) <= MAX_LISTED:
        out["z"] = ListValueInput(
            axes=(ROW, COLUMN),
            numbers=heights,
            unit="um",
            known_by=KnownBy.INFERRED,
            reason="the scan's focus map, made from the points it was focused at before",
        )
    return out


def recorded(image: VsiImage) -> Recorded:
    """How one image of a slide was recorded."""
    path = PathBuilder()
    sample = path.sample()
    lighting = _lighting(path, image.devices)
    objective = _objective(path, image)
    adapter = _adapter(path, image)
    camera = _camera(path, image)
    _wheels(path, image.devices)
    started_at, ended_at = _when(image)
    if objective is None and adapter is None and camera is None:
        return Recorded(None, None, started_at, ended_at)
    index = next(
        (one.tags.get(REFRACTIVE_INDEX) for one in image.devices if one.kind == NOSEPIECE), None
    )
    if lighting:
        path.way([*lighting, sample], LightRole.ILLUMINATION)
    path.way([sample, objective, adapter, camera], medium="air" if index == 1.0 else None)
    light = path.light(camera, frame_of(image.original))
    kinds = kinds_of(light.path)

    read = ReadInput(
        part=camera,
        # A colour camera gives its samples together, but the picture is one of many.
        gives=("c",),
        settings=settings({camera: light.set[camera]}, kinds) or None if camera else None,
        duration=constant(_exposure(image)),
    )
    count = number(image.original.get("Snapshot Count"))
    focus = image.focus
    if focus is not None and count == focus.cells[0] * focus.cells[1]:
        rows, columns = focus.cells
        # In which order it went over them the file does not say.
        shot = around({"stage": _stage(focus)}, kinds, read)
        for name, times in ((COLUMN, columns), (ROW, rows)):
            shot = LoopInput(name=name, times=times, do=(shot,), ordered=False)
    else:
        shot = repeated("snapshot", count, read) if count else read
    held = {part: own for part, own in light.set.items() if part != camera}
    return Recorded(light.path, around(held, kinds, shot), started_at, ended_at)
