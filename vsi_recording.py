"""How an image of a slide was recorded, as far as its ``.vsi`` says.

cellSens names the objective, the TV adapter and the camera of an image, with the exposure and
the gains, and how many snapshots it was put together from. Beside them it lists every device of
the scanner (lamps, shutters, filter wheels, condenser), without saying which of them stood in
the light. So how the sample was lit is not said here either: the list stays in the image's
record.

The blocks: a loop over the snapshots, and in it one read of the camera, for its exposure.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping
from dataclasses import dataclass

from mikro.api.schema import (
    CameraInput,
    LensInput,
    LensNominalInput,
    ObjectiveInput,
    ObjectiveNominalInput,
    PartIdentifierInput,
    PartScope,
    ReadInput,
    RecordedWithInput,
)

from recorded import (
    Block,
    PathBuilder,
    constant,
    identifier,
    kinds_of,
    repeated,
    seconds,
    settings,
    text,
)
from vsi import VsiImage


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


def recorded(image: VsiImage) -> Recorded:
    """How one image of a slide was recorded."""
    path = PathBuilder()
    sample = path.sample()
    objective = _objective(path, image)
    adapter = _adapter(path, image)
    camera = _camera(path, image)
    started_at, ended_at = _when(image)
    if objective is None and adapter is None and camera is None:
        return Recorded(None, None, started_at, ended_at)
    path.way([sample, objective, adapter, camera])
    light = path.light(camera, frame_of(image.original))

    held = {camera: light.set[camera]} if camera is not None else {}
    read = ReadInput(
        part=camera,
        # A colour camera gives its samples together, but the picture is one of many.
        gives=("c",),
        settings=settings(held, kinds_of(light.path)) or None,
        duration=constant(seconds(image.exposure_s or None)),
    )
    count = number(image.original.get("Snapshot Count"))
    recording = repeated("snapshot", count if count and count > 1 else 1, read)
    return Recorded(light.path, recording, started_at, ended_at)
