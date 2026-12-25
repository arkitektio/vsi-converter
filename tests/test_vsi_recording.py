"""What a ``.vsi`` says of how an image was recorded, and that nothing is said that it does not."""

import datetime

from vsi import VsiImage
from vsi_recording import recorded

START = datetime.datetime(2026, 1, 5, 10, 0, tzinfo=datetime.UTC)

#: As cellSens writes them, cut to three of its devices.
ORIGINAL = {
    "Microscope Device Name #01": "VS-264C",
    "Microscope Device Name #03": "X-Cite XYLIS",
    "Microscope Device Name #18": "FRAME_VS200",
    "Microscope Device Subtype #01": "Camera",
    "Microscope Device Subtype #03": "Lamp",
    "Microscope Device Subtype #18": "Microscope Frame",
    "Microscope Device Manufacturer #01": "iDS",
    "Microscope Device Manufacturer #03": "Excelitas",
    "Microscope Device Manufacturer #18": "Olympus",
    "Microscope Device Model #01": "VS-264C",
    "Microscope Device Model #03": "X-Cite XYLIS",
    "Microscope Device Model #18": "VS200",
    "Microscope Device Unit ID #18": "-1673527296",
    "Microscope Camera gain": "67.0",
    "Microscope Red channel gain": "1.81",
    "Microscope Green channel gain": "2.61",
    "Microscope Blue channel gain": "1.0",
    "Microscope Camera Actual Bit Depth": "8",
    "Microscope TV Adapter Magnification": "0.63",
    "Snapshot Count": "648",
    "Scanning Time (seconds)": "101.5",
}


def scan(original=ORIGINAL, **more):
    known = {
        "acquired": START,
        "origin_um": (10266.3, 28609.3),
        "objective": "UPLXAPO",
        "magnification": 20.0,
        "numerical_aperture": 0.8,
        "working_distance_um": 600.0,
        "camera_manufacturer": "iDS",
        "camera_model": "VS-264C",
        "camera_serial": "21954560",
        "gain": 1.81,
        "binning": "1x1",
        "exposure_s": 0.000423,
    }
    return VsiImage(2, "20x_BF_01", (21395, 120717), original=dict(original), **known | more)


def test_the_light_goes_from_the_sample_to_the_camera():
    instrument = recorded(scan()).recorded_with
    parts = {element.id: element for element in instrument.elements}
    # The lamps of the scanner are in the record: which one shone is not in the file.
    assert set(parts) == {"stage", "sample", "objective", "tv-adapter", "camera"}
    hops = [(edge.source, edge.target, edge.roles) for edge in instrument.edges]
    assert hops == [
        ("sample", "objective", None),
        ("objective", "tv-adapter", None),
        ("tv-adapter", "camera", None),
    ]
    nominal = parts["objective"].nominal
    assert (nominal.magnification, nominal.numerical_aperture) == (20.0, 0.8)
    assert nominal.working_distance.to("um").magnitude == 600
    assert parts["tv-adapter"].nominal.magnification == 0.63
    [unit] = parts["camera"].identifiers
    assert (unit.scope.value, unit.value) == ("UNIT", "iDS 21954560")
    [product] = instrument.identifiers
    assert (product.scope.value, product.value) == ("PRODUCT", "Olympus VS200")


def test_a_scan_is_read_a_snapshot_after_the_other():
    how = recorded(scan())
    loop = how.recording
    assert (loop.kind, loop.name, loop.times, loop.over) == ("LOOP", "snapshot", 648, None)
    [read] = loop.do
    assert (read.part, read.gives, read.into) == ("camera", ("c",), None)
    assert read.duration.quantity.to("us").magnitude == 423
    [camera] = read.settings
    assert (camera.gain.number, camera.binning.number) == (67, 1)
    assert {one.name: one.value.number for one in camera.named} == {
        "Red channel gain": 1.81,
        "Green channel gain": 2.61,
        "Blue channel gain": 1.0,
        "Bit depth": 8.0,
    }
    assert how.started_at == START
    assert how.ended_at == START + datetime.timedelta(seconds=101.5)


def test_a_label_without_a_snapshot_count_says_neither_how_many_nor_when_it_was_done():
    rest = {
        name: value
        for name, value in ORIGINAL.items()
        if name not in ("Snapshot Count", "Scanning Time (seconds)")
    }
    how = recorded(scan(rest))
    assert how.recording.kind == "READ"
    assert (how.started_at, how.ended_at) == (START, None)


def test_an_image_of_nothing_known_has_no_recording():
    how = recorded(VsiImage(0, "label", (10, 10)))
    assert (how.recorded_with, how.recording, how.started_at, how.ended_at) == (None,) * 4
