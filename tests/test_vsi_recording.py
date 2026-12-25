"""What a ``.vsi`` says of how an image was recorded, and that nothing is said that it does not."""

import datetime

from vsi import VsiImage
from vsi_devices import Device, FocusMap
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


def percent(number):
    return {268435456: "10^0%^1", 268435458: number}


#: As cellSens has them for a brightfield scan, cut to those that matter.
DEVICES = (
    Device("VS-264C", 0, "iDS", "VS-264C", tags={100100: 423682, 100085: {268435458: 1.0}}),
    Device("X-Cite XYLIS", 20003, "Excelitas", tags={120001: 0, 121132: percent(100.0)}),
    Device("VS200 LED", 20003, "Olympus", tags={120001: 1, 121132: percent(64.0)}),
    Device("VS200 Label LED", 20003, "Olympus", tags={120001: 0, 121132: percent(100.0)}),
    Device("IX3 Nosepiece", 20000, "Olympus", tags={120063: "UPLXAPO", 120079: 1.0}),
    Device("IX3 Mirror Turret", 20002, "Olympus"),
    Device("BX3 Top Lens", 20008, "Olympus", tags={120001: 1}),
    Device("BX3 Condenser", 20002, "Olympus"),
    Device("BX3 Aperture Stop", 20004, "Olympus", tags={120001: 75}),
    Device("BX3 Polarizer", 20006, "Olympus", tags={120001: 0}),
    Device("ODB U-FFWR", 20002, "Olympus", tags={120063: "DAPI 378/52"}),
)


def lit(**on):
    """The devices with these lamps on instead."""
    return tuple(
        Device(d.name, d.kind, d.maker, tags={**d.tags, 120001: int(d.name in on.values())})
        if d.kind == 20003
        else d
        for d in DEVICES
    )


def test_the_lamp_that_was_on_lights_the_slide_through_the_condenser():
    how = recorded(scan(devices=DEVICES))
    hops = [(edge.source, edge.target) for edge in how.recorded_with.edges]
    assert hops[:5] == [
        ("vs200-led", "bx3-polarizer"),
        ("bx3-polarizer", "bx3-aperture-stop"),
        ("bx3-aperture-stop", "bx3-condenser"),
        ("bx3-condenser", "bx3-top-lens"),
        ("bx3-top-lens", "sample"),
    ]
    assert how.recorded_with.edges[0].roles[0].value == "ILLUMINATION"
    assert how.recorded_with.edges[5].medium == "air"
    held = {one.part: one for one in how.recording.settings}
    assert held["vs200-led"].intensity.number == 0.64
    # The others were ready at full power, and off.
    assert held["x-cite-xylis"].intensity.number == held["vs200-label-led"].intensity.number == 0
    assert held["bx3-top-lens"].in_beam.flag is True
    assert held["bx3-polarizer"].in_beam.flag is False
    assert held["bx3-aperture-stop"].named[0].value.number == 75
    assert held["odb-u-ffwr"].slot.text == "DAPI 378/52"


def test_the_label_is_lit_from_above():
    how = recorded(scan(devices=lit(one="VS200 Label LED")))
    [first, *_] = how.recorded_with.edges
    assert (first.source, first.target) == ("vs200-label-led", "sample")


def test_with_two_lamps_on_nobody_says_which_light_the_camera_saw():
    how = recorded(scan(devices=lit(one="VS200 LED", two="X-Cite XYLIS")))
    assert how.recorded_with.edges[0].source == "sample"


def test_the_exposure_is_as_exact_as_the_camera_says():
    [loop] = recorded(scan(devices=DEVICES)).recording.do
    assert round(loop.do[0].duration.quantity.to("ns").magnitude, 3) == 423682


def test_the_stage_goes_over_the_cells_of_the_focus_map():
    focus = FocusMap((100.0, 200.0), (10.0, 20.0), ((-1.0, -2.0, -3.0), (-4.0, -5.0, -6.0)))
    how = recorded(scan({**ORIGINAL, "Snapshot Count": "6"}, focus=focus))
    rows = how.recording
    [columns] = rows.do
    assert (rows.times, columns.times, rows.ordered, columns.ordered) == (2, 3, False, False)
    [stage] = columns.do[0].settings
    assert (stage.x.start.magnitude, stage.x.step.magnitude) == (210, 20)
    assert (stage.y.start.magnitude, stage.y.step.magnitude) == (105, 10)
    assert stage.z.axes == ("row of snapshots", "column of snapshots")
    assert stage.z.numbers == (-1, -2, -3, -4, -5, -6)


def test_a_map_of_another_scan_is_not_this_ones():
    focus = FocusMap((100.0, 200.0), (10.0, 20.0), ((-1.0, -2.0, -3.0),))
    assert recorded(scan(focus=focus)).recording.name == "snapshot"
    assert focus.covers((100.0, 200.0), (10.0, 60.0))
    assert not focus.covers((100.0, 200.0), (10.0, 80.0))
    assert not focus.covers((150.0, 200.0), (10.0, 60.0))
