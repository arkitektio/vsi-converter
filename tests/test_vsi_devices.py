"""What the tag tree says of each device, and the focus map of a scan."""

import struct

from vsi_devices import FRAME_DATA, FRAME_PROPERTIES, LAMP, read_slide

TEXT, INT, DOUBLES, INTS = 8192, 5, 260, 259


def volume(*fields):
    """A property set: `(tag, type, value)`, where a value that is bytes is a set of its own."""
    parts, at = [], 24
    for n, (tag, kind, value) in enumerate(fields):
        if kind == INT:
            flags, size, data = kind | 0x40000000, value, b""
        else:
            data = {
                TEXT: lambda v: (v + "\0").encode("utf-16-le"),
                DOUBLES: lambda v: struct.pack(f"<{len(v)}d", *v),
                INTS: lambda v: struct.pack(f"<{len(v)}i", *v),
            }.get(kind, lambda v: v)(value)
            flags, size = kind, len(data)
        following = at + 16 + len(data) if n + 1 < len(fields) else 0
        parts.append(struct.pack("<iiIi", flags, tag, following, size) + data)
        at += 16 + len(data)
    return struct.pack("<h2sIqII", 24, b"IS", 2, 24, len(fields), 0) + b"".join(parts)


SET = 0x10000001


def device(name, kind, *properties):
    return volume((120116, TEXT, name), (120130, INT, kind), (120114, SET, volume(*properties)))


def image(name, *more):
    return volume(
        (2030, TEXT, name),
        (2018, DOUBLES, (200.0, 100.0)),
        (2019, DOUBLES, (20.0, 10.0)),
        (2015, INT, 1795518039),
        *more,
    )


def test_each_device_keeps_its_own_position():
    percent = volume((268435456, TEXT, "10^0%^1"), (268435458, 10, struct.pack("<d", 64.0)))
    devices = volume(
        (1, SET, device("Camera", 0, (100100, INT, 423682))),  # has no position
        (2, SET, device("Dark", LAMP, (120001, INT, 0))),
        (3, SET, device("Bright", LAMP, (120001, INT, 1), (121132, SET, percent), (999999, INT, 7))),
        (4, SET, device("Wheel", 20002, (120063, TEXT, "DAPI 378/52"))),
    )
    data = b"II*\0" + b"\0" * 4 + image("scan", (2419, TEXT, "BF"), (2043, SET, devices))
    [said] = read_slide(data).images
    assert (said.name, said.acquired, said.channel) == ("scan", 1795518039, "BF")
    camera, dark, bright, wheel = said.devices
    assert (camera.on, dark.on, bright.on, bright.intensity) == (None, False, True, 0.64)
    assert bright.record() == {
        "name": "Bright",
        "kind": "lamp",
        # What nobody has a name for is kept by its number.
        "properties": {"Device Position": 1, "Intensity": "64 %", "tag 999999": 7},
    }
    assert wheel.record()["holds"] == "DAPI 378/52"


def test_the_focus_map_has_a_height_for_each_snapshot():
    pixels = struct.pack("<8H", 32768, 32758, 32748, 32738, 32728, 32718, 0, 0)  # padded below
    frame = volume(
        (FRAME_PROPERTIES, SET, volume((2053, INTS, (0, 0, 3, 2)))), (FRAME_DATA, 10, pixels)
    )
    scale = volume((20051, SET, volume((268435458, DOUBLES, (0.0, -3276.8, 65535.0, 3276.7)))))
    data = b"II*\0" + b"\0" * 4 + frame + image("20x FocusMap", (2074, INT, 4), (20054, SET, scale))
    [found] = read_slide(data).focus_maps
    assert found.heights_um == ((0.0, -1.0, -2.0), (-3.0, -4.0, -5.0))
    assert (found.origin_um, found.pitch_um) == ((100.0, 200.0), (10.0, 20.0))


def test_what_is_cut_short_is_not_said():
    devices = volume((1, SET, device("Camera", 0, (100100, INT, 423682))))
    data = b"II*\0" + b"\0" * 4 + image("scan", (2043, SET, devices))
    for length in range(0, len(data), 7):
        read_slide(data[:length])
