"""Offline checks: the declaration, the VSI tag tree, and matching ETS stacks to VSI
images by geometry (a wrong match would upload the wrong pixels under the right name)."""

import datetime
import struct

import app as M
from vsi import read_vsi


def test_the_app_declares_its_action():
    """One action, taking a mikro file; the client and the task are injected."""
    declaration = M.app.registry.to_implement_agent_input().model_dump(
        mode="json", exclude_none=True
    )
    [implementation] = declaration["implementations"]
    assert implementation["interface"] == "convert_vsi_archive_to_datasets"
    args = {arg["key"]: arg for arg in implementation["definition"]["args"]}
    assert args["file"]["identifier"] == "@mikro/file"
    assert "mikro" not in args and "task" not in args


def ets(path, rows, cols, levels, tile=512):
    header = M.EtsHeader(0, 4, 2, 3, 4, 2, 90, (tile, tile, 1), (255, 255, 255), 0, 1)
    tiles = {(c, r, 0, 0): (0, 0) for r in range(rows) for c in range(cols)}
    tiles.update({(0, 0, 0, level): (0, 0) for level in range(1, levels)})
    return M.EtsFile(path, header, tiles)


def image(series, size):
    return M.VsiImage(series, f"s{series}", size)


def test_stacks_match_series_by_padded_extent():
    overview = ets("stack10000", rows=18, cols=36, levels=6)  # 9216 x 18432 grid
    scan = ets("stack10002", rows=42, cols=236, levels=9)
    label = ets("stack1", rows=19, cols=16, levels=5)
    images = [image(0, (9366, 8021)), image(1, (9148, 18032)), image(2, (21395, 120717))]

    matched = M.match_stacks(images, [scan, label, overview])

    assert {s: e.path for s, e in matched.items()} == {
        0: "stack1",
        1: "stack10000",
        2: "stack10002",
    }
    # Same geometry, two candidates: neither is guessed.
    assert M.match_stacks(images[1:2], [overview, ets("copy", 18, 36, 6)]) == {}


PROPERTY_SET = 0x10000000 | 1  # an extended field holding a nested tag volume


def field(kind, tag, payload):
    return struct.pack("<iiIi", kind, tag, 0, len(payload)) + payload


def volume(*fields):
    """A tag container: its header, then fields chained by offsets from its start."""
    body, offset = b"", 24
    for i, f in enumerate(fields):
        nxt = offset + len(f) if i < len(fields) - 1 else 0
        body += f[:8] + struct.pack("<I", nxt) + f[12:]
        offset += len(f)
    return struct.pack("<hhiqi4x", 24, 21321, 0, 24, len(fields)) + body


def test_the_vsi_tag_tree_gives_an_image_its_extent_scale_and_stage_position(tmp_path):
    """One image volume, as cellSens nests it: Bio-Formats' keys and values, and the
    fields the converter places the image with."""
    image_volume = volume(
        field(5, 2002, struct.pack("<i", 0)),  # an image frame, then its external file
        field(PROPERTY_SET, 2018, volume()),
        field(8192, 2030, "20x_BF".encode("utf-16-le")),  # stack name
        field(259, 2053, struct.pack("<4i", 0, 0, 100, 50)),  # boundary x, y, w, h
        field(260, 2019, struct.pack("<2d", 0.5, 0.25)),  # µm per pixel, x then y
        field(260, 2018, struct.pack("<2d", 10.0, 0.0001)),  # stage origin, x then y
        field(17, 2015, struct.pack("<q", 1_700_000_000)),  # creation time
    )
    path = tmp_path / "Image_1.vsi"
    path.write_bytes(
        b"II*\0" + struct.pack("<I", 0) + volume(field(PROPERTY_SET, 2000, image_volume))
    )

    [image], _, _ = read_vsi(str(path))

    assert (image.series, image.name, image.size) == (0, "20x_BF", (50, 100))
    assert image.pixel_um == (0.25, 0.5) and image.origin_um == (0.0001, 10.0)
    assert image.acquired == datetime.datetime(2023, 11, 14, 22, 13, 20, tzinfo=datetime.UTC)
    assert image.original["Origin"] == "(10.0, 1.0E-4)"
    assert image.original["Creation time (UTC)"] == "2023-11-14T22:13:20"
