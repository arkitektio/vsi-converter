"""Offline checks: the declaration, and matching ETS stacks to VSI series by geometry
(a wrong match would upload the wrong pixels under the right name)."""

import app as M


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


def image(series, size, resolutions):
    return M.VsiImage(series, f"s{series}", size, None, None, resolutions, None, None, None, {})


def test_stacks_match_series_by_padded_extent_and_levels():
    overview = ets("stack10000", rows=18, cols=36, levels=6)  # 9216 x 18432 grid
    scan = ets("stack10002", rows=42, cols=236, levels=9)
    label = ets("stack1", rows=19, cols=16, levels=5)
    images = [image(0, (9366, 8021), 5), image(1, (9148, 18032), 6), image(2, (21395, 120717), 9)]

    matched = M.match_stacks(images, [scan, label, overview])

    assert {s: e.path for s, e in matched.items()} == {
        0: "stack1",
        1: "stack10000",
        2: "stack10002",
    }
    # Same geometry, two candidates: neither is guessed.
    assert M.match_stacks(images[1:2], [overview, ets("copy", 18, 36, 6)]) == {}
