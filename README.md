# vsi-converter

<!-- arkitekt:badge -->
[![Open in Arkitekt](https://arkitekt.live/img/badge/open-in-arkitekt.svg)](https://arkitekt.live/deeplink?orkestrator=%2Fdo%2Fv1%2Frepo.install%3Fsource%3Doci%253Aghcr.io%252Farkitektio%252Fvsi-converter)
<!-- /arkitekt:badge -->

Converts Olympus cellSens slides into mikro datasets, one pyramided RGB `ArrayDataset` per
scanned image (label, overview, each scan).

## The input

A zip holding the `.vsi` and the folder cellSens writes beside it:

```
Image_86.vsi
_Image_86_/
  stack1/frame_t.ets
  stack10000/frame_t.ets
  stack10002/frame_t.ets
```

Several `.vsi` + folder pairs in one zip are each converted. Store the zip rather than
deflate it: the tiles are JPEG already.

## The action

**Convert Olympus VSI archive to Datasets** (`convert_vsi_archive_to_datasets`) takes a
mikro `File` (`.zip`), plus `levels` (0 keeps every level the scanner stored),
`stage_scene`, `world_name` and `snapshot`.

The `.vsi`'s tag tree is read natively (`vsi.py`, a port of Bio-Formats' CellSensReader):
names, pixel size, true extent, stage position, objective, camera. No Java. The pixels
and the pyramid come from the ETS files: the scanner's own levels, each tile decoded once.
Stacks are matched to images by geometry. Each image is cropped to its true extent,
calibrated and placed at its stage position in one micrometer space. All of them share
one scene, finest on top. Only 8-bit RGB JPEG ETS files are read; anything else (a label
blob, a 16-bit fluorescence stack) is skipped.

## Recordings

A dataset says once what it was recorded with and how (`vsi_recording.py`):

- **`recordedWith`** is the way of the light from the sample on the stage through the objective
  and the TV adapter to the camera, with its serial number. The scanner's model identifies the
  whole.
- **`recording`** is a loop over the snapshots the image was put together from, with one read of
  the camera in it: its exposure, its gain, the gains of its three colours, the binning.
- **`startedAt`** is the image's creation time (UTC), which cellSens stamps when the scan
  starts, and **`endedAt`** is that plus the scanning time.

Only what the file states is there:

- **How the sample was lit is not said.** The `.vsi` lists every lamp, shutter, condenser and
  filter wheel of the scanner, but not which of them stood in the light. The list is in the
  image's record, on its anchor, with everything else the file says.
- **Where the stage stood for each snapshot is not said** either. The file has the position of
  the image's corner, which is where the dataset is placed.
- **A read gives no rows and columns**, as cellSens stitched the snapshots and keeps none of them.
- The label has no snapshot count, so its recording is a bare read of the camera: of how many
  snapshots it was put together is not said.

## Developing

```sh
uv run pytest             # offline: no server, no JVM
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```
