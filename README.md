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

The tags themselves are kept with the zip (`setFileMetadata`, `format: "olympus-vsi"`), one
record per image under `<vsi>:<series>`.

## Recordings

A dataset says once what it was recorded with and how (`vsi_recording.py`):

- **`recordedWith`** is the way of the light: from the lamp that was on, through the condenser and
  its aperture stop, to the sample on the stage, the objective, the TV adapter and the camera with
  its serial number. The lamps that were off and the filter wheels are there too, with no light
  drawn through them. The scanner's model identifies the whole.
- **`recording`** holds how all of that stood: the lamp's brightness, whether the top lens and the
  polarizer were swung in, what each filter wheel was at. In it are loops over the rows and
  columns of snapshots, with where the stage and the focus were for each, and one read of the
  camera: its exposure, its gains, the binning.
- **`startedAt`** is the image's creation time (UTC), which cellSens stamps when the scan
  starts, and **`endedAt`** is that plus the scanning time.

Where it comes from (`vsi_devices.py`):

- **The devices.** For each image the `.vsi` lists every device as it stood then. Bio-Formats
  flattens that to `Device Position #3`, the third device that has a position, so which lamp was
  on cannot be read from its keys. Here each device keeps its own properties. A lamp at position 1
  was on, one at 0 was off: that is how it is in brightfield scans and label images.
- **The snapshots.** A scan has a focus map with one cell per snapshot. It gives the grid, and the
  focus of each. The overview has no map, so it is one loop over its snapshots.

Only what the file states is there, so some things are not:

- **In which order the stage went over the snapshots.** The loops say that they do not know.
- **What the aperture stop's position is in.** It is given as the number cellSens has.
- **Which lamp a camera saw when more than one was on.** Then no light is drawn to the sample.
- **A read gives no rows and columns**, as cellSens stitched the snapshots and keeps none of them.
- The label has no snapshot count, so of how many it was put together is not said.

All of the device list, the focus points and the slide's own tags are in the image's record, on
its anchor, with everything else the file says. Tags without a known name are kept by number.

## Developing

```sh
uv run pytest             # offline: no server, no JVM
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```
