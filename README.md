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
mikro `File` (`.zip`), plus `levels` (0 picks the depth from the size), `method`,
`stage_scene`, `world_name` and `snapshot`.

Bio-Formats reads the `.vsi` for metadata only: names, pixel size, true extent, stage
position, objective, camera. The pixels come from the ETS files, read natively. Stacks are
matched to series by geometry, because Bio-Formats lists every ETS for every series. Each
image is cropped to its true extent, calibrated and placed at its stage position in one
micrometer space. All of them share one scene, finest on top. Only 8-bit RGB JPEG ETS
files are read; anything else (a label blob, a 16-bit fluorescence stack) is skipped.

## Java

As in ome-converter: the image's system JRE, Bio-Formats pinned by `BIOFORMATS_VERSION`
in the flavour's Dockerfile, jars prewarmed under `/opt/jgo`.

## Developing

```sh
uv run pytest             # offline: no server, no JVM
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```
