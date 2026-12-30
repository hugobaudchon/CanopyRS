# canopyrs1

The geometry, raster, AOI, tiling, aggregation and COCO code comes from
[geodataset](https://github.com/hugobaudchon/geodataset), published together with CanopyRS.

## Layout

From the lowest layer to the highest. Two rules:
- `core/` never imports torch, a model, or anything outside `core/`.
- Otherwise, a module only imports modules listed above it (checked by a test).

| Module | What it holds |
|---|---|
| **`core/`** | **The building blocks, usable without the pipeline or any model** |
| `core/constants.py` | Column names (`Col`) and the values some columns take (`GeomKind`, `Modality`) |
| `core/naming.py` | File naming conventions. They are a public contract: names must not change |
| `core/geometry/` | Georeferencing, CRS, shape cleanup, masks, COCO segmentation. No files |
| `core/raster/` | Opening rasters without reading pixels, reading and writing windows |
| `core/tables/` | The data model (images and objects) and the contracts between pipeline steps |
| `core/io/` | Files → tables, tables → files |
| `core/aoi/` | Areas of interest, and splitting tiles into folds |
| `core/loading/` | Reading the images of a table fast, with threads |
| `core/tiling/` | Tiles, crops, labels on tiles, writing tiles to disk |
| `core/aggregation/` | Merging predictions from overlapping tiles |
| `core/dataset_creation/` | Creating training datasets |
| `config_definitions/` | The settings of each pipeline step |
| `config_presets/` | Ready-made YAML settings |
| `models/` | Models for inference, and the batches of images they are given |
| `pipeline/` | Running the steps, saving, resuming and exporting a run |
| `public_datasets/` | The public datasets CanopyRS uses |
| `benchmark/` | Evaluating predictions |
| `training/` | Training, one trainer per framework |
| `installers/`, `tools/`, `doctor.py`, `cli.py` | Command-line entry points |

## The tables

Everything a pipeline works on is in four flat tables. Each has one id, which says which thing a
row is. Rows with the same id are the same thing on another date or modality.

| Table | One row is | Id | Also has |
|---|---|---|---|
| `Sources` | one raster of the site (one date, one modality) | `source_id` | |
| `Tiles` | one tile on one source | `tile_id` | `source_id` |
| `Crops` | one crop on one source | `crop_id` | `source_id` |
| `Objects` | one box, mask or point | `object_id` | `tile_id`, `crop_id` |

- **Links.** A table points to another by id only: an object has the `tile_id` of the tile it is on,
  and the `crop_id` of the crop cut around it, once crops are made. A function that needs the tiles
  is given them: `object_crops(objects, tiles, sources, ...)`.
- **Ids are given once.** They are numbered from 0 when a table is made without them, and every later
  step copies them. They aren't row numbers: after a `select`, tile 5 can be the first row.
- **Nothing is there twice.** Rows with the same id differ by their source, date or modality. Every
  table checks it when it is made: two detections of one tree have two ids, until they are merged.
- **Pixels.** An image's pixels are read from its `path` (its own file), or else from its
  `source_path` (the raster it was cut from).
- **Geometry.** On tiles with a CRS, objects are in a CRS, always: what a model finds in pixels is
  moved right away (`Objects.build_from_pixels`). On tiles without one, such as plain images, objects
  are in their tile's pixels. A table never mixes images with and without a CRS.

## The pipeline's rule

Each step says which tables and columns it reads. A pipeline is valid if every step finds them; there
is no other rule on the order of the steps.

| Step | Reads | Makes |
|---|---|---|
| Grid tiler | sources | tiles |
| Detector | tiles | objects with `tile_id` |
| Prompted segmenter | tiles, objects with `tile_id` | objects |
| Aggregator | objects with `tile_id` | objects |
| Cropper | sources, tiles, objects with `tile_id` | crops, objects with `crop_id` |
| Classifier | crops, objects with `crop_id` | objects |

## Words used in the code

| Word | Meaning |
|---|---|
| **source** | A whole input raster of the site |
| **tile** | A window on the ground, where a model looks |
| **crop** | A window around one object |
| **image** | One row of `Sources`, `Tiles` or `Crops` |
| **object** | One row of `Objects`: a box, a mask or a point |
| **on disk** | The image has its own file (`path`) |
| **window** | An image with no file of its own; its pixels are read from its `source_path` |
| **georef** | The dict every image row holds (`Col.GEOREF`): where its pixels are on the ground (transform, CRS, width, height) and what they hold (band count, dtype, nodata). See `core/geometry/georef.py` |
| **main source** | The source whose pixels the tiles and crops are laid over. The other sources show the same ground at their own pixel size |
| **pixel grid** | Where an image's pixels are: its transform, width and height |
