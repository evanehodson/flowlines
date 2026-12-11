# flowlines

Elevation-only pen landscape, spaced for hand drawing. Streams global DEM tiles, traces downhill flow + ridge spines, fragments into dashes, feathers ink radially from the summit. No hillshade, no baked lighting.

Pen: 0.5px `#1a1a1a` on paper. Page 1600x2071 = 8.5x11 letter; art in the bottom half (8.5x5.5 landscape).

![Mount Marcy, NY](preview.png)

## run

```
python -u flowlines.py --place marcy
```

## view

`index.html` — fullscreen letter page, height-fit on 1920x1080. Print → 8.5x11, no margin.

## places

`PLACES` in the script: `lat, lon, size_km=(E-W, N-S), yaw`

yaw: `0` = look N, `90` = W, `180` = S, `270` = E

## flags

| flag | does |
|---|---|
| `--place NAME` | pick `PLACES` entry |
| `--cam-check` | hidden-surface point cloud → `cam_check.png`, no SVG |
| `--dem-check` | hillshade → `dem_check.png` |

## knobs

```python
CAMERA_PITCH_DEG       # view angle
baseline_height_cap    # relief, x crop width
VIGNETTE_CORE_KM       # solid-ink radius
VIGNETTE_OUTER_A/B_KM  # feather limit, E-W / N-S
VIGNETTE_FEATHER_GAMMA # >1 = holds ink longer, sharper fade
THINNING_MODE          # radial | elevation | slope
SHADOW_MIN_SPACING     # tightest stroke gap (hand-draw density)
HIGHLIGHT_MAX_SPACING  # widest stroke gap
PASS_SPACINGS          # seed grid
FRAGMENT_FREQUENCY     # dash length
```

## deps

numpy scipy pillow numba · rasterio (local GeoTIFF only)

## out

`output_<place>.svg`

Tiles cached at `%LOCALAPPDATA%\flowlines_tiles`.
