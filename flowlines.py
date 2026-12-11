import os
import sys
import time
import tempfile
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import rasterio
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, minimum_filter, distance_transform_edt, zoom as nd_zoom
from scipy.interpolate import splprep, splev
from numba import njit, prange
from rasterio.windows import Window
from rasterio.warp import transform_bounds
import matplotlib.pyplot as plt

# ==========================================
# 1. PARAMETERS (TUNING WORKSPACE)
# ==========================================
CANVAS_W, CANVAS_H = 1600, 2071

# ---- Area of Interest (global: centre + ground extent in kilometres) ----
PLACES = {
    #            lat,     lon,       size_km (E-W depth, N-S width),  yaw (270 = look east, 90 = look west, 0 = look north)
    'wasatch':   dict(lat=40.613, lon=-111.700, size_km=(60.0, 24.0), yaw=270.0),
    'wasatch_deep': dict(lat=40.660, lon=-111.600, size_km=(170.0, 36.0), yaw=270.0),
    'park_city': dict(lat=40.632, lon=-111.520, size_km=(30.0, 12.0), yaw=90.0),
    'marcy':     dict(lat=44.1125, lon=-73.9235, size_km=(6.0, 20.0), yaw=180.0),
}
PLACE = 'marcy'
if '--place' in sys.argv:
    PLACE = sys.argv[sys.argv.index('--place') + 1]

# ---- Elevation source ----
DEM_SOURCE = 'terrarium'   # 'terrarium' = global streamed tiles | 'local_tif' = offline GeoTIFF
TIF_PATH = r'../data/wurl/usgs_tiles/USGS_13_n41w112_20100929.tif'
TERRARIUM_URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'
TERRARIUM_MAX_ZOOM = 15
TILE_CACHE = Path(os.environ.get('LOCALAPPDATA', tempfile.gettempdir())) / 'flowlines_tiles'

# The DEM is resampled to a fixed row count so hatching density is identical
# at any location, scale or data source.
DEM_ROWS_PER_SCREEN_PX = 2.05

PLACE_CFG = PLACES[PLACE]
AOI_LAT, AOI_LON = PLACE_CFG['lat'], PLACE_CFG['lon']
AOI_SIZE_KM = PLACE_CFG['size_km']

# Row count follows the ground depth, so the pixel size (and therefore the
# hatch density) stays constant when the crop is deeper than it is wide.
TARGET_DEM_ROWS = int(round(
    DEM_ROWS_PER_SCREEN_PX * 0.72 * CANVAS_W * (AOI_SIZE_KM[1] / AOI_SIZE_KM[0])
))

# Camera Projection (Hood-style hero: low orthographic pitch, peak centred)
CAMERA_PITCH_DEG = 15.0
CAMERA_YAW_DEG = PLACE_CFG['yaw']
EXAGGERATE_Z = 1.0
RANDOM_SEED = 13

# Analytical Lighting 
LIGHT_ALTITUDE = 15.0     
LIGHT_AZIMUTH = 135.0     

pitch_rad, yaw_rad = np.radians(CAMERA_PITCH_DEG), np.radians(CAMERA_YAW_DEG)
cos_p, sin_p = np.cos(pitch_rad), np.sin(pitch_rad)
cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
Y_COMPRESSION = np.tan(pitch_rad) if CAMERA_PITCH_DEG > 0.5 else 0.01

# Aesthetic Styling
UNIFIED_THICKNESS = 0.5  
UNIFIED_COLOR = "#1a1a1a" 
BG_COLOR = "#fbfbf9"      

# Flowline Tracing Parameters
SHADOW_MIN_SPACING = 5.5   # min stroke gap in shadows (DEM px; ~0.5 mm on paper)
HIGHLIGHT_MAX_SPACING = 11.0  # max stroke gap in highlights (~1.0 mm)

PASS_SPACINGS = [9, 6, 4] 
STEP_SIZE = 0.5          
MAX_STEPS = 3000          
MIN_LINE_LENGTH = 22      
SLOPE_THRESHOLD = 0.001   

# Ridgeline Settings
RIDGE_SMOOTHING_FACTOR = 50.0  
MAX_GAP_PIXELS = 15.0  
DEPTH_TOLERANCE = 8.0  
RIDGE_ACCUM_FACTOR = 0.6     # spine threshold as a fraction of crop width
RIDGE_MIN_LEN = 30           # minimum spine length in pixels
RIDGE_SEED_BAND = 11         # width of the extra seed band each side of a spine
RIDGE_SEED_STEP = 4          # spacing of extra seeds inside that band

# Thinning: Hood-style radial vignette centred on the summit. Full ink around
# the peak, fading outward to scattered dashes at the foot of the massif.
THINNING_MODE = 'radial'     # 'radial' = solo peak hero, 'elevation'/'slope' = range field
THIN_FLOOR = 0.30            # density at the lowest terrain
ELEV_LO_FRAC = 0.10          # relative height where thinning is strongest
ELEV_HI_FRAC = 0.55          # relative height where lines reach full density
THIN_DUTY_LO = 0.45          # fraction of each cycle inked in the thinnest terrain
THIN_DUTY_CURVE = 1.40       # how fast duty recovers to a solid line
THIN_FREQ_GAIN = 1.20        # dash shortening in thin areas (x base frequency)
THIN_FIELD_SIGMA = 6.0       # spatial blur of the density field, in DEM pixels

# Slope mode (alternative driver)
THIN_SLOPE_LO = 0.02
THIN_SLOPE_HI = 0.40

# Distance haze: far terrain fades toward the paper and thins slightly
HAZE_STRENGTH = 0.00         # 0 = none, 1 = far terrain disappears
HAZE_START = 0.12            # fraction of depth before fading begins
HAZE_GAMMA = 1.20
HAZE_THIN = 0.45             # stroke-weight reduction at maximum distance

# Vertical framing of the projected terrain
NEAR_MARGIN_PX = 26

# DEM-Space Vignette (radial mode). Radii are ground distance from the summit,
# so the feather is identical at any crop size: solid ink inside the core,
# dissolving to paper at the outer radius. Anything past it is untouched paper.
VIGNETTE_CORE_KM = 1.05        # solid-ink radius around the summit
VIGNETTE_OUTER_A_KM = 2.90     # fade limit, east-west
VIGNETTE_OUTER_B_KM = 10.0     # fade limit, north-south (foreground/background)
VIGNETTE_FEATHER_GAMMA = 2.5   # >1 holds full ink longer, then drops fast (less gradual)

# Wave Fragmentation
FRAGMENT_FREQUENCY = 0.075  
MIN_FRAGMENT_VERTS = 4      


# ==========================================
# 2. NUMBA-ACCELERATED BATCH FRAGMENTATION ENGINE
# ==========================================
@njit(cache=True)
def sample_bilinear_numba(array, x, y):
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0 + 1, array.shape[1] - 1), min(y0 + 1, array.shape[0] - 1)
    return (array[y0, x0] * ((x1 - x) * (y1 - y)) + array[y1, x0] * ((x1 - x) * (y - y0)) +
            array[y0, x1] * ((x - x0) * (y1 - y)) + array[y1, x1] * ((x - x0) * (y - y0)))

@njit(cache=True)
def batch_fragment_paths(
    flat_screen, flat_dem, line_offsets, line_lengths,
    density_map, use_density, outer_a, outer_b, inner_ratio,
    frequency, min_verts, peak_r, peak_c
):
    """
    Splits traced paths into pen-down fragments along a travelling wave.
    In density mode the field sets two things per point:
      * dash duty cycle (how much of each cycle is inked)
      * local frequency (thin terrain gets shorter dashes, not wider blanks)
    The phase is integrated so a changing frequency never jumps.
      radial mode keeps the Hood-style smoothstep fade from the peak centre.
    """
    num_lines = len(line_offsets)

    max_total_pts = len(flat_screen)
    out_frag_screen = np.zeros((max_total_pts, 2), dtype=np.float64)
    out_offsets = np.zeros(max_total_pts, dtype=np.int32)
    out_lengths = np.zeros(max_total_pts, dtype=np.int32)
    out_lines = np.zeros(max_total_pts, dtype=np.int32)

    write_pt_offset = 0
    frag_counter = 0

    for idx in range(num_lines):
        start = line_offsets[idx]
        length = line_lengths[idx]
        if length < 2:
            continue

        phase_val = 0.0
        phase = np.sin(start) * 3.14159265
        p_start = -1

        for i in range(length):
            ds = 0.0
            if i > 0:
                dx = flat_screen[start + i, 0] - flat_screen[start + i - 1, 0]
                dy = flat_screen[start + i, 1] - flat_screen[start + i - 1, 1]
                ds = np.sqrt(dx*dx + dy*dy)

            if use_density:
                density = sample_bilinear_numba(density_map, flat_dem[start + i, 0], flat_dem[start + i, 1])
                if density < 0.0:
                    density = 0.0
                elif density > 1.0:
                    density = 1.0
                shrink = 1.0 - density
                local_freq = frequency * (1.0 + THIN_FREQ_GAIN * shrink)
                duty = THIN_DUTY_LO + (1.0 - THIN_DUTY_LO) * density ** THIN_DUTY_CURVE
                threshold = 1.0 - 2.0 * duty
            else:
                dx_p = (flat_dem[start + i, 0] - peak_c) / outer_a
                dy_p = (flat_dem[start + i, 1] - peak_r) / outer_b
                r = np.sqrt(dx_p*dx_p + dy_p*dy_p)
                t = (r - inner_ratio) / (1.0 - inner_ratio + 1e-8)
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                t = t ** VIGNETTE_FEATHER_GAMMA
                local_freq = frequency
                threshold = 1.0 - 2.0 * (1.0 - t * t * (3.0 - 2.0 * t))

            phase_val += local_freq * ds
            is_down = np.sin(phase_val + phase) >= threshold

            if is_down:
                if p_start == -1:
                    p_start = i
            else:
                if p_start != -1:
                    f_len = i - p_start
                    if f_len >= min_verts:
                        out_offsets[frag_counter] = write_pt_offset
                        out_lengths[frag_counter] = f_len
                        out_lines[frag_counter] = idx
                        out_frag_screen[write_pt_offset : write_pt_offset + f_len] = flat_screen[start + p_start : start + i]
                        write_pt_offset += f_len
                        frag_counter += 1
                    p_start = -1

        if p_start != -1:
            f_len = length - p_start
            if f_len >= min_verts:
                out_offsets[frag_counter] = write_pt_offset
                out_lengths[frag_counter] = f_len
                out_lines[frag_counter] = idx
                out_frag_screen[write_pt_offset : write_pt_offset + f_len] = flat_screen[start + p_start : start + length]
                write_pt_offset += f_len
                frag_counter += 1

    return (out_frag_screen[:write_pt_offset], out_offsets[:frag_counter],
            out_lengths[:frag_counter], out_lines[:frag_counter])


# ==========================================
# 3. GLOBAL DEM STREAMING
# ==========================================
def bbox_from_centre(lat, lon, size_km):
    ew_km, ns_km = size_km
    dlat = ns_km / 110.574
    dlon = ew_km / (111.320 * np.cos(np.radians(lat)))
    return (lon - dlon / 2.0, lat - dlat / 2.0, lon + dlon / 2.0, lat + dlat / 2.0)


def _lon_to_px(lon, z):
    return (lon + 180.0) / 360.0 * (2 ** z) * 256.0


def _lat_to_px(lat, z):
    lat = np.clip(lat, -85.05112878, 85.05112878)
    rad = np.radians(lat)
    return (1.0 - np.log(np.tan(rad) + 1.0 / np.cos(rad)) / np.pi) / 2.0 * (2 ** z) * 256.0


def _terrarium_tile(z, x, y):
    """Stream one 256x256 terrarium PNG tile (cached after first fetch)."""
    path = TILE_CACHE / str(z) / str(x) / f"{y}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = TERRARIUM_URL.format(z=z, x=x, y=y)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=30) as resp:
                    path.write_bytes(resp.read())
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"terrarium tile {z}/{x}/{y} failed: {exc}")
                time.sleep(0.6 * (attempt + 1))
    rgb = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


def _pick_zoom(lat, size_ns_km, target_rows):
    """Choose the zoom whose native ground resolution is at least as fine as the target."""
    target_res = size_ns_km * 1000.0 / target_rows
    z = int(np.ceil(np.log2(156543.03392 * np.cos(np.radians(lat)) / target_res)))
    return int(np.clip(z, 2, TERRARIUM_MAX_ZOOM))


def load_dem_terrarium(bbox, target_rows):
    west, south, east, north = bbox
    z = _pick_zoom((south + north) / 2.0, (north - south) * 110.574, target_rows)

    px_l, px_r = _lon_to_px(west, z), _lon_to_px(east, z)
    py_t, py_b = _lat_to_px(north, z), _lat_to_px(south, z)
    tx0, tx1 = int(np.floor(px_l / 256.0)), int(np.floor((px_r - 1e-6) / 256.0))
    ty0, ty1 = int(np.floor(py_t / 256.0)), int(np.floor((py_b - 1e-6) / 256.0))
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    print(f"  source: terrarium z{z}, {nx}x{ny} = {nx * ny} tiles streamed")

    coords = [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        tiles = list(pool.map(lambda c: _terrarium_tile(z, c[0], c[1]), coords))

    mosaic = np.empty((ny * 256, nx * 256), dtype=np.float32)
    for (x, y), tile in zip(coords, tiles):
        mosaic[(y - ty0) * 256:(y - ty0 + 1) * 256, (x - tx0) * 256:(x - tx0 + 1) * 256] = tile

    c0 = int(round(px_l)) - tx0 * 256
    c1 = int(round(px_r)) - tx0 * 256
    r0 = int(round(py_t)) - ty0 * 256
    r1 = int(round(py_b)) - ty0 * 256
    return mosaic[r0:r1, c0:c1].astype(np.float64)


def load_dem_local(tif_path, bbox):
    with rasterio.open(tif_path) as src:
        west, south, east, north = transform_bounds('EPSG:4326', src.crs, *bbox)
        row0, col0 = src.index(west, north)
        row1, col1 = src.index(east, south)
        col0, col1 = max(0, col0), min(src.width, col1)
        row0, row1 = max(0, row0), min(src.height, row1)
        dem = src.read(1, window=Window(col0, row0, col1 - col0, row1 - row0)).astype(np.float64)
        if src.nodata is not None:
            dem[dem == src.nodata] = np.nan
    if np.isnan(dem).any():
        dem = np.where(np.isnan(dem), np.nanmin(dem), dem)
    print(f"  source: local GeoTIFF, {dem.shape[1]}x{dem.shape[0]} px")
    return dem


def normalise_dem(dem, bbox, target_rows):
    """Resample to square ground pixels and a fixed row count (consistent hatch density)."""
    west, south, east, north = bbox
    mid_lat = (south + north) * 0.5
    ns_m = (north - south) * 110574.0
    ew_m = (east - west) * 111320.0 * np.cos(np.radians(mid_lat))
    rows_f = int(target_rows)
    cols_f = max(2, int(round(rows_f * ew_m / ns_m)))
    if dem.shape != (rows_f, cols_f):
        dem = nd_zoom(dem, (rows_f / dem.shape[0], cols_f / dem.shape[1]), order=1)
        if dem.shape[0] < rows_f or dem.shape[1] < cols_f:
            dem = np.pad(dem, ((0, max(0, rows_f - dem.shape[0])),
                               (0, max(0, cols_f - dem.shape[1]))), mode='edge')
        dem = dem[:rows_f, :cols_f]
    return np.ascontiguousarray(dem, dtype=np.float64), ns_m / rows_f


print(f"Loading DEM for '{PLACE}' ...")
AOI_BBOX = bbox_from_centre(AOI_LAT, AOI_LON, AOI_SIZE_KM)
if DEM_SOURCE == 'terrarium':
    _raw_dem = load_dem_terrarium(AOI_BBOX, TARGET_DEM_ROWS)
else:
    _raw_dem = load_dem_local(TIF_PATH, AOI_BBOX)
dem, PIXEL_SIZE_M = normalise_dem(_raw_dem, AOI_BBOX, TARGET_DEM_ROWS)
del _raw_dem

if '--dem-check' in sys.argv:
    gy, gx = np.gradient(dem, PIXEL_SIZE_M)
    nx, ny, nz = -gx, -gy, np.ones_like(gx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    lx, ly, lz = -0.48, 0.52, 0.70
    hs = (nx * lx + ny * ly + nz * lz) / norm
    img = np.clip((hs + 1.0) * 0.5, 0.0, 1.0) * 255.0
    Image.fromarray(img.astype(np.uint8)).save('dem_check.png')
    p = np.percentile(dem, [1, 50, 99])
    print(f"  shape {dem.shape[1]}x{dem.shape[0]}, px {PIXEL_SIZE_M:.2f} m, "
          f"elev p1/p50/p99 = {p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f} m, range {dem.min():.0f}-{dem.max():.0f} m")
    print("saved dem_check.png (hillshade)")
    raise SystemExit(0)

rows, cols = dem.shape
scale_factor = CANVAS_W / cols
horizontal_span = cols * scale_factor
baseline_height_cap = horizontal_span * 0.34
SCREEN_Y_OFFSET = CANVAS_H * 0.85


def project_points(rot_x, rot_y, z):
    """Low-pitch orthographic projection. Returns screen x, screen y, depth."""
    sx = rot_x + (CANVAS_W / 2.0)
    sy = SCREEN_Y_OFFSET + (rot_y * Y_COMPRESSION * sin_p - z * cos_p)
    depth = -(rot_y * cos_p + z * sin_p)
    return sx, sy, depth


dem_min = float(np.min(dem))
print(f"  crop {cols} x {rows} px, elevation {dem.min():.0f}-{dem.max():.0f} m")
print(f"  ortho: pitch {CAMERA_PITCH_DEG:.0f} deg, {scale_factor:.3f} u/px")

# ---- Camera debug: hidden-surface point cloud, no flowlines ----------------
if '--cam-check' in sys.argv:
    step = max(1, int(round(min(rows, cols) / 700.0)))
    pr, pc = np.mgrid[0:rows:step, 0:cols:step]
    pr, pc = pr.ravel(), pc.ravel()
    xc = (pc - cols / 2.0) * scale_factor
    yc = (pr - rows / 2.0) * scale_factor
    rot_xc = xc * cos_y - yc * sin_y
    rot_yc = xc * sin_y + yc * cos_y
    zs = ((dem[pr, pc] - dem_min) / max(dem.max() - dem_min, 1.0)) * baseline_height_cap * EXAGGERATE_Z
    sx, sy, v = project_points(rot_xc, rot_yc, zs)

    sx_idx = np.round(sx).astype(np.int32)
    sy_idx = np.round(sy).astype(np.int32)
    ok = (sx_idx >= 0) & (sx_idx < CANVAS_W) & (sy_idx >= 0) & (sy_idx < CANVAS_H)

    zbuf = np.full((CANVAS_H, CANVAS_W), np.inf, dtype=np.float64)
    np.minimum.at(zbuf, (sy_idx[ok], sx_idx[ok]), v[ok])
    vis = ok & (v <= zbuf[np.clip(sy_idx, 0, CANVAS_H - 1), np.clip(sx_idx, 0, CANVAS_W - 1)] + 1e-6)

    vmin, vmax = float(v.min()), float(v.max())
    shade = np.clip((v - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    img = np.full((CANVAS_H, CANVAS_W), 255, dtype=np.float64)
    img[sy_idx[vis], sx_idx[vis]] = 235.0 - 190.0 * (1.0 - shade[vis]) ** 1.4

    Image.fromarray(img.astype(np.uint8)).save('cam_check.png')

    zi = int(np.argmax(dem))
    zr, zc2 = np.unravel_index(zi, dem.shape)
    x0 = (zc2 - cols / 2.0) * scale_factor
    y0 = (zr - rows / 2.0) * scale_factor
    rx0 = x0 * cos_y - y0 * sin_y
    ry0 = x0 * sin_y + y0 * cos_y
    sx0, sy0, _ = project_points(np.array([rx0]), np.array([ry0]),
                                 np.array([baseline_height_cap * EXAGGERATE_Z]))
    print(f"  summit {dem[zr, zc2]:.0f} m at screen ({sx0[0]:.0f}, {sy0[0]:.0f})")
    print(f"  cam-check: {int(vis.sum())} visible pts")
    raise SystemExit(0)

dem_guide = gaussian_filter(dem, sigma=10.0)      
dem_feature = gaussian_filter(dem, sigma=1.5)    

dy, dx = np.gradient(dem_guide)
slope_map = np.sqrt(dx**2 + dy**2)
mag = np.where(slope_map == 0, 1.0, slope_map)
flow_y, flow_x = -dy / mag, -dx / mag

dy_feat, dx_feat = np.gradient(dem_feature)
slope_magnitude = np.sqrt(dx_feat**2 + dy_feat**2)
aspect_rad = np.arctan2(-dy_feat, dx_feat)
light_az_rad = np.radians((360.0 - LIGHT_AZIMUTH + 90.0) % 360.0)

directional = np.cos(light_az_rad - aspect_rad)
raw_directional_tone = (1.0 - directional) / 2.0

max_slope = np.percentile(slope_magnitude, 98) if np.max(slope_magnitude) > 0 else 1.0
slope_weight = gaussian_filter(np.clip(slope_magnitude / max_slope, 0.0, 1.0), sigma=1.0)

VALLEY_BLENDING_TONE = 0.25 
blended_tone = (slope_weight * raw_directional_tone) + ((1.0 - slope_weight) * VALLEY_BLENDING_TONE)
tone_map = np.clip(blended_tone ** 0.85, 0.0, 1.0)

# Thinning density field. Elevation mode: the lowest ground in the frame gets
# the shortest dashes; high ground keeps full-length strokes. The field only
# changes dash length and duty, never blanks an area out.
if THINNING_MODE == 'elevation':
    z_lo, z_hi = np.percentile(dem, 2.0), np.percentile(dem, 98.0)
    z_rel = np.clip((dem - z_lo) / max(z_hi - z_lo, 1.0), 0.0, 1.0)
    thin_t = np.clip((z_rel - ELEV_LO_FRAC) / (ELEV_HI_FRAC - ELEV_LO_FRAC), 0.0, 1.0)
elif THINNING_MODE == 'slope':
    slope_ratio = slope_map / PIXEL_SIZE_M
    thin_t = np.clip((slope_ratio - THIN_SLOPE_LO) / (THIN_SLOPE_HI - THIN_SLOPE_LO), 0.0, 1.0)
else:
    thin_t = np.ones_like(dem)

thin_t = thin_t * thin_t * (3.0 - 2.0 * thin_t)
density_map = (THIN_FLOOR + (1.0 - THIN_FLOOR) * thin_t).astype(np.float64)
density_map = gaussian_filter(density_map, sigma=THIN_FIELD_SIGMA)
if THINNING_MODE == 'radial':
    print(f"  pixel size {PIXEL_SIZE_M:.2f} m, radial vignette")
else:
    print(f"  pixel size {PIXEL_SIZE_M:.2f} m, {THINNING_MODE} density "
          f"{density_map.min():.2f}-{density_map.max():.2f} (median {np.median(density_map):.2f})")


# ==========================================
# 4. COMPUTE PROJECTION DEPTH BUFFER & PEAK LOCATIONS
# ==========================================
print("Building depth buffer maps...")
rc, cc = np.mgrid[0:rows, 0:cols]
px_flat, py_flat = cc.ravel(), rc.ravel()

xc = (px_flat - cols / 2.0) * scale_factor
yc = (py_flat - rows / 2.0) * scale_factor

z_normalized = dem_feature.ravel() - dem_min
max_true_signal = np.max(z_normalized) if np.max(z_normalized) > 0 else 1.0
zc = (z_normalized / max_true_signal) * baseline_height_cap * EXAGGERATE_Z

rot_xc = xc * cos_y - yc * sin_y
rot_yc = xc * sin_y + yc * cos_y

screen_x, screen_y, depth_vals = project_points(rot_xc, rot_yc, zc)

sx_idx = np.clip(np.round(screen_x).astype(np.int32), 0, CANVAS_W - 1)
sy_idx = np.clip(np.round(screen_y).astype(np.int32), 0, CANVAS_H - 1)

depth_buffer = np.full((CANVAS_H, CANVAS_W), np.inf, dtype=np.float32)
np.minimum.at(depth_buffer, (sy_idx, sx_idx), depth_vals.astype(np.float32))

filled_depth = minimum_filter(depth_buffer, size=3)
depth_buffer = np.where((depth_buffer == np.inf) & (filled_depth < np.inf), filled_depth, depth_buffer)
depth_buffer = np.where(depth_buffer == np.inf, depth_buffer[depth_buffer < np.inf].max() + 9999.0, depth_buffer)

peak_r_dem, peak_c_dem = np.unravel_index(np.argmax(dem_feature), dem_feature.shape)
VIGNETTE_DEM_OUTER_A = (VIGNETTE_OUTER_A_KM * 1000.0) / PIXEL_SIZE_M
VIGNETTE_DEM_OUTER_B = (VIGNETTE_OUTER_B_KM * 1000.0) / PIXEL_SIZE_M
VIGNETTE_DEM_INNER_RATIO = VIGNETTE_CORE_KM / VIGNETTE_OUTER_A_KM
print(f"  radial vignette centre ({peak_c_dem:.0f}, {peak_r_dem:.0f}), "
      f"outer {VIGNETTE_DEM_OUTER_A:.0f} x {VIGNETTE_DEM_OUTER_B:.0f} px")


# ==========================================
# 5. GENERATE STRUCTURAL RIDGELINES
# ==========================================
print("Extracting spine networks...")
inverted_dem = np.max(dem_guide) - dem_guide
flat_sorted_indices = np.argsort(inverted_dem.ravel())[::-1] 

@njit(cache=True)
def compute_topographic_spines(inv_dem, flat_idx):
    h, w = inv_dem.shape
    acc = np.ones((h, w), dtype=np.float32)
    dr, dc = [-1, -1, -1, 0, 0, 1, 1, 1], [-1, 0, 1, -1, 1, -1, 0, 1]
    down_r, down_c = np.full((h, w), -1, dtype=np.int32), np.full((h, w), -1, dtype=np.int32)
    
    for idx in flat_idx:
        r, c = idx // w, idx % w
        best_slope, best_n = 0.0, -1
        for i in range(8):
            nr, nc = r + dr[i], c + dc[i]
            if 0 <= nr < h and 0 <= nc < w:
                slope = inv_dem[r, c] - inv_dem[nr, nc]
                if slope > best_slope:
                    best_slope, best_n = slope, i
        if best_n != -1:
            nr, nc = r + dr[best_n], c + dc[best_n]
            down_r[r, c], down_c[r, c] = nr, nc
            acc[nr, nc] += acc[r, c]
    return acc, down_r, down_c

acc, down_r, down_c = compute_topographic_spines(inverted_dem, flat_sorted_indices)

@njit(cache=True)
def extract_clean_spine_paths(acc, down_r, down_c, thresh, min_len):
    h, w = acc.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    out_lines = np.zeros((4000, 1000, 2), dtype=np.float32)
    out_counts = np.zeros(4000, dtype=np.int32)
    l_idx = 0
    
    for r in range(0, h):
        for c in range(0, w):
            if acc[r, c] >= thresh and not visited[r, c]:
                curr_r, curr_c, pt_cnt = r, c, 0
                while curr_r != -1 and pt_cnt < 1000:
                    if visited[curr_r, curr_c] and pt_cnt > 0:
                        out_lines[l_idx, pt_cnt] = [curr_c, curr_r]
                        pt_cnt += 1
                        break
                    visited[curr_r, curr_c] = True
                    out_lines[l_idx, pt_cnt] = [curr_c, curr_r]
                    pt_cnt += 1
                    curr_r, curr_c = down_r[curr_r, curr_c], down_c[curr_r, curr_c]
                    
                if pt_cnt >= min_len and l_idx < 4000:
                    out_counts[l_idx] = pt_cnt
                    l_idx += 1
    return out_lines[:l_idx], out_counts[:l_idx]

out_lines, out_counts = extract_clean_spine_paths(
    acc, down_r, down_c, float(cols * RIDGE_ACCUM_FACTOR), RIDGE_MIN_LEN
)
print(f"  extracted {len(out_counts)} spine paths, {int(out_counts.sum())} px total")

# Flat buffers tracking geometries for batch Numba acceleration execution loops
ridge_screen_list, ridge_dem_list, ridge_depths = [], [], []

# Matrix used to block flowlines from routing over topographic ridges
shared_occupied_grid = np.zeros((rows, cols), dtype=np.bool_)

for idx in range(len(out_counts)):
    path = out_lines[idx, :out_counts[idx]]
    valid = np.ones(len(path), dtype=bool)
    valid[1:] = np.any(np.diff(path, axis=0) != 0, axis=1)
    path = path[valid]
    if len(path) < 5: continue
        
    try:
        tck, u = splprep([path[:, 0], path[:, 1]], s=RIDGE_SMOOTHING_FACTOR)
        smoothed = np.column_stack(splev(np.linspace(0, 1, max(len(path) * 3, 100)), tck))
    except:
        smoothed = path

    px_r, py_r = smoothed[:, 0], smoothed[:, 1]
    
    # Inject ridgeline traces natively into the exclusion layer before flow computation loops
    for pr, pc in zip(py_r, px_r):
        grid_r, grid_c = int(round(pr)), int(round(pc))
        if 0 <= grid_r < rows and 0 <= grid_c < cols:
            shared_occupied_grid[grid_r, grid_c] = True

    z_arr_r = dem_feature[np.clip(py_r.astype(int), 0, rows-1), np.clip(px_r.astype(int), 0, cols-1)]
    
    xc_r = (px_r - cols / 2.0) * scale_factor
    yc_r = (py_r - rows / 2.0) * scale_factor
    zc_r = ((z_arr_r - dem_min) / max_true_signal) * baseline_height_cap * EXAGGERATE_Z
    
    rot_x_r = xc_r * cos_y - yc_r * sin_y
    rot_y_r = xc_r * sin_y + yc_r * cos_y
    
    sx_vals_r, sy_vals_r, depths_r = project_points(rot_x_r, rot_y_r, zc_r)
    
    visible_mask = depths_r <= (depth_buffer[np.clip(np.round(sy_vals_r).astype(np.int32), 0, CANVAS_H - 1), 
                                             np.clip(np.round(sx_vals_r).astype(np.int32), 0, CANVAS_W - 1)] + DEPTH_TOLERANCE)
    
    current_seg, current_depths = [], []
    i, n_pts = 0, len(smoothed)
    seg_start = 0
    
    while i < n_pts:
        if visible_mask[i]:
            if not current_seg: seg_start = i
            current_seg.append((sx_vals_r[i], sy_vals_r[i]))
            current_depths.append(depths_r[i])
            i += 1
        else:
            gap_end = i
            while gap_end < n_pts and not visible_mask[gap_end]: gap_end += 1
            if gap_end < n_pts:
                p1_x, p1_y = sx_vals_r[i - 1] if i > 0 else sx_vals_r[i], sy_vals_r[i - 1] if i > 0 else sy_vals_r[i]
                if np.sqrt((sx_vals_r[gap_end] - p1_x)**2 + (sy_vals_r[gap_end] - p1_y)**2) <= MAX_GAP_PIXELS:
                    for g_idx in range(i, gap_end):
                        current_seg.append((sx_vals_r[g_idx], sy_vals_r[g_idx]))
                        current_depths.append(depths_r[g_idx])
                    i = gap_end
                    continue
            if len(current_seg) >= 4:
                ridge_screen_list.append(np.array(current_seg))
                ridge_dem_list.append(smoothed[seg_start:i])
                ridge_depths.append(np.mean(current_depths))
            current_seg, current_depths = [], []
            i = gap_end
            
    if len(current_seg) >= 4:
        ridge_screen_list.append(np.array(current_seg))
        ridge_dem_list.append(smoothed[seg_start:n_pts])
        ridge_depths.append(np.mean(current_depths))

# Extra seed band hugging the spine network
ridge_dist = distance_transform_edt(~shared_occupied_grid)
ridge_band = (ridge_dist >= 2.0) & (ridge_dist <= RIDGE_SEED_BAND)
ys_band, xs_band = np.where(ridge_band)
band_mask = (xs_band % RIDGE_SEED_STEP == 0) & (ys_band % RIDGE_SEED_STEP == 0)
ridge_seeds = np.column_stack([xs_band[band_mask], ys_band[band_mask]]).astype(np.float64)
print(f"  visible ridge segments: {len(ridge_screen_list)}")
print(f"  ridge-band seeds: {len(ridge_seeds)}")


# ==========================================
# 6. GENERATE FLOWLINES (CALIBRATED TRACING)
# ==========================================
print("Simulating topography vector flowline tracing...")

@njit(cache=True)
def get_local_radius(tone_val, shadow_min, highlight_max):
    return shadow_min + (highlight_max - shadow_min) * (1.0 - tone_val)

@njit(cache=True)
def is_valid_and_free(x, y, shadow_min, highlight_max, rows, cols, occupied, tone_map):
    if x < 0 or x >= cols or y < 0 or y >= rows: return False
    img_y, img_x = int(round(y)), int(round(x))
    if img_y >= rows or img_x >= cols: return False
    if occupied[img_y, img_x]: return False
        
    local_min_dist = get_local_radius(tone_map[img_y, img_x], shadow_min, highlight_max)
    r_buf = int(np.ceil(local_min_dist))
    rad_sq = local_min_dist**2
    
    for r in range(max(0, img_y - r_buf), min(rows, img_y + r_buf + 1)):
        for c in range(max(0, img_x - r_buf), min(cols, img_x + r_buf + 1)):
            if occupied[r, c] and ((float(c) - x)**2 + (float(r) - y)**2) < rad_sq:
                return False
    return True

@njit(cache=True)
def mark_occupied_radius(x, y, rows, cols, occupied):
    img_y, img_x = int(round(y)), int(round(x))
    r_buf = 1
    for r in range(max(0, img_y - r_buf), min(rows, img_y + r_buf + 1)):
        for c in range(max(0, img_x - r_buf), min(cols, img_x + r_buf + 1)):
            occupied[r, c] = True

@njit(cache=True)
def trace_topography(seeds, flow_x, flow_y, slope_map, occupied, max_steps, step_size, 
                      shadow_min, highlight_max, slope_thresh, min_len, rows, cols, all_points, 
                      path_segments, p_idx, l_idx, max_points, tone_map):
    fwd_path = np.zeros((max_steps + 1, 2), dtype=np.float64)
    bwd_path = np.zeros((max_steps + 1, 2), dtype=np.float64)
    
    for i in range(len(seeds)):
        sx, sy = seeds[i, 0], seeds[i, 1]
        if sx < 0 or sx >= cols or sy < 0 or sy >= rows: continue
        if sample_bilinear_numba(slope_map, sx, sy) < slope_thresh or not is_valid_and_free(sx, sy, shadow_min, highlight_max, rows, cols, occupied, tone_map): continue

        cx, cy, fwd_len = sx, sy, 1
        fwd_path[0] = [sx, sy]
        for _ in range(max_steps):
            f_x1, f_y1 = sample_bilinear_numba(flow_x, cx, cy), sample_bilinear_numba(flow_y, cx, cy)
            tx, ty = cx + f_x1 * step_size, cy + f_y1 * step_size
            nx = cx + 0.5 * (f_x1 + sample_bilinear_numba(flow_x, tx, ty)) * step_size
            ny = cy + 0.5 * (f_y1 + sample_bilinear_numba(flow_y, tx, ty)) * step_size
            
            if nx < 0 or nx >= cols or ny < 0 or ny >= rows: break
            if is_valid_and_free(nx, ny, shadow_min, highlight_max, rows, cols, occupied, tone_map):
                if sample_bilinear_numba(slope_map, nx, ny) < slope_thresh: break
                fwd_path[fwd_len] = [nx, ny]
                fwd_len += 1; cx, cy = nx, ny
            else: break
                
        cx, cy, bwd_len = sx, sy, 0
        for _ in range(max_steps):
            f_x1, f_y1 = sample_bilinear_numba(flow_x, cx, cy), sample_bilinear_numba(flow_y, cx, cy)
            tx, ty = cx - f_x1 * step_size, cy - f_y1 * step_size
            nx = cx - 0.5 * (f_x1 + sample_bilinear_numba(flow_x, tx, ty)) * step_size
            ny = cy - 0.5 * (f_y1 + sample_bilinear_numba(flow_y, tx, ty)) * step_size
            
            if nx < 0 or nx >= cols or ny < 0 or ny >= rows: break
            if is_valid_and_free(nx, ny, shadow_min, highlight_max, rows, cols, occupied, tone_map):
                if sample_bilinear_numba(slope_map, nx, ny) < slope_thresh: break
                bwd_path[bwd_len] = [nx, ny]
                bwd_len += 1; cx, cy = nx, ny
            else: break
                
        total_len = fwd_len + bwd_len
        if total_len >= min_len: 
            if p_idx + total_len >= max_points: break 
            path_segments[l_idx] = [p_idx, total_len]
            w_idx = p_idx
            for p in range(bwd_len - 1, -1, -1):
                all_points[w_idx] = bwd_path[p]
                mark_occupied_radius(bwd_path[p, 0], bwd_path[p, 1], rows, cols, occupied)
                w_idx += 1
            for p in range(fwd_len):
                all_points[w_idx] = fwd_path[p]
                mark_occupied_radius(fwd_path[p, 0], fwd_path[p, 1], rows, cols, occupied)
                w_idx += 1
            p_idx += total_len; l_idx += 1
    return p_idx, l_idx

global_points = np.zeros((15000000, 2), dtype=np.float64)
global_segments = np.zeros((300000, 2), dtype=np.int32)
global_point_idx, global_line_idx = 0, 0

# Pass 0: seed the ridgeline band before the regular grid passes
np.random.seed(RANDOM_SEED)
np.random.shuffle(ridge_seeds)
global_point_idx, global_line_idx = trace_topography(
    ridge_seeds, flow_x, flow_y, slope_map, shared_occupied_grid, MAX_STEPS, STEP_SIZE, 
    SHADOW_MIN_SPACING, HIGHLIGHT_MAX_SPACING, SLOPE_THRESHOLD, MIN_LINE_LENGTH, rows, cols, global_points, 
    global_segments, global_point_idx, global_line_idx, 15000000, tone_map
)

for pass_num, spacing in enumerate(PASS_SPACINGS):
    ys = np.arange(0, rows, spacing)
    xs = np.arange(0, cols, spacing)
    grid_x, grid_y = np.meshgrid(xs, ys)
    seeds_arr = np.column_stack((grid_x.ravel(), grid_y.ravel())).astype(np.float64)
    np.random.seed(RANDOM_SEED + pass_num)
    np.random.shuffle(seeds_arr)
    
    global_point_idx, global_line_idx = trace_topography(
        seeds_arr, flow_x, flow_y, slope_map, shared_occupied_grid, MAX_STEPS, STEP_SIZE, 
        SHADOW_MIN_SPACING, HIGHLIGHT_MAX_SPACING, SLOPE_THRESHOLD, MIN_LINE_LENGTH, rows, cols, global_points, 
        global_segments, global_point_idx, global_line_idx, 15000000, tone_map
    )

raw_flow_segments = global_segments[:global_line_idx]


# ==========================================
# 7. VISIBILITY OCCLUSION & RAW GEOMETRY EXTRACTION
# ==========================================
print("Resolving valley depth buffers and projection arrays...")
flow_screen_list, flow_dem_list, flow_depths = [], [], []

for idx in range(len(raw_flow_segments)):
    start, length = raw_flow_segments[idx, 0], raw_flow_segments[idx, 1]
    if length < 2: continue
        
    px_array = global_points[start : start + length, 0]
    py_array = global_points[start : start + length, 1]
    
    z_feat = dem_feature[np.clip(py_array.astype(int), 0, rows-1), np.clip(px_array.astype(int), 0, cols-1)] 
    z_guide = dem_guide[np.clip(py_array.astype(int), 0, rows-1), np.clip(px_array.astype(int), 0, cols-1)]
    z_arr = (z_feat * 0.3) + (z_guide * 0.7)
    
    xc_line = (px_array - cols / 2.0) * scale_factor
    yc_line = (py_array - rows / 2.0) * scale_factor
    zc_line = ((z_arr - dem_min) / max_true_signal) * baseline_height_cap * EXAGGERATE_Z
    
    rot_x_line = xc_line * cos_y - yc_line * sin_y
    rot_y_line = xc_line * sin_y + yc_line * cos_y
    
    sx_vals, sy_vals, depths = project_points(rot_x_line, rot_y_line, zc_line)
    
    terrain_depths = depth_buffer[np.clip(np.round(sy_vals).astype(np.int32), 0, CANVAS_H - 1), 
                                  np.clip(np.round(sx_vals).astype(np.int32), 0, CANVAS_W - 1)]
    
    current_segment, current_depths = [], []
    momentum = 3  
    seg_start = 0
    
    for i in range(length):
        is_visible = depths[i] <= (terrain_depths[i] + 2.5)
        momentum = min(momentum + 1, 4) if is_visible else max(momentum - 1, 0)
        
        if momentum > 0:
            if not current_segment: seg_start = i
            current_segment.append((sx_vals[i], sy_vals[i]))
            current_depths.append(depths[i])
        else:
            if len(current_segment) >= 6:  
                flow_screen_list.append(np.array(current_segment))
                flow_dem_list.append(np.column_stack([px_array[seg_start:i], py_array[seg_start:i]]))
                flow_depths.append(np.mean(current_depths))
            current_segment, current_depths = [], []
            
    if len(current_segment) >= 6:
        flow_screen_list.append(np.array(current_segment))
        flow_dem_list.append(np.column_stack([px_array[seg_start:length], py_array[seg_start:length]]))
        flow_depths.append(np.mean(current_depths))


# ==========================================
# 7.5 HIGH PERFORMANCE JIT PATH FRAGMENTATION
# ==========================================
print(f"Fragmenting paths with {THINNING_MODE} thinning using optimized Numba execution blocks...")
render_queue = []

def pack_and_flatten_geometries(screen_list, dem_list):
    lengths = np.array([len(x) for x in screen_list], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int32)
    flat_screen = np.vstack(screen_list) if screen_list else np.zeros((0, 2))
    flat_dem = np.vstack(dem_list) if dem_list else np.zeros((0, 2))
    return flat_screen, flat_dem, offsets, lengths

def unpack_fragmented_array(flat_screen, offsets, lengths):
    return [flat_screen[start : start + length] for start, length in zip(offsets, lengths)]

# --- Process Ridgelines ---
if len(ridge_screen_list) > 0:
    r_flat_scr, r_flat_dem, r_offsets, r_lengths = pack_and_flatten_geometries(ridge_screen_list, ridge_dem_list)
    
    frags_scr, frag_offsets, frag_lengths, frag_lines = batch_fragment_paths(
        r_flat_scr, r_flat_dem, r_offsets, r_lengths,
        density_map, THINNING_MODE != 'radial',
        VIGNETTE_DEM_OUTER_A, VIGNETTE_DEM_OUTER_B, VIGNETTE_DEM_INNER_RATIO,
        FRAGMENT_FREQUENCY * 0.5, MIN_FRAGMENT_VERTS, peak_r_dem, peak_c_dem
    )
    
    unpacked_frags = unpack_fragmented_array(frags_scr, frag_offsets, frag_lengths)
    for frag, src_line in zip(unpacked_frags, frag_lines):
        render_queue.append({'type': 'ridge', 'depth': ridge_depths[src_line], 'path': frag})

# --- Process Flowlines ---
if len(flow_screen_list) > 0:
    f_flat_scr, f_flat_dem, flow_offsets, flow_lengths = pack_and_flatten_geometries(flow_screen_list, flow_dem_list)
    
    frags_scr, frag_offsets, frag_lengths, frag_lines = batch_fragment_paths(
        f_flat_scr, f_flat_dem, flow_offsets, flow_lengths,
        density_map, THINNING_MODE != 'radial',
        VIGNETTE_DEM_OUTER_A, VIGNETTE_DEM_OUTER_B, VIGNETTE_DEM_INNER_RATIO,
        FRAGMENT_FREQUENCY, MIN_FRAGMENT_VERTS, peak_r_dem, peak_c_dem
    )
    
    unpacked_frags = unpack_fragmented_array(frags_scr, frag_offsets, frag_lengths)
    for frag, src_line in zip(unpacked_frags, frag_lines):
        render_queue.append({'type': 'flow', 'depth': flow_depths[src_line], 'path': frag})

# Sort elements using painter's depth order
render_queue.sort(key=lambda x: x['depth'], reverse=True)


# ==========================================
# 8. ASSEMBLE AND RENDER EXPORT (PUBLISHABLE PRESET)
# ==========================================
print("Exporting vector output to stylized SVG markup patterns...")

# We inject a native SVG texture pipeline using fine mathematical noise primitives
svg_elements = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" '
    f'width="100%" height="100%" style="background-color: {BG_COLOR};">\n',
    '  <defs>\n',
    '    \n',
    '    <filter id="paper-texture" x="0%" y="0%" width="100%" height="100%">\n',
    '      <feTurbulence type="fractalNoise" baseFrequency="0.04" numOctaves="4" result="noise"/>\n',
    '      <feDiffuseLighting in="noise" lighting-color="#ffffff" surfaceScale="1.2" result="light">\n',
    '        <feDistantLight azimuth="60" elevation="55"/>\n',
    '      </feDiffuseLighting>\n',
    '      <feComponentTransfer>\n',
    '        <feFuncR type="linear" slope="0.92"/>\n',
    '        <feFuncG type="linear" slope="0.91"/>\n',
    '        <feFuncB type="linear" slope="0.88"/>\n',
    '      </feComponentTransfer>\n',
    '      <feBlend mode="multiply" in="SourceGraphic" result="blend"/>\n',
    '    </filter>\n',
    '  </defs>\n\n',
    '  \n',
    '  <g filter="url(#paper-texture)">\n',
    f'    <rect width="{CANVAS_W}" height="{CANVAS_H}" fill="{BG_COLOR}"/>\n'
]

# Write out vector path configurations with distance haze: the far field keeps
# the same line style but loses ink weight and opacity, so it reads as atmosphere.
depth_values = np.array([item['depth'] for item in render_queue], dtype=np.float64)
if len(depth_values):
    d_lo, d_hi = float(depth_values.min()), float(depth_values.max())
    depth_span = max(d_hi - d_lo, 1e-9)
else:
    d_lo, depth_span = 0.0, 1.0

for item in render_queue:
    path_data = "M " + " L ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in item['path'])
    t = (item['depth'] - d_lo) / depth_span
    t = max(0.0, (t - HAZE_START) / (1.0 - HAZE_START))
    fade = t ** HAZE_GAMMA
    w = UNIFIED_THICKNESS * (1.0 - HAZE_THIN * fade)
    op = 0.92 * (1.0 - HAZE_STRENGTH * fade)
    svg_elements.append(
        f'    <path d="{path_data}" stroke="{UNIFIED_COLOR}" stroke-width="{w:.2f}" '
        f'fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="{op:.3f}"/>\n'
    )

svg_elements.append('  </g>\n')
svg_elements.append('</svg>\n')

output_file = f"output_{PLACE}.svg"
with open(output_file, 'w') as f:
    f.writelines(svg_elements)

print(f"Success! Output cleanly saved to {output_file}.")