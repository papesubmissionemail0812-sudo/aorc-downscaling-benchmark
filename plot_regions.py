#!/usr/bin/env python3
"""
Plot SW (train) and NE (test) bounding boxes over a satellite image of Texas.
Legend is placed horizontally below the x-axis label.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import geopandas as gpd
import contextily as ctx
import warnings
warnings.filterwarnings('ignore')

# ─── Coordinate calculations ────────────────────────────────────────────────
LAT_MIN, LAT_MAX = 25.8, 36.6
LON_MIN, LON_MAX = -106.7, -93.5

dx = 1.0 / 120.0   # AORC 1km ≈ 1/120°

NROWS = 1296
NCOLS = 1584
PS    = 512

sw_lat_min = LAT_MIN
sw_lat_max = LAT_MIN + (PS - 1) * dx
sw_lon_min = LON_MIN
sw_lon_max = LON_MIN + (PS - 1) * dx

ne_lat_min = LAT_MIN + (NROWS - PS) * dx
ne_lat_max = LAT_MIN + (NROWS - 1) * dx
ne_lon_min = LON_MIN + (NCOLS - PS) * dx
ne_lon_max = LON_MIN + (NCOLS - 1) * dx

print(f"SW (Train): lat [{sw_lat_min:.3f}, {sw_lat_max:.3f}]N  lon [{sw_lon_min:.3f}, {sw_lon_max:.3f}]W")
print(f"NE (Test) : lat [{ne_lat_min:.3f}, {ne_lat_max:.3f}]N  lon [{ne_lon_min:.3f}, {ne_lon_max:.3f}]W")

# ─── State boundaries ────────────────────────────────────────────────────────
url = "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip"
print("Loading state boundaries...")
states = gpd.read_file(url)
texas  = states[states['name'] == 'Texas']

# ─── Figure with extra bottom margin for the legend ──────────────────────────
fig, ax = plt.subplots(figsize=(11, 9))
fig.subplots_adjust(bottom=0.18)   # reserve space below axes for legend

pad_x, pad_y = 1.2, 0.8
ax.set_xlim(LON_MIN - pad_x, LON_MAX + pad_x)
ax.set_ylim(LAT_MIN - pad_y, LAT_MAX + pad_y)

# Satellite tiles
ctx.add_basemap(
    ax,
    crs='EPSG:4326',
    source=ctx.providers.Esri.WorldImagery,
    zoom=5,
    attribution=False,
)

# State borders
states.plot(ax=ax, facecolor='none', edgecolor='white', linewidth=0.8, alpha=0.7)
texas.plot(ax=ax,  facecolor='none', edgecolor='black', linewidth=2.5)

# ─── Bounding boxes ──────────────────────────────────────────────────────────
TRAIN_COLOR = '#FF6B35'
TEST_COLOR  = '#00CFFF'
LW = 2.5

def draw_box(ax, lon_min, lat_min, lon_max, lat_max, color, lw=LW):
    ax.add_patch(mpatches.Rectangle(
        (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
        linewidth=0, facecolor=color, alpha=0.18,
    ))
    ax.add_patch(mpatches.Rectangle(
        (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
        linewidth=lw, edgecolor=color, facecolor='none',
    ))

draw_box(ax, sw_lon_min, sw_lat_min, sw_lon_max, sw_lat_max, TRAIN_COLOR)
draw_box(ax, ne_lon_min, ne_lat_min, ne_lon_max, ne_lat_max, TEST_COLOR)

# Labels inside boxes (no "Texas")
ax.text(
    (sw_lon_min + sw_lon_max) / 2, (sw_lat_min + sw_lat_max) / 2,
    'Train', ha='center', va='center', fontsize=13, fontweight='bold',
    color='white',
    bbox=dict(boxstyle='round,pad=0.3', facecolor=TRAIN_COLOR, edgecolor='none', alpha=0.85),
)
ax.text(
    (ne_lon_min + ne_lon_max) / 2, (ne_lat_min + ne_lat_max) / 2,
    'Test', ha='center', va='center', fontsize=13, fontweight='bold',
    color='white',
    bbox=dict(boxstyle='round,pad=0.3', facecolor=TEST_COLOR, edgecolor='none', alpha=0.85),
)

# ─── Axes labels & title ─────────────────────────────────────────────────────
ax.set_xlabel('Longitude (°)', fontsize=11, labelpad=8)
ax.set_ylabel('Latitude (°)', fontsize=11)
ax.set_title('AORC Downscaling — Training & Test Spatial Regions',
             fontsize=14, fontweight='bold', pad=12)
ax.tick_params(labelsize=9)
ax.grid(True, linestyle='--', linewidth=0.4, color='white', alpha=0.5)

# ─── Horizontal legend below the x-axis label ────────────────────────────────
legend_handles = [
    mpatches.Patch(
        facecolor=TRAIN_COLOR, edgecolor=TRAIN_COLOR, alpha=0.85,
        label=(f'Train / Val / Test-temporal  '
               f'(Lat {sw_lat_min:.2f}°–{sw_lat_max:.2f}°N, '
               f'Lon {abs(sw_lon_min):.2f}°–{abs(sw_lon_max):.2f}°W)')
    ),
    mpatches.Patch(
        facecolor=TEST_COLOR, edgecolor=TEST_COLOR, alpha=0.85,
        label=(f'Test-spatial / Test-OOD  '
               f'(Lat {ne_lat_min:.2f}°–{ne_lat_max:.2f}°N, '
               f'Lon {abs(ne_lon_min):.2f}°–{abs(ne_lon_max):.2f}°W)')
    ),
    Line2D([0], [0], color='black', linewidth=2.5, label='Texas state border'),
]

# Place legend in figure coordinates, centred below the axes
fig.legend(
    handles=legend_handles,
    loc='lower center',
    bbox_to_anchor=(0.5, 0.01),   # (x, y) in figure fraction
    ncol=3,
    fontsize=8.5,
    framealpha=0.9,
    edgecolor='#cccccc',
    handlelength=1.5,
    handleheight=1.2,
    columnspacing=1.2,
)

out = './region_map.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved → {out}")
