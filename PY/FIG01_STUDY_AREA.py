"""
Fig. 1 - Study area and AirKorea stations
=========================================
Input : DATA/MAP/airkorea_stations_geocoded.csv, DATA/MAP/SGG_korea_simplified.gpkg
Output: RESULTS/FIGS/Fig1.png
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import common as c

# Averaging domain as drawn in the published figure (degrees E, degrees N).
# See DATA/README.md for the domain of each supplied satellite and ERA5 series.
BOX_LON = (125, 130)
BOX_LAT = (33, 38.5)
# Approximate position of Yeongheung station, corrected by hand (lat, lon)
FIX_YEONGHEUNG = (37.25, 126.47)

c.set_style(**{"axes.spines.top": True, "axes.spines.right": True})


def main():
    stations = pd.read_csv(c.DATA / "MAP" / "airkorea_stations_geocoded.csv",
                           encoding="utf-8-sig")
    stations.loc[stations["STATION"] == "영흥", ["lat", "lon"]] = FIX_YEONGHEUNG
    boundary = gpd.read_file(c.DATA / "MAP" / "SGG_korea_simplified.gpkg")

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    boundary.boundary.plot(ax=ax, color="#B0B0B0", linewidth=0.25, zorder=1)

    for sido, name in c.PROVINCES.items():
        sub = stations[stations["SIDO"] == sido]
        marker = c.PROVINCE_MARKER[sido]
        ax.scatter(sub["lon"], sub["lat"], s=10 if marker == "o" else 13, marker=marker,
                   color=c.PROVINCE_COLOR[sido], edgecolor="white", linewidth=0.2,
                   zorder=3, label=f"{name} ({len(sub)})")

    # Averaging domain of the satellite and reanalysis data
    ax.add_patch(Rectangle((BOX_LON[0], BOX_LAT[0]), np.ptp(BOX_LON), np.ptp(BOX_LAT),
                           fill=False, edgecolor="black", linewidth=1.0,
                           linestyle="--", zorder=4))
    ax.text(BOX_LON[1] - 0.08, BOX_LAT[0] + 0.08,
            "Satellite and ERA5\naveraging domain\n"
            f"({BOX_LON[0]}–{BOX_LON[1]}°E, {BOX_LAT[0]}–{BOX_LAT[1]}°N)",
            ha="right", va="bottom", fontsize=7, zorder=5)

    # Ulleung Island lies outside the domain
    ulleung = stations[stations["STATION"] == "울릉읍"].iloc[0]
    ax.annotate("Ulleung", xy=(ulleung["lon"], ulleung["lat"]), xytext=(130.87, 37.8),
                fontsize=7, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.4,
                                shrinkA=1, shrinkB=2))

    ax.set_xlim(124.3, 131.4)
    ax.set_ylim(32.85, 38.95)
    ax.set_aspect(1 / np.cos(np.deg2rad(36)))
    ax.set_xticks(range(125, 132), [f"{x}°E" for x in range(125, 132)])
    ax.set_yticks(range(33, 39), [f"{y}°N" for y in range(33, 39)])
    ax.set_xlabel("Geodetic longitude [degree]")
    ax.set_ylabel("Geodetic latitude [degree]")
    ax.grid(True, linestyle="--", linewidth=0.3, color="#D0D0D0", zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.2,
              borderaxespad=0, title=f"Province (n = {len(stations)})",
              title_fontsize=8, alignment="left")
    c.save_figure(fig, "Fig1.png")


if __name__ == "__main__":
    main()
