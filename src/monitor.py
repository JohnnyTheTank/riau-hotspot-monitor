"""Riau Hotspot Monitor.

Pulls near-real-time fire hotspots for Riau Province from NASA FIRMS,
cleans them, keeps a running history, and publishes a one-page daily
data story (headline, key numbers, map, interpretation) to docs/ for GitHub Pages.

Usage:
    FIRMS_MAP_KEY=xxxx python src/monitor.py            # live data
    python src/monitor.py --input tests/sample.csv      # offline / test run
"""

from __future__ import annotations

import argparse
import io
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import requests
from folium.plugins import HeatMap, MarkerCluster

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
HISTORY_CSV = DATA_DIR / "history.csv"
REPO_URL = "https://github.com/roslynup/riau-hotspot-monitor"

# Official province outline: geoBoundaries IDN ADM1 (OpenStreetMap-derived, ODbL 1.0), Riau feature only.
BOUNDARY_GEOJSON = ROOT / "geo" / "riau_boundary.geojson"
GEOBOUNDARIES_URL = "https://www.geoboundaries.org/"

# Switch: False = count every hotspot in the bounding box below (includes edges of Jambi, West Sumatra,
# North Sumatra and Riau Islands) and say so in the wording. True = clip to the real province boundary.
CLIP_TO_PROVINCE = False
AREA = "Riau" if CLIP_TO_PROVINCE else "the Riau region (bounding box)"
SPREAD = "the province" if CLIP_TO_PROVINCE else "the region"
OUTLINE_LABEL = "Riau province boundary" if CLIP_TO_PROVINCE else "Monitoring area (bounding box)"
AREA_LIMIT = (
    "Only hotspots inside the Riau province boundary are counted; a hotspot right on the border may be "
    "assigned to the wrong side." if CLIP_TO_PROVINCE else
    "The area covered is a rectangle (bounding box) around Riau, not the official province border, so it "
    "also includes edges of Jambi, West Sumatra, North Sumatra and Riau Islands.")
BOUNDARY_CREDIT = (
    f'<p>Province boundary: <a href="{GEOBOUNDARIES_URL}" target="_blank" rel="noopener">geoBoundaries</a> '
    "(Runfola et al. 2020), Indonesia ADM1, from © OpenStreetMap contributors, ODbL 1.0.</p>"
    if CLIP_TO_PROVINCE else "")

# Download box for the FIRMS API: west, south, east, north (lon/lat). It covers the whole province
# (boundary extent 100.07-103.81 E, 1.12 S-2.56 N); with CLIP_TO_PROVINCE on, points are clipped to the boundary.
RIAU_BBOX = (100.0, -1.2, 104.0, 2.9)
MAP_CENTER = (0.5, 101.8)

# VIIRS sensors give the best resolution (375 m) for small fires.
SOURCES = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{bbox}/{days}"
MAX_DAYS = 5  # the FIRMS area API rejects longer ranges ("expects 1-5")

GRID_DEG = 0.1  # ~11 km cells used to find clusters of hotspots
KEEP_COLUMNS = ["latitude", "longitude", "acq_date", "acq_time", "satellite",
                "confidence", "frp", "daynight", "source"]
CELL_COLUMNS = ["cell_lat", "cell_lon", "hotspots", "high_conf", "max_frp", "last_seen"]

# Western Indonesia Time. Fixed offset (no daylight saving), so no tz database needed.
WIB = timezone(timedelta(hours=7), "WIB")
WIB_LABEL = "WIB (UTC+7)"
CONF_TEXT = {"high": "High", "nominal": "Medium", "low": "Low", "unknown": "Unknown"}

# Colours shared by the map and the page legend.
DOT_COLORS = {"high": "#ff3b30", "nominal": "#ff9f0a", "low": "#9aa4b2", "unknown": "#9aa4b2"}
PRIORITY_COLOR = "#ff453a"

# "Why it matters" cards: general, well-established points; each links to an official source.
WHY_CARDS = [
    ("Causes",
     "Most fires in Riau are started by people, often to clear land. Peatland that has been drained "
     "dries out in the dry season and burns easily, sometimes smouldering underground for weeks. "
     "Dry El Niño years make fires more likely.",
     "Global Forest Watch: fires", "https://www.globalforestwatch.org/topics/fires/"),
    ("Impacts",
     "Smoke from peat fires causes haze that harms breathing and health, sometimes far across borders. "
     "It closes schools, disrupts flights, and releases large amounts of carbon stored in the peat.",
     "WHO: wildfires and health", "https://www.who.int/health-topics/wildfires"),
    ("Prevention",
     "Widely recommended measures include keeping peatland wet, not using fire to clear land, "
     "and spotting fires early so they can be put out while they are still small.",
     "FAO: fire management", "https://www.fao.org/forestry/firemanagement/en/"),
]
FIRMS_FAQ = "https://www.earthdata.nasa.gov/data/tools/firms/faq"

# Seasonal context. Riau's usual fire periods are a dry spell around February-March and the main dry
# season from June to October (Mongabay, Mar 2024). November-January falls in the rainy season
# (BMKG Pekanbaru, via InfoPublik, Dec 2026, puts the 2026 peak in November-December).
RAINY_MONTHS = {11, 12, 1}
SEASON_SOURCES = [
    ("Riau's fire seasons (Mongabay)",
     "https://news.mongabay.com/2024/03/sumatra-firefighters-on-alert-as-burning-heralds-start-of-riau-dry-season/"),
    ("BMKG rainy-season outlook (in Indonesian)",
     "https://infopublik.id/kategori/nusantara/990527/riau-mulai-beralih-ke-musim-hujan-bmkg-ingatkan-curah-hujan-tinggi"),
]


# ---------------------------------------------------------------- fetch
def fetch_firms(map_key: str, days: int) -> pd.DataFrame:
    """Download hotspots from every VIIRS source and stack them.

    Stops with an error if FIRMS rejects a request (bad key, bad day range, outage),
    so a failed run never publishes an empty "0 hotspots" report. Error messages
    never include the request URL, because it contains the MAP_KEY.
    """
    bbox = ",".join(str(v) for v in RIAU_BBOX)
    frames = []
    for source in SOURCES:
        url = FIRMS_URL.format(key=map_key, source=source, bbox=bbox, days=days)
        try:
            resp = requests.get(url, timeout=60)
        except requests.RequestException as exc:
            raise SystemExit(f"Could not reach NASA FIRMS for {source}: {type(exc).__name__}") from None
        text = resp.text.strip()
        if resp.status_code != 200 or not text or text.lower().startswith(("invalid", "error")):
            raise SystemExit(f"NASA FIRMS rejected {source} (HTTP {resp.status_code}): {text[:200]}")
        df = pd.read_csv(io.StringIO(text))
        df["source"] = source
        frames.append(df)
        print(f"[ok] {source}: {len(df)} rows")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- clean
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep useful columns, normalise confidence, drop duplicates."""
    if df.empty:
        out = pd.DataFrame(columns=KEEP_COLUMNS + ["confidence_label"])
        out["detected_at"] = pd.Series(dtype="datetime64[ns, UTC]")
        return out
    df = df.copy()
    if "source" not in df:
        df["source"] = "UNKNOWN"
    df = df[[c for c in KEEP_COLUMNS if c in df.columns]]

    # VIIRS uses l/n/h, MODIS uses 0-100. Map both to one label.
    def label(v) -> str:
        s = str(v).strip().lower()
        if s in {"h", "high"}:
            return "high"
        if s in {"n", "nominal"}:
            return "nominal"
        if s in {"l", "low"}:
            return "low"
        try:
            n = float(s)
        except ValueError:
            return "unknown"
        return "high" if n >= 80 else "nominal" if n >= 30 else "low"

    df["confidence_label"] = df["confidence"].map(label)
    t = df["acq_time"].astype(int).astype(str).str.zfill(4)
    df["detected_at"] = pd.to_datetime(df["acq_date"] + " " + t, format="%Y-%m-%d %H%M", utc=True)
    df = df.drop_duplicates(subset=["latitude", "longitude", "detected_at", "source"])
    return df.sort_values("detected_at").reset_index(drop=True)


# ---------------------------------------------------------------- clip
def load_boundary() -> dict:
    return json.loads(BOUNDARY_GEOJSON.read_text(encoding="utf-8"))


def _polygons(boundary: dict) -> list[list[np.ndarray]]:
    """Every polygon of the boundary as a list of rings (outer ring first, then holes)."""
    polys = []
    for ft in boundary["features"]:
        g = ft["geometry"]
        coords = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        polys += [[np.asarray(ring, dtype=float) for ring in poly] for poly in coords]
    return polys


def inside_boundary(lon: np.ndarray, lat: np.ndarray, boundary: dict) -> np.ndarray:
    """Vectorised even-odd ray casting; a point is inside if it is inside any polygon (holes excluded)."""
    result = np.zeros(len(lon), dtype=bool)
    for rings in _polygons(boundary):
        outer = rings[0]
        cand = ((lon >= outer[:, 0].min()) & (lon <= outer[:, 0].max())
                & (lat >= outer[:, 1].min()) & (lat <= outer[:, 1].max()) & ~result)
        idx = np.flatnonzero(cand)
        for chunk in np.array_split(idx, max(1, len(idx) // 2000 + 1)):
            if not len(chunk):
                continue
            x, y = lon[chunk][:, None], lat[chunk][:, None]
            crossings = np.zeros(len(chunk), dtype=int)
            for ring in rings:
                xi, yi = ring[:, 0], ring[:, 1]
                xj, yj = np.roll(xi, 1), np.roll(yi, 1)
                straddles = (yi > y) != (yj > y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
                crossings += (straddles & (x < x_cross)).sum(axis=1)
            result[chunk] |= crossings % 2 == 1
    return result


def clip_to_riau(df: pd.DataFrame, boundary: dict) -> pd.DataFrame:
    """Keep only hotspots inside the Riau province boundary."""
    if df.empty:
        return df
    keep = inside_boundary(df["longitude"].to_numpy(float), df["latitude"].to_numpy(float), boundary)
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------- history
def update_history(new: pd.DataFrame, boundary: dict | None) -> pd.DataFrame:
    """Append today's pull to the running history without duplicates (re-clipping older rows if clipping is on)."""
    if HISTORY_CSV.exists():
        old = pd.read_csv(HISTORY_CSV, parse_dates=["detected_at"])
        old["detected_at"] = pd.to_datetime(old["detected_at"], utc=True)
        if boundary is not None:
            old = clip_to_riau(old, boundary)
        all_rows = pd.concat([old, new], ignore_index=True) if not new.empty else old
    else:
        all_rows = new
    all_rows = all_rows.drop_duplicates(subset=["latitude", "longitude", "detected_at", "source"])
    all_rows = all_rows.sort_values("detected_at").reset_index(drop=True)
    DATA_DIR.mkdir(exist_ok=True)
    all_rows.to_csv(HISTORY_CSV, index=False)
    return all_rows


# ---------------------------------------------------------------- analyse
def wib_dates(df: pd.DataFrame) -> pd.Series:
    return df["detected_at"].dt.tz_convert(WIB).dt.date


def grid_cells(df: pd.DataFrame) -> pd.DataFrame:
    """All ~11 km grid cells with at least one hotspot, busiest first (ties: high-confidence, then intensity)."""
    if df.empty:
        return pd.DataFrame(columns=CELL_COLUMNS)
    g = df.assign(cell_lat=(df["latitude"] // GRID_DEG) * GRID_DEG + GRID_DEG / 2,
                  cell_lon=(df["longitude"] // GRID_DEG) * GRID_DEG + GRID_DEG / 2)
    cells = (g.groupby(["cell_lat", "cell_lon"])
               .agg(hotspots=("latitude", "size"),
                    high_conf=("confidence_label", lambda s: int((s == "high").sum())),
                    max_frp=("frp", "max"),
                    last_seen=("detected_at", "max"))
               .reset_index())
    cells["cell_lat"] = cells["cell_lat"].round(2)
    cells["cell_lon"] = cells["cell_lon"].round(2)
    return cells.sort_values(["hotspots", "high_conf", "max_frp"], ascending=False).reset_index(drop=True)


def period_stats(df: pd.DataFrame) -> dict:
    """Headline numbers: total, the confidence breakdown, and how many ~11 km areas had any hotspot."""
    conf = df["confidence_label"]
    return {"total": len(df),
            "high": int((conf == "high").sum()),
            "nominal": int((conf == "nominal").sum()),
            "low": int(conf.isin(["low", "unknown"]).sum()),
            "areas": len(grid_cells(df))}


def daily_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date_wib", "total", "high", "nominal", "low"])
    daily = (df.assign(date_wib=wib_dates(df)).groupby(["date_wib", "confidence_label"]).size()
               .unstack(fill_value=0).reset_index())
    for col in ["high", "nominal", "low"]:
        if col not in daily:
            daily[col] = 0
    daily["total"] = daily[["high", "nominal", "low"]].sum(axis=1)
    return daily[["date_wib", "total", "high", "nominal", "low"]].sort_values("date_wib")


# ---------------------------------------------------------------- text helpers
def gmaps_url(lat: float, lon: float) -> str:
    return f"https://www.google.com/maps/search/?api=1&query={lat:.5f},{lon:.5f}"


def plain_coord(lat: float, lon: float) -> str:
    return f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}, {abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def headline(total: int, days: int, busiest: pd.Series | None) -> str:
    # AREA says "the Riau region (bounding box)" unless hotspots are clipped to the province boundary.
    if not total or busiest is None:
        return f"No fire hotspots detected in {AREA} in the last {days} days"
    where = plain_coord(busiest.cell_lat, busiest.cell_lon)
    if total == 1:
        return f'<span class="fire">1</span> fire hotspot detected in {AREA} in the last {days} days, near {where}'
    lead = f'<span class="fire">{total}</span> fire hotspots detected in {AREA} in the last {days} days, '
    if busiest.hotspots < 3:  # no real cluster to point at
        return lead + f"scattered across {SPREAD}"
    return lead + f"most clustered near {where}"


def delta_text(cur: int, prev: int | None, days: int) -> str:
    if prev is None:
        return "No earlier period to compare yet"
    if prev == 0:
        return f"Same as previous {days} days" if cur == 0 else f"Up from 0 in previous {days} days"
    pct = round((cur - prev) / prev * 100)
    if pct == 0:
        return f"About the same as previous {days} days ({prev})"
    return f"{'▲' if pct > 0 else '▼'} {abs(pct)}% vs previous {days} days ({prev})"


def season_note(as_of: date, stats: dict) -> str:
    """One short line of seasonal context under the headline, only in rainy-season months."""
    if as_of.month not in RAINY_MONTHS:
        return ""
    weak = (", and all of this period's detections are medium or low confidence"
            if stats["total"] and stats["high"] == 0 else "")
    links = " · ".join(f'<a href="{url}" target="_blank" rel="noopener">{label} ↗</a>' for label, url in SEASON_SOURCES)
    return (f'<p class="dek">{as_of:%B} is Riau\'s rainy season, outside its usual fire periods, so hotspot '
            f"detections are typically low{weak}. Learn more: {links}</p>")


def meaning(stats: dict, cells: pd.DataFrame, prev: dict | None,
            counts: list[tuple[date, int]], days: int) -> list[str]:
    """2–3 plain sentences: concentration, confidence share, trend. No claims about causes."""
    total, high = stats["total"], stats["high"]
    if not total:
        return [f"Satellites did not detect any hotspots in {AREA} in this period. "
                "That can mean a quiet spell, but thick cloud can also hide fires from the satellite."]
    out = []
    n_areas = len(cells)
    if total < 10:
        out.append(f"With only {plural(total, 'hotspot')}, there is no clear pattern yet.")
    elif n_areas <= 3:
        out.append(f"All hotspots fall within just {plural(n_areas, 'area')} about 11 km across, "
                   "so activity is concentrated in very few places.")
    else:
        share = round(cells.nlargest(3, "hotspots")["hotspots"].sum() / total * 100)
        tail = ("so activity is concentrated in a few places" if share >= 50 else
                "so activity is partly clustered" if share >= 25 else
                "so activity is spread across many places")
        out.append(f"Of the {n_areas} areas (each about 11 km across) with at least one hotspot, "
                   f"the 3 busiest hold {share}% of all detections, {tail}.")
    if high == 0:
        out.append("None of the hotspots were high-confidence detections: all are weaker heat signals "
                   "that need more checking on the ground.")
    elif high == total:
        out.append("All hotspots were high-confidence, meaning the satellite saw a strong, clear heat signal.")
    else:
        out.append(f"{round(high / total * 100)}% of hotspots were high-confidence, meaning the satellite saw a "
                   "strong, clear heat signal; the rest are weaker signals that need more checking on the ground.")
    if prev is not None:
        p = prev["total"]
        if p == 0:
            out.append(f"There were no hotspots in the previous {days} days, so activity has picked up.")
        else:
            pct = round((total - p) / p * 100)
            if abs(pct) < 10:
                out.append(f"That is about the same as the previous {days} days ({p}).")
            else:
                out.append(f"That is {abs(pct)}% {'more' if pct > 0 else 'fewer'} than the previous {days} days "
                           f"({p}), so activity is {'rising' if pct > 0 else 'falling'}.")
    elif days >= 2:
        half = days // 2
        first = sum(c for _, c in counts[:half])
        last = sum(c for _, c in counts[-half:])
        trend = ("Daily counts were higher in the second half of the period than in the first" if last > first * 1.2
                 else "Daily counts were lower in the second half of the period than in the first" if last < first * 0.8
                 else "Daily counts were fairly steady across the period")
        out.append(f"{trend}; cloud cover also affects daily counts, so short-term changes should be read with care.")
    return out


# ---------------------------------------------------------------- HTML pieces
def sparkline(counts: list[tuple[date, int]]) -> str:
    w, h, gap = 168, 40, 4
    n = len(counts)
    bw = (w - gap * (n - 1)) / n
    top = max((c for _, c in counts), default=0) or 1
    bars = []
    for i, (day, c) in enumerate(counts):
        bh = max(2.0, c / top * (h - 2))
        bars.append(f'<rect class="{"" if c else "zero"}" x="{i * (bw + gap):.1f}" y="{h - bh:.1f}" '
                    f'width="{bw:.1f}" height="{bh:.1f}" rx="2"><title>{day:%d %b}: {c}</title></rect>')
    label = ", ".join(f"{d:%d %b} {c}" for d, c in counts)
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="Hotspots per day: {label}">{"".join(bars)}</svg>'
            f'<div class="spark-cap">{counts[0][0]:%d %b} – {counts[-1][0]:%d %b}, per day</div>')


def priority_table(cells: pd.DataFrame) -> str:
    if cells.empty:
        return "<p class='muted'>No hotspots, so no areas to check.</p>"
    rows = "".join(
        f"<tr><td class='n'>{i}</td><td class='n'>{r.cell_lat:.2f}, {r.cell_lon:.2f}</td>"
        f"<td class='n'>{r.hotspots}</td><td class='n'>{r.high_conf}</td><td class='n'>{r.max_frp:.1f}</td>"
        f'<td><a class="btn" href="{gmaps_url(r.cell_lat, r.cell_lon)}" target="_blank" rel="noopener">'
        "Google Maps ↗</a></td></tr>"
        for i, r in enumerate(cells.itertuples(), start=1)
    )
    return ("<div class='table-wrap'><table><thead><tr><th>#</th><th>Centre coordinates</th><th>Hotspots</th>"
            "<th>High confidence</th><th>Max fire intensity (MW)</th><th></th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


# ---------------------------------------------------------------- map
def build_map(df: pd.DataFrame, cells: pd.DataFrame, gibs_date: str, boundary: dict | None) -> folium.Map:
    # No scroll-wheel zoom: on a tall map it traps page scrolling. +/- buttons and pinch still zoom.
    m = folium.Map(location=MAP_CENTER, zoom_start=7, tiles=None, control_scale=True, scrollWheelZoom=False)
    # Base layers: only the first is shown at load; switch with the layer control (top right).
    # Esri goes first because OpenStreetMap tiles refuse requests from file:// (HTTP 403).
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community",
        name="Satellite imagery (Esri)",
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street map (OpenStreetMap)", show=False).add_to(m)
    folium.TileLayer(
        tiles="https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg",
        attr='<a href="https://s2maps.eu">Sentinel-2 cloudless</a> by EOX IT Services GmbH '
             "(contains modified Copernicus Sentinel data 2023)",
        name="Cloud-free satellite mosaic (Sentinel-2, 2023)", max_zoom=15, show=False,
    ).add_to(m)
    # NASA GIBS daily true-colour imagery for the most recent detection date (smoke is often visible).
    folium.TileLayer(
        tiles=("https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_SNPP_CorrectedReflectance_TrueColor/"
               f"default/{gibs_date}/GoogleMapsCompatible_Level9/{{z}}/{{y}}/{{x}}.jpg"),
        attr="Imagery: NASA EOSDIS GIBS / Worldview",
        name=f"NASA daily satellite image ({gibs_date})",
        max_zoom=9, max_native_zoom=9, show=False,
    ).add_to(m)
    outline = {"color": "#e8ecf3", "weight": 1.5, "dashArray": "5 4", "fill": False}
    if boundary is not None:
        folium.GeoJson(boundary, name=OUTLINE_LABEL, style_function=lambda _: outline,
                       attr="Boundary: geoBoundaries (OpenStreetMap, ODbL)").add_to(m)
    else:
        w, s, e, n = RIAU_BBOX
        rect = folium.FeatureGroup(name=OUTLINE_LABEL).add_to(m)
        folium.Rectangle([(s, w), (n, e)], color=outline["color"], weight=outline["weight"],
                         dash_array=outline["dashArray"], fill=False, tooltip=OUTLINE_LABEL).add_to(rect)
    if not df.empty:
        HeatMap(df[["latitude", "longitude"]].values.tolist(), radius=10, blur=12,
                name="Hotspot density").add_to(m)
        cluster = MarkerCluster(name="Hotspots").add_to(m)
        for r in df.itertuples():
            wib = r.detected_at.tz_convert(WIB)
            conf = CONF_TEXT[r.confidence_label]
            popup = (
                "<div style='font:13px system-ui,sans-serif;line-height:1.5'>"
                "<b>Hotspot</b><br>"
                f"Location: {r.latitude:.5f}, {r.longitude:.5f}<br>"
                f"Detected: {wib:%d %b %Y, %H:%M} {WIB_LABEL}<br>"
                f"Confidence: {conf}<br>"
                f"Fire intensity (MW): {r.frp:.1f}<br>"
                f'<a href="{gmaps_url(r.latitude, r.longitude)}" target="_blank" rel="noopener">Open in Google Maps</a>'
                "</div>"
            )
            color = DOT_COLORS[r.confidence_label]
            folium.CircleMarker(
                (r.latitude, r.longitude), radius=4, color=color, fill=True, fill_color=color,
                fill_opacity=0.85, weight=1,
                tooltip=f"{wib:%d %b %H:%M} WIB · {conf} confidence",
                popup=folium.Popup(popup, max_width=280),
            ).add_to(cluster)
        half = GRID_DEG / 2
        for i, r in enumerate(cells.itertuples(), start=1):
            folium.Rectangle(
                [(r.cell_lat - half, r.cell_lon - half), (r.cell_lat + half, r.cell_lon + half)],
                color=PRIORITY_COLOR, weight=2, fill=False,
                tooltip=f"Area #{i}: {plural(r.hotspots, 'hotspot')} ({r.high_conf} high confidence)",
            ).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)  # collapsed so it doesn't cover the hotspots
    return m


# ---------------------------------------------------------------- page
CSS = """
:root{--bg:#0a0f1a;--panel:#111a2b;--line:#1f2b40;--text:#e8ecf3;--muted:#97a3b8;--fire:#ff5a36}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font-family:'Figtree',system-ui,-apple-system,sans-serif;
 line-height:1.6;-webkit-font-smoothing:antialiased}
a{color:var(--text)}
.wrap{max-width:1080px;margin:0 auto;padding:0 24px}
.fire{color:var(--fire)}
.muted{color:var(--muted)}
header{padding:64px 0 36px}
.eyebrow{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.eyebrow b{color:var(--text);font-weight:600}
h1{font-size:clamp(28px,4.6vw,50px);line-height:1.12;font-weight:800;letter-spacing:-.02em;margin:14px 0 0;max-width:22ch}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:0 0 48px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:22px 24px}
.kpi .label{color:var(--muted);font-size:14px}
.kpi .num{font-size:clamp(42px,6vw,60px);font-weight:800;color:var(--fire);line-height:1.05;margin:6px 0 8px;
 font-variant-numeric:tabular-nums}
.kpi .delta{font-size:13px;color:var(--muted)}
.spark{display:block;margin-top:14px;max-width:100%;height:auto}
.spark rect{fill:#51627f}.spark rect.zero{fill:#26324a}
.spark-cap{font-size:12px;color:var(--muted);margin-top:4px}
.dek{font-size:clamp(16px,1.7vw,18px);color:var(--muted);max-width:64ch;margin:18px 0 0}
.stack{display:flex;height:12px;border-radius:6px;overflow:hidden;background:#26324a;margin:16px 0 12px}
.conf{list-style:none;padding:0;margin:0}
.conf li{display:flex;align-items:center;gap:10px;padding:3px 0;font-size:15px}
.conf li b{margin-left:auto;font-size:24px;font-weight:800;font-variant-numeric:tabular-nums}
.conf .dot{display:inline-block}
.bline{width:22px;border-top:2px dashed #e8ecf3}
section{margin:0 0 64px}
h2{font-size:clamp(22px,2.6vw,28px);font-weight:800;letter-spacing:-.01em;margin:0 0 18px}
.legend{display:flex;flex-wrap:wrap;gap:8px 22px;font-size:14px;color:var(--muted);margin:0 0 12px}
.legend span{display:inline-flex;align-items:center;gap:8px}
.legend i{display:inline-block}
.dot{width:11px;height:11px;border-radius:50%}
.box{width:14px;height:14px;border:2px solid __PRIORITY__}
.heat{width:30px;height:10px;border-radius:5px;background:linear-gradient(90deg,#00f,#0f0,#ff0,#f00)}
iframe.map{display:block;width:100%;height:70vh;min-height:380px;border:1px solid var(--line);border-radius:16px;background:#05080f}
.map-note{font-size:13px;color:var(--muted);margin:10px 0 0}
.lead p{font-size:clamp(17px,1.8vw,19px);max-width:62ch;margin:0 0 14px}
.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:16px}
table{border-collapse:collapse;width:100%;font-size:15px}
th{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600;text-align:left;
 padding:12px 16px;background:var(--panel);border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:12px 16px;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:0}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.btn{display:inline-block;padding:6px 14px;border:1px solid #33425e;border-radius:999px;text-decoration:none;
 font-size:13px;font-weight:600;white-space:nowrap}
.btn:hover{border-color:var(--muted);background:#16223a}
.note{font-size:14px;color:var(--muted);margin:12px 0 0;max-width:70ch}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:24px;display:flex;flex-direction:column}
.card h3{font-size:18px;margin:0 0 8px}
.card p{color:var(--muted);margin:0 0 18px;flex:1}
.card a{font-weight:600;font-size:14px}
.pipe{list-style:none;padding:0;margin:0;display:flex;gap:32px}
.pipe li{flex:1;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:18px 20px;position:relative}
.pipe li:not(:last-child)::after{content:"→";position:absolute;right:-25px;top:50%;transform:translateY(-50%);
 color:var(--muted);font-size:20px}
.pipe b{display:block;font-size:16px}
.pipe span{color:var(--muted);font-size:14px}
footer{border-top:1px solid var(--line);padding:36px 0 64px;color:var(--muted);font-size:14px}
footer .cols{display:grid;grid-template-columns:repeat(3,1fr);gap:28px}
footer h3{color:var(--text);font-size:15px;margin:0 0 6px}
footer p{margin:0 0 10px}
@media (max-width:860px){
 .pipe{flex-direction:column}
 .pipe li:not(:last-child)::after{content:"↓";right:auto;left:50%;top:auto;bottom:-29px;transform:translateX(-50%)}
}
@media (max-width:600px){
 .wrap{padding:0 16px}
 header{padding:36px 0 24px}
 .kpis,.cards,footer .cols{grid-template-columns:1fr}
 iframe.map{height:65vh}
 td,th{padding:10px 12px}
}
""".replace("__PRIORITY__", PRIORITY_COLOR)


def kpi(label: str, value: int, delta: str, extra: str = "") -> str:
    return (f'<div class="kpi"><div class="label">{label}</div><div class="num">{value}</div>'
            f'<div class="delta">{delta}</div>{extra}</div>')


def confidence_card(stats: dict) -> str:
    """One card with the High / Medium / Low breakdown, so a zero never stands alone as a big number."""
    total = stats["total"] or 1
    levels = (("high", "High"), ("nominal", "Medium"), ("low", "Low"))
    bar = "".join(f'<span style="width:{stats[k] / total * 100:.1f}%;background:{DOT_COLORS[k]}"></span>'
                  for k, _ in levels if stats[k])
    rows = "".join(f'<li><i class="dot" style="background:{DOT_COLORS[k]}"></i>{name}<b>{stats[k]}</b></li>'
                   for k, name in levels)
    return (f'<div class="kpi"><div class="label">By detection confidence</div>'
            f'<div class="stack" role="img" aria-label="High {stats["high"]}, medium {stats["nominal"]}, '
            f'low {stats["low"]}">{bar}</div><ul class="conf">{rows}</ul>'
            '<div class="delta">Medium and low are weaker signals that need more checking.</div></div>')


def write_report(latest: pd.DataFrame, history: pd.DataFrame, as_of: date, days: int,
                 boundary: dict | None) -> None:
    # Current period = the last `days` WIB calendar days up to as_of.
    start = as_of - timedelta(days=days - 1)
    d = wib_dates(latest)
    cur = latest[(d >= start) & (d <= as_of)].reset_index(drop=True)
    cd = wib_dates(cur)
    counts = [(start + timedelta(days=i), int((cd == start + timedelta(days=i)).sum())) for i in range(days)]

    # Previous period comes from the running history, only if history reaches back that far.
    prev_start, prev_end = start - timedelta(days=days), start - timedelta(days=1)
    prev = None
    if not history.empty:
        hd = wib_dates(history)
        if hd.min() <= prev_start:
            prev = period_stats(history[(hd >= prev_start) & (hd <= prev_end)])

    stats = period_stats(cur)
    cells = grid_cells(cur)
    top10 = cells.head(10)
    busiest = cells.iloc[0] if not cells.empty else None
    gibs_date = cur["acq_date"].max() if not cur.empty else as_of.isoformat()

    DOCS_DIR.mkdir(exist_ok=True)
    build_map(cur, top10, gibs_date, boundary).save(DOCS_DIR / "map.html")
    daily_summary(cur).to_csv(DOCS_DIR / "daily_summary.csv", index=False)
    top10.to_csv(DOCS_DIR / "priority_cells.csv", index=False)
    cur.to_csv(DOCS_DIR / "hotspots_latest.csv", index=False)

    updated = datetime.now(WIB).strftime("%d %b %Y, %H:%M")
    get = (lambda k: prev[k]) if prev else (lambda k: None)
    kpis = (kpi(f"Hotspots, last {days} days", stats["total"], delta_text(stats["total"], get("total"), days),
                sparkline(counts))
            + confidence_card(stats)
            + kpi("Areas with hotspots (~11 km)", stats["areas"], delta_text(stats["areas"], get("areas"), days),
                  (f'<div class="delta">{"The 10 busiest are" if stats["areas"] > 10 else "All are"} '
                   "listed below.</div>") if stats["areas"] else ""))
    lead = "".join(f"<p>{s}</p>" for s in meaning(stats, cells, prev, counts, days))
    cards = "".join(
        f'<div class="card"><h3>{t}</h3><p>{body}</p>'
        f'<a href="{url}" target="_blank" rel="noopener">Learn more: {src} ↗</a></div>'
        for t, body, src, url in WHY_CARDS
    )
    plain_headline = headline(stats["total"], days, busiest).replace('<span class="fire">', "").replace("</span>", "")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<meta name="description" content="{plain_headline}. Daily satellite fire-hotspot report for Riau, Indonesia.">
<title>Riau Hotspot Monitor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;800&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<div class="wrap">

<header>
 <div class="eyebrow"><b>Riau Hotspot Monitor</b> · Updated {updated} {WIB_LABEL}</div>
 <h1>{headline(stats["total"], days, busiest)}</h1>
 {season_note(as_of, stats)}
</header>

<div class="kpis">{kpis}</div>

<section aria-label="Map">
 <div class="legend">
  <span><i class="dot" style="background:{DOT_COLORS['high']}"></i>High confidence</span>
  <span><i class="dot" style="background:{DOT_COLORS['nominal']}"></i>Medium</span>
  <span><i class="dot" style="background:{DOT_COLORS['low']}"></i>Low</span>
  <span><i class="box"></i>Busiest areas (~11 km)</span>
  <span><i class="heat"></i>Hotspot density</span>
  <span><i class="bline"></i>{OUTLINE_LABEL}</span>
 </div>
 <iframe class="map" src="map.html" title="Map of fire hotspots in Riau"></iframe>
 <p class="map-note">Click a dot for details. Numbers on circles are groups of hotspots; zoom in to see each one.
 Change the background or hide layers with the layers button in the top-right corner of the map.</p>
</section>

<section class="lead">
 <h2>What this means</h2>
 {lead}
</section>

<section>
 <h2>Where to look first</h2>
 {priority_table(top10)}
 <p class="note">The 10 areas with the most hotspots (ties broken by high-confidence detections). Each area is about 11 km across and the
 coordinates are its centre. Fire intensity is the heat a fire gives off, in megawatts (MW): higher means a
 bigger or hotter fire.</p>
</section>

<section>
 <h2>Why it matters</h2>
 <div class="cards">{cards}</div>
</section>

<section>
 <h2>How this works</h2>
 <ol class="pipe">
  <li><b>NASA FIRMS</b><span>Satellites detect heat from fires (VIIRS sensors, 375 m detail)</span></li>
  <li><b>Python</b><span>Cleans the data and finds clusters of hotspots</span></li>
  <li><b>GitHub Actions</b><span>Runs automatically every day at 08:00 WIB</span></li>
  <li><b>This page</b><span>Rebuilt and published on GitHub Pages</span></li>
 </ol>
</section>

</div>
<footer><div class="wrap cols">
 <div>
  <h3>What is a hotspot?</h3>
  <p>A spot about 375 m across that a satellite recorded as unusually hot as it passed overhead, around
  1–2 pm and 1–2 am local time. It usually marks an active fire, but it can also be another heat source,
  such as an industrial gas flare. <a href="{FIRMS_FAQ}" target="_blank" rel="noopener">NASA FIRMS FAQ ↗</a></p>
 </div>
 <div>
  <h3>Limitations</h3>
  <p>Thick cloud or smoke can hide fires, and small or short fires can be missed. {AREA_LIMIT}
  Always check on the ground before acting.</p>
  <p>Download: <a href="hotspots_latest.csv">hotspots</a> · <a href="daily_summary.csv">daily summary</a> ·
  <a href="priority_cells.csv">busiest areas</a></p>
 </div>
 <div>
  <h3>Data &amp; credits</h3>
  <p>Hotspots: NASA FIRMS / LANCE (VIIRS). We acknowledge the use of data and imagery from LANCE FIRMS operated
  by NASA's Earth Science Data and Information System (ESDIS) with funding provided by NASA Headquarters.</p>
  <p>Map imagery: Esri; © OpenStreetMap contributors; Sentinel-2 cloudless by EOX (contains modified Copernicus
  Sentinel data 2023); NASA EOSDIS GIBS.</p>
  {BOUNDARY_CREDIT}
  <p><a href="{REPO_URL}" target="_blank" rel="noopener">Source code on GitHub ↗</a></p>
 </div>
</div></footer>
</body></html>"""
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description="Riau Hotspot Monitor")
    p.add_argument("--days", type=int, default=int(os.getenv("DAYS", "5")),
                   help="Number of days to look back (1-5, the FIRMS area API limit)")
    p.add_argument("--input", help="Local CSV for an offline test run")
    args = p.parse_args()
    days = max(1, min(args.days, MAX_DAYS))

    if args.input:
        raw = pd.read_csv(args.input)
    else:
        key = os.getenv("FIRMS_MAP_KEY")
        if not key:
            raise SystemExit("Set FIRMS_MAP_KEY first (see README).")
        raw = fetch_firms(key, days)

    latest = clean(raw)
    boundary = None
    if CLIP_TO_PROVINCE:
        boundary = load_boundary()
        n_box = len(latest)
        latest = clip_to_riau(latest, boundary)
        print(f"Inside Riau province boundary: {len(latest)} of {n_box} hotspots in the download box")
    history = update_history(latest, boundary)
    # Live runs end the period today (WIB); offline test files end at their last detection.
    as_of = wib_dates(latest).max() if args.input and not latest.empty else datetime.now(WIB).date()
    write_report(latest, history, as_of, days, boundary)
    print(f"Done: {len(latest)} hotspots, report at {DOCS_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
