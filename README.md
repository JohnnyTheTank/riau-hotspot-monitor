# Riau Hotspot Monitor

[![On GitHub's Eye View](https://img.shields.io/badge/on-GitHub's_Eye_View-39d0ff)](https://johnnythetank.github.io/githubs-eye-view/#layers=riau-fire-hotspots)

Automated daily fire-hotspot report for Riau Province, Indonesia, built on free NASA satellite data.

**Live report:** https://roslynup.github.io/riau-hotspot-monitor/

## Problem

Land and peat fires in Riau return almost every dry season. Satellite hotspot data from NASA FIRMS is free and near-real-time, but it arrives as raw CSV rows that plantation staff, cooperatives, and local officials rarely read. Checking it by hand is slow, so warnings come late.

## What this does

1. **Collects:** pulls the last 5 days of VIIRS (375 m) hotspots in a bounding box around Riau (100–104° E, 1.2° S–2.9° N) from three satellites (Suomi-NPP, NOAA-20, NOAA-21). Five days is the maximum the FIRMS area API accepts. The page reports this as "the Riau region (bounding box)", because the box also covers edges of Jambi, West Sumatra, North Sumatra and Riau Islands.
2. **Clips (optional, off for now):** with `CLIP_TO_PROVINCE = True` in `src/monitor.py`, hotspots are clipped to the official Riau province boundary (`geo/riau_boundary.geojson`, from geoBoundaries) and the wording switches to "in Riau". This is already implemented and tested; it is switched off in the first release.
3. **Cleans:** standardises the confidence labels (low / nominal / high), parses detection times (shown on the page in WIB, UTC+7), and removes duplicates.
4. **Stores:** appends each run to `data/history.csv`, so a time series builds up day by day. Once it covers the previous 5 days, the page shows the change vs that period.
5. **Prioritises:** groups hotspots into ~11 km grid cells and ranks them by number of hotspots, producing a "where to look first" list with Google Maps links.
6. **Publishes:** writes a one-page data story to `docs/`, served by GitHub Pages: a headline generated from the data, key numbers (total with a daily sparkline, confidence breakdown, areas with hotspots), an interactive map with four base layers and the province outline, a plain-English interpretation, seasonal context, and downloadable CSVs.
7. **Automates:** a GitHub Actions workflow runs every day at 08:00 WIB and commits the new report.

```
NASA FIRMS API ──► monitor.py ──► clean ──► (optional: clip to Riau boundary) ──► history.csv
                                    │
                                    └─► headline, numbers, priority cells ──► docs/ (page, map, CSV) ──► GitHub Pages
          ▲
   GitHub Actions (daily cron)
```

## Tech

Python (pandas, requests, folium) · GitHub Actions (scheduled CI) · GitHub Pages · NASA FIRMS API

## Setup

1. Get a free **MAP_KEY** from NASA FIRMS (FIRMS website → "API" → "MAP_KEY").
2. Run locally (Windows PowerShell shown; on Mac/Linux use `.venv/bin/python` and `export FIRMS_MAP_KEY=...`):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   # Prompts for the key without saving it to a file or your shell history:
   $env:FIRMS_MAP_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'FIRMS MAP_KEY' -AsSecureString)).Password
   .\.venv\Scripts\python.exe src\monitor.py --days 5
   ```
   Open `docs/index.html` in a browser.
3. Offline test (no key needed): `python src/monitor.py --input tests/sample.csv`. This writes synthetic rows to `data/history.csv`, so delete `data/history.csv` and the generated files in `docs/` before a real run.
4. Automate on GitHub:
   - Repo → Settings → Secrets and variables → Actions → New repository secret: `FIRMS_MAP_KEY`
   - Repo → Settings → Pages → Source: *Deploy from a branch*, branch `main`, folder `/docs`
   - Actions tab → "Daily hotspot report" → **Run workflow** for the first run

If FIRMS rejects a request (bad key, bad day range, outage), the script stops with an error instead of publishing an empty report, so a failed day shows up red in the Actions tab.

## Limitations

- A hotspot is a thermal anomaly seen from orbit, not a confirmed land fire. It can also be an industrial flare, and thick cloud or smoke can hide real fires. **Field verification is required.**
- The area is a bounding box around Riau, not the official province border, so counts include hotspots in the edges of Jambi, West Sumatra, North Sumatra and Riau Islands. Switching on `CLIP_TO_PROVINCE` fixes this (with the geoBoundaries outline, boundary year 2017, a hotspot within a few hundred metres of the border may land on the wrong side).
- ~11 km cells are for prioritising only, not for precise location.
- Hotspot counts depend on the season and on cloud cover. In Riau's rainy season (around November to January) detections are typically low.

## Roadmap

- [ ] Switch on clipping to the official province boundary (`CLIP_TO_PROVINCE = True`)
- [ ] District (kabupaten) breakdown using ADM2 boundaries
- [ ] Overlay peatland and plantation concession maps
- [ ] Add rainfall (CHIRPS) and Sentinel-2 burn-scar (NBR) checks
- [ ] Field verification form (Indonesian) whose results feed back into the map
- [ ] A fuller education page on causes, impacts and prevention
- [ ] v2 deployed on AWS (S3 + Lambda + EventBridge) via infrastructure-as-code

## Data & attribution

- Hotspot data: NASA FIRMS / LANCE (VIIRS). We acknowledge the use of data and imagery from LANCE FIRMS operated by NASA's Earth Science Data and Information System (ESDIS) with funding provided by NASA Headquarters.
- Map imagery: Esri (World Imagery); © OpenStreetMap contributors; Sentinel-2 cloudless 2023 by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2023); NASA EOSDIS GIBS (VIIRS true colour).
- Province boundary (`geo/riau_boundary.geojson`, used only when clipping is switched on): [geoBoundaries](https://www.geoboundaries.org/) gbOpen IDN ADM1 (boundaryID IDN-ADM1-65028918), Riau feature only, derived from © OpenStreetMap contributors (via Wambacher), licensed under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Citation: Runfola, D. et al. (2020) geoBoundaries: A global database of political administrative boundaries. *PLoS ONE* 15(4): e0231866.
- Background reading linked from the page: Global Forest Watch, WHO, FAO, NASA Earthdata, Mongabay, InfoPublik (BMKG rainy-season outlook).

`tests/sample.csv` is **synthetic** test data, not real detections.
