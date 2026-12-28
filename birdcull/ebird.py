"""Optional Cornell Lab eBird API 2.0 client for local observed bird species checklists.

Note: Cornell Lab's Merlin Bird ID app does NOT offer a public Photo ID HTTP API.
However, Merlin's signature location-aware accuracy is powered by eBird's real-time
regional observation database. When the user supplies a free personal eBird API 2.0
token (https://ebird.org/api/keygen), this module fetches the recently observed
species list around the shooting coordinates or region and caches it locally so
local models (BioCLIP 2.5 / EVA-02 iNat21) can apply Merlin-style regional re-ranking.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .location import location_to_ebird_region

EBIRD_BASE_URL = 'https://api.ebird.org/v2'
CACHE_TTL_SECONDS = 7 * 24 * 3600  # Cache regional checklists for 7 days


def _default_fetch(url: str, api_key: str, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            'X-eBirdApiToken': api_key,
            'User-Agent': 'BirdCull/2.2 (Desktop Wildlife Photo Culling)',
        },
        method='GET',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def fetch_ebird_local_species(
    api_key: str,
    location: dict[str, Any] | None,
    cache_dir: str | Path | None = None,
    radius_km: int = 50,
    back_days: int = 30,
    timeout: float = 10.0,
    fetcher=None,
    obs_date=None,
) -> set[str] | None:
    """Return a set of lowercase scientific names observed in eBird for ``location`` (and optional ``obs_date``).

    When ``obs_date`` is a historic date (> 30 days ago) and a region code is available,
    queries eBird's historic observations endpoint for that date; otherwise uses recent 30-day
    observations around the shooting coordinates or region.
    Returns ``None`` cleanly when ``api_key`` is empty, location is unspecified, or
    the network request fails (caller automatically falls back to offline IOC v15.2 ranges).
    """
    from datetime import date as _date, datetime as _datetime

    token = (api_key or '').strip()
    if not token or not isinstance(location, dict):
        return None

    lat = location.get('lat')
    lon = location.get('lon')
    region_code = location_to_ebird_region(location)

    parsed_date: _date | None = None
    if isinstance(obs_date, _datetime):
        parsed_date = obs_date.date()
    elif isinstance(obs_date, _date):
        parsed_date = obs_date

    use_historic = (
        parsed_date is not None
        and bool(region_code)
        and (_date.today() - parsed_date).days > 30
    )

    if use_historic and parsed_date is not None:
        cache_key = f'hist_{region_code}_{parsed_date.year:04d}_{parsed_date.month:02d}_{parsed_date.day:02d}'
        params = urllib.parse.urlencode({'cat': 'species', 'rank': 'mrec'})
        url = (
            f'{EBIRD_BASE_URL}/data/obs/{urllib.parse.quote(region_code)}/historic/'
            f'{parsed_date.year}/{parsed_date.month}/{parsed_date.day}?{params}'
        )
    elif isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        lat_r = round(float(lat), 2)
        lon_r = round(float(lon), 2)
        cache_key = f'geo_{lat_r:.2f}_{lon_r:.2f}_r{int(radius_km)}_b{int(back_days)}'
        params = urllib.parse.urlencode({
            'lat': f'{lat_r:.2f}',
            'lng': f'{lon_r:.2f}',
            'dist': str(min(50, max(1, int(radius_km)))),
            'back': str(min(30, max(1, int(back_days)))),
            'cat': 'species',
        })
        url = f'{EBIRD_BASE_URL}/data/obs/geo/recent?{params}'
    elif region_code:
        cache_key = f'reg_{region_code}_b{int(back_days)}'
        params = urllib.parse.urlencode({
            'back': str(min(30, max(1, int(back_days)))),
            'cat': 'species',
        })
        url = f'{EBIRD_BASE_URL}/data/obs/{urllib.parse.quote(region_code)}/recent?{params}'
    else:
        return None

    cache_file: Path | None = None
    if cache_dir is not None:
        ebird_dir = Path(cache_dir) / 'ebird_cache'
        ebird_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(cache_key.encode('utf-8')).hexdigest()[:16]
        cache_file = ebird_dir / f'{cache_key}_{digest}.json'
        if cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text('utf-8'))
                if time.time() - float(cached.get('ts', 0.0)) < CACHE_TTL_SECONDS:
                    sci_list = cached.get('species', [])
                    if isinstance(sci_list, list) and sci_list:
                        return {str(s).casefold() for s in sci_list if s}
            except (OSError, ValueError, TypeError):
                pass

    fetch = fetcher or _default_fetch
    try:
        rows = fetch(url, token, timeout)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None

    if not isinstance(rows, list):
        return None

    species: set[str] = set()
    for row in rows:
        if isinstance(row, dict):
            sci = str(row.get('sciName') or '').strip()
            if sci:
                species.add(sci.casefold())

    if not species:
        return None

    if cache_file is not None:
        try:
            cache_file.write_text(
                json.dumps({'ts': time.time(), 'key': cache_key, 'species': sorted(species)}, ensure_ascii=False),
                encoding='utf-8',
            )
        except OSError:
            pass
    return species
