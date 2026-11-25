"""Shooting location customization: manual selection, opt-in IP lookup, and EXIF GPS parsing."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

REGIONS: list[str] = [
    '未指定',
    '中国大陆',
    '中国香港',
    '中国澳门',
    '中国台湾',
    '东亚（日韩等）',
    '东南亚',
    '南亚',
    '欧洲',
    '非洲',
    '北美洲',
    '南美洲',
    '大洋洲',
    '南极洲',
    '其他',
]

# Quick region presets for common China / East Asia / global birding hotspots
REGION_TO_REALM: dict[str, str] = {
    '中国大陆': 'east_asia',
    '中国香港': 'east_asia',
    '中国澳门': 'east_asia',
    '中国台湾': 'east_asia',
    '东亚（日韩等）': 'east_asia',
    '东亚': 'east_asia',
    '东南亚': 'southeast_asia',
    '南亚': 'south_asia',
    '欧洲': 'europe',
    '非洲': 'africa',
    '北美洲': 'north_america',
    '南美洲': 'south_america',
    '大洋洲': 'oceania',
    '南极洲': 'antarctica',
}

# Mapping to official eBird API 2.0 country/region codes
REGION_TO_EBIRD_CODE: dict[str, str] = {
    '中国大陆': 'CN',
    '中国香港': 'HK',
    '中国澳门': 'MO',
    '中国台湾': 'TW',
    '北美洲': 'US',
    '大洋洲': 'AU',
}

# Mapping to Dongniao BirdID v2 `area` country/region codes
REGION_TO_DONGNIAO_AREA: dict[str, str] = {
    '中国大陆': 'CN',
    '中国香港': 'HK',
    '中国澳门': 'MO',
    '中国台湾': 'TW',
    '东亚（日韩等）': 'WORLD',
    '东南亚': 'WORLD',
    '南亚': 'WORLD',
    '欧洲': 'WORLD',
    '非洲': 'WORLD',
    '北美洲': 'US',
    '南美洲': 'WORLD',
    '大洋洲': 'AU',
}

_COUNTRY_CODE_TO_REGION: dict[str, str] = {
    'CN': '中国大陆',
    'HK': '中国香港',
    'MO': '中国澳门',
    'TW': '中国台湾',
    'JP': '东亚（日韩等）',
    'KR': '东亚（日韩等）',
    'MN': '东亚（日韩等）',
    'SG': '东南亚',
    'MY': '东南亚',
    'TH': '东南亚',
    'VN': '东南亚',
    'ID': '东南亚',
    'PH': '东南亚',
    'MM': '东南亚',
    'KH': '东南亚',
    'LA': '东南亚',
    'IN': '南亚',
    'NP': '南亚',
    'LK': '南亚',
    'PK': '南亚',
    'BD': '南亚',
    'US': '北美洲',
    'CA': '北美洲',
    'MX': '北美洲',
    'BR': '南美洲',
    'AR': '南美洲',
    'CL': '南美洲',
    'CO': '南美洲',
    'PE': '南美洲',
    'EC': '南美洲',
    'AU': '大洋洲',
    'NZ': '大洋洲',
    'GB': '欧洲',
    'DE': '欧洲',
    'FR': '欧洲',
    'IT': '欧洲',
    'ES': '欧洲',
    'NL': '欧洲',
    'SE': '欧洲',
    'NO': '欧洲',
    'FI': '欧洲',
    'CH': '欧洲',
    'AT': '欧洲',
    'PL': '欧洲',
    'ZA': '非洲',
    'KE': '非洲',
    'TZ': '非洲',
    'EG': '非洲',
    'MA': '非洲',
    'NA': '非洲',
    'BW': '非洲',
}


def empty_location() -> dict[str, Any]:
    return {
        'region': '未指定',
        'place': '',
        'lat': None,
        'lon': None,
        'country_code': '',
        'source': '手动',
    }


def normalize_location(loc: dict[str, Any] | None) -> dict[str, Any]:
    base = empty_location()
    if isinstance(loc, dict):
        base.update({k: v for k, v in loc.items() if k in base or k in ('province', 'city')})
    if not base.get('region'):
        base['region'] = '未指定'
    return base


def format_location(loc: dict[str, Any] | None) -> str:
    loc = normalize_location(loc)
    parts = []
    if loc.get('region') and loc['region'] != '未指定':
        parts.append(str(loc['region']))
    if loc.get('place'):
        parts.append(str(loc['place']))
    text = ' '.join(parts) if parts else '未指定'
    lat, lon = loc.get('lat'), loc.get('lon')
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        text += f' ({lat:.4f}, {lon:.4f})'
    src = loc.get('source', '')
    if src and text != '未指定':
        text += f' [{src}]'
    return text


def infer_region_from_coords(lat: float, lon: float) -> str:
    """Coarse bounding-box mapping from WGS-84 coordinates to a birding region."""
    if 22.13 <= lat <= 22.58 and 113.80 <= lon <= 114.45:
        return '中国香港'
    if 22.10 <= lat <= 22.22 and 113.52 <= lon <= 113.60:
        return '中国澳门'
    if 21.85 <= lat <= 25.35 and 119.30 <= lon <= 122.05:
        return '中国台湾'
    if 18.0 <= lat <= 53.6 and 73.5 <= lon <= 135.1:
        return '中国大陆'
    if 24.0 <= lat <= 46.0 and 122.5 <= lon <= 146.5:
        return '东亚（日韩等）'
    if -11.0 <= lat <= 23.5 and 92.0 <= lon <= 141.0:
        return '东南亚'
    if 5.0 <= lat <= 37.0 and 60.5 <= lon <= 97.5:
        return '南亚'
    if 35.0 <= lat <= 71.5 and -25.0 <= lon <= 60.0:
        return '欧洲'
    if -35.5 <= lat <= 37.5 and -18.0 <= lon <= 52.0:
        return '非洲'
    if 14.0 <= lat <= 72.0 and -168.0 <= lon <= -52.0:
        return '北美洲'
    if -56.0 <= lat <= 14.0 and -82.0 <= lon <= -34.0:
        return '南美洲'
    if -48.0 <= lat <= -10.0 and 112.0 <= lon <= 180.0:
        return '大洋洲'
    if lat <= -60.0:
        return '南极洲'
    return '其他'


def location_to_realm(loc: dict[str, Any] | None) -> str:
    if not isinstance(loc, dict):
        return ''
    region = loc.get('region', '')
    if region in REGION_TO_REALM:
        return REGION_TO_REALM[region]
    lat, lon = loc.get('lat'), loc.get('lon')
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        inferred = infer_region_from_coords(float(lat), float(lon))
        return REGION_TO_REALM.get(inferred, '')
    return ''


def location_to_dongniao_area(loc: dict[str, Any] | None) -> str:
    if not isinstance(loc, dict):
        return 'WORLD'
    cc = str(loc.get('country_code', '')).upper().strip()
    if cc in ('CN', 'HK', 'MO', 'TW', 'US', 'AU', 'GB', 'JP', 'KR', 'CA'):
        return cc
    region = loc.get('region', '')
    return REGION_TO_DONGNIAO_AREA.get(region, 'WORLD')


def location_to_ebird_region(loc: dict[str, Any] | None) -> str:
    """Return an official eBird API 2.0 country/region code when resolvable, else ''."""
    if not isinstance(loc, dict):
        return ''
    cc = str(loc.get('country_code', '')).upper().strip()
    if len(cc) == 2 and cc.isalpha():
        return cc
    region = loc.get('region', '')
    return REGION_TO_EBIRD_CODE.get(region, '')


def parse_coordinates(text: str) -> tuple[float | None, float | None]:
    """Parse ``"22.5431, 114.0579"`` or ``"22.5431 114.0579"`` into ``(lat, lon)``."""
    raw = str(text or '').strip().replace('，', ',')
    if not raw:
        return None, None
    parts = [p.strip() for p in (raw.split(',') if ',' in raw else raw.split())]
    if len(parts) != 2:
        raise ValueError('经纬度格式应为 "纬度, 经度"，例如：22.5431, 114.0579')
    lat, lon = float(parts[0]), float(parts[1])
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError('纬度需在 [-90, 90]、经度需在 [-180, 180] 之间。')
    return round(lat, 6), round(lon, 6)


def _fetch_json(url: str, timeout: float = 6.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'BirdCull/2.0 (Desktop Wildlife Photo Culling)'},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def detect_location_by_ip(
    timeout: float = 6.0,
    fetcher=None,
) -> dict[str, Any]:
    """Opt-in IP geolocation using public HTTPS endpoints (no API key required).

    Returns a normalized location dictionary with ``source='IP 定位'``.
    Raises ``RuntimeError`` with a user-friendly message if offline or blocked.
    """
    fetch = fetcher or _fetch_json
    errors: list[str] = []

    endpoints = [
        'https://ipwho.is/',
        'https://ipapi.co/json/',
    ]
    for url in endpoints:
        try:
            data = fetch(url, timeout)
            if not isinstance(data, dict):
                continue
            if data.get('success') is False or data.get('error'):
                errors.append(str(data.get('message') or data.get('reason') or 'service rejected'))
                continue
            cc = str(data.get('country_code') or data.get('country') or '').upper().strip()
            region_name = str(data.get('region') or '').strip()
            city = str(data.get('city') or '').strip()
            lat = data.get('latitude')
            lon = data.get('longitude')
            lat_f = round(float(lat), 5) if lat is not None else None
            lon_f = round(float(lon), 5) if lon is not None else None

            region = _COUNTRY_CODE_TO_REGION.get(cc, '')
            if not region and lat_f is not None and lon_f is not None:
                region = infer_region_from_coords(lat_f, lon_f)
            if not region:
                region = '其他'

            place_parts = [p for p in (region_name, city) if p]
            # Deduplicate e.g. "Hong Kong Hong Kong"
            dedup_place: list[str] = []
            for p in place_parts:
                if p not in dedup_place:
                    dedup_place.append(p)
            place = ' '.join(dedup_place)
            return {
                'region': region,
                'place': place,
                'lat': lat_f,
                'lon': lon_f,
                'country_code': cc,
                'source': 'IP 定位',
            }
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, TypeError) as exc:
            errors.append(str(exc))

    raise RuntimeError(f'IP 定位失败（请检查网络连接或改为手动选择）：{"; ".join(errors[:2])}')
