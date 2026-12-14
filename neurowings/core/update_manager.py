#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilities for checking, downloading, rolling back, and applying desktop updates."""

from base64 import b64encode
from functools import cmp_to_key
import hashlib
import json
import ntpath
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from urllib.request import Request, urlopen

from .constants import (
    APP_GITHUB_RELEASES_API_URL,
    APP_GITHUB_RELEASES_HTML_URL,
    APP_GITHUB_RELEASES_LIST_API_URL,
    APP_UPDATE_FEED_URL,
    APP_VERSION,
)

try:
    import certifi
except ImportError:  # pragma: no cover - fallback when certifi is unavailable
    certifi = None


USER_AGENT = "NeuroWings-Updater/1.0"

_SEMVER_LEADING_RE = re.compile(r"^[vV]?\s*(\d+(?:\.\d+){1,3})(?![0-9]|\.[0-9])(.*)$")
_SEMVER_IN_TEXT_RE = re.compile(
    r"(?:^|[^0-9A-Za-z])v?(\d+(?:\.\d+){1,3}(?:[-._]?(?:rc\.?\d*|alpha\.?\d*|beta\.?\d*|dev\.?\d*|pre\.?\d*|[ab]\d+))?)(?=$|[^0-9A-Za-z])",
    flags=re.IGNORECASE,
)
_PRERELEASE_STAGE_ORDER = {
    "dev": 0,
    "a": 1,
    "alpha": 1,
    "b": 2,
    "beta": 2,
    "pre": 3,
    "preview": 3,
    "rc": 4,
}
_PYI_ENV_KEYS_TO_STRIP = {
    "_MEIPASS2",
    "PYTHONHOME",
    "PYTHONPATH",
    "TCL_LIBRARY",
    "TK_LIBRARY",
    "QT_PLUGIN_PATH",
    "QML2_IMPORT_PATH",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
}
_MEI_PATH_SEGMENT_RE = re.compile(r"(?i)(^|[\\/])_MEI[0-9a-zA-Z_]+($|[\\/])")


class UpdateError(RuntimeError):
    """Raised when update metadata or download is invalid."""


def _check_update_cancelled(is_cancelled):
    if is_cancelled is not None and is_cancelled():
        raise UpdateError("Обновление остановлено.")


def _read_update_response(response, is_cancelled, limit=-1):
    if is_cancelled is None:
        return response.read() if limit < 0 else response.read(limit)
    read = getattr(response, "read1", response.read)
    data = bytearray()
    while limit < 0 or len(data) < limit:
        _check_update_cancelled(is_cancelled)
        chunk = read(65536 if limit < 0 else min(65536, limit - len(data)))
        if not chunk:
            break
        data.extend(chunk)
    _check_update_cancelled(is_cancelled)
    return data


def parse_semver(version: str) -> Optional[Tuple[int, ...]]:
    """Extract leading 2-4 numeric semver components (e.g. 'v2.3.0' -> (2, 3, 0)).

    Rejects date-like strings where the first component is >= 2000 (e.g. '2026-03-06' or '2026.03.06').
    """
    text = str(version or "").strip()
    if not text:
        return None
    m = _SEMVER_LEADING_RE.match(text)
    if not m:
        return None
    parts = tuple(int(part) for part in m.group(1).split("."))
    if len(parts) < 2 or len(parts) > 4:
        return None
    if parts[0] >= 2000:
        return None
    return parts


def _parse_version_components(
    version: str,
) -> Optional[Tuple[Tuple[int, ...], int, Tuple[Tuple[int, int, str], ...]]]:
    """Parse version into (core_tuple, release_flag, prerelease_tokens).

    release_flag is 1 for final releases and 0 for pre-releases (e.g. 2.0.4rc1 < 2.0.4).
    """
    text = str(version or "").strip()
    if not text:
        return None
    # Build metadata (+...) does not affect version precedence in SemVer
    text = text.split("+", 1)[0].strip()
    m = _SEMVER_LEADING_RE.match(text)
    if not m:
        return None
    core = tuple(int(part) for part in m.group(1).split("."))
    if len(core) < 2 or len(core) > 4 or core[0] >= 2000:
        return None

    rest = m.group(2).strip()
    pre_str = rest.lstrip("-_. ").lower()
    if not pre_str:
        return (core, 1, ())

    tokens: List[Tuple[int, int, str]] = []
    for raw_tok in re.findall(r"[a-z]+|\d+", pre_str):
        if raw_tok.isdigit():
            tokens.append((1, int(raw_tok), ""))
        elif raw_tok in _PRERELEASE_STAGE_ORDER:
            tokens.append((0, _PRERELEASE_STAGE_ORDER[raw_tok], ""))
        else:
            tokens.append((2, 0, raw_tok))
    return (core, 0, tuple(tokens))


def compare_versions(v1: str, v2: str) -> int:
    """Compare two version strings. Returns -1 if v1 < v2, 0 if equal, 1 if v1 > v2."""
    p1 = _parse_version_components(v1)
    p2 = _parse_version_components(v2)

    if p1 is None and p2 is None:
        s1 = str(v1 or "").strip().lower()
        s2 = str(v2 or "").strip().lower()
        if s1 == s2:
            return 0
        return 1 if s1 > s2 else -1
    if p1 is None:
        return -1
    if p2 is None:
        return 1

    core1, rel1, pre1 = p1
    core2, rel2, pre2 = p2
    size = max(len(core1), len(core2))
    padded1 = core1 + (0,) * (size - len(core1))
    padded2 = core2 + (0,) * (size - len(core2))

    if padded1 != padded2:
        return 1 if padded1 > padded2 else -1
    if rel1 != rel2:
        return 1 if rel1 > rel2 else -1
    if pre1 != pre2:
        return 1 if pre1 > pre2 else -1
    return 0


def classify_version_relation(target_version: str, current_version: str = APP_VERSION) -> str:
    """Return 'upgrade', 'same', or 'downgrade' comparing target_version to current_version."""
    cmp_val = compare_versions(target_version, current_version)
    if cmp_val > 0:
        return "upgrade"
    if cmp_val < 0:
        return "downgrade"
    return "same"


def is_newer_version(remote_version: str, local_version: str) -> bool:
    """Return True if remote_version is newer than local_version."""
    if parse_semver(remote_version) is None:
        return False
    return compare_versions(remote_version, local_version) > 0


def _extract_semver_from_text(text: str) -> str:
    """Extract the first valid semver token from a filename or release title."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    if cleaned.lower().endswith(".exe"):
        cleaned = cleaned[:-4]
    for match in _SEMVER_IN_TEXT_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        if parse_semver(candidate) is not None:
            return candidate
    return ""


def _select_exe_asset(assets: list) -> Optional[dict]:
    """Select the primary Windows .exe release asset (preferring NeuroWings binaries)."""
    exe_assets = []
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        aname = str(asset.get("name") or "").strip()
        burl = str(asset.get("browser_download_url") or asset.get("url") or "").strip()
        if aname.lower().endswith(".exe") and burl:
            exe_assets.append(asset)
    if not exe_assets:
        return None
    for asset in exe_assets:
        aname_low = str(asset.get("name") or "").lower()
        if "neurowings" in aname_low:
            return asset
    return exe_assets[0]


def _select_sha256_asset_url(assets: list, exe_asset: Optional[dict], version: str = "") -> str:
    """Select the .sha256 asset URL matching exe_asset['name'] as closely as possible."""
    candidates: List[Tuple[str, str]] = []
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        aname = str(asset.get("name") or "").strip()
        burl = str(asset.get("browser_download_url") or asset.get("url") or "").strip()
        aname_low = aname.lower()
        if (
            aname_low.endswith(".sha256")
            or aname_low.endswith(".sha256sum")
            or ("sha256" in aname_low and aname_low.endswith(".txt"))
        ) and burl:
            candidates.append((aname, burl))

    if not candidates:
        return ""

    exe_name_low = str((exe_asset or {}).get("name") or "").strip().lower()
    exe_stem_low = Path(exe_name_low).stem.lower() if exe_name_low else ""
    ver_low = str(version or "").strip().lower()

    best_rank = None
    best_url = ""
    for aname, burl in candidates:
        alow = aname.lower()
        # Skip checksum files explicitly bound to a different .exe asset
        m_other_exe = re.match(r"^(.+\.exe)\.(?:sha256|sha256sum|sha256\.txt)$", alow)
        if m_other_exe and exe_name_low and m_other_exe.group(1) != exe_name_low:
            continue

        if exe_name_low and alow in (
            f"{exe_name_low}.sha256",
            f"{exe_name_low}.sha256sum",
            f"{exe_name_low}.sha256.txt",
        ):
            rank = 0
        elif exe_name_low and exe_name_low in alow:
            rank = 1
        elif exe_stem_low and alow in (
            f"{exe_stem_low}.sha256",
            f"{exe_stem_low}.sha256sum",
            f"{exe_stem_low}.sha256.txt",
        ):
            rank = 2
        elif exe_stem_low and exe_stem_low in alow:
            rank = 3
        elif ver_low and ver_low in alow:
            rank = 4
        elif any(tok in alow for tok in ("sha256sums", "checksums", "checksum")):
            rank = 5
        else:
            rank = 6

        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_url = burl

    return best_url


def normalize_update_info(
    payload: dict,
    source: str = "github",
    feed_url: str = "",
) -> Optional[dict]:
    """Normalize feed or GitHub Releases JSON into a unified release dictionary.

    Returns None for draft releases or releases without a usable Windows .exe asset.
    """
    if isinstance(payload, list):
        for item in payload:
            normalized = normalize_update_info(item, source=source, feed_url=feed_url)
            if normalized is not None:
                return normalized
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("draft"):
        return None

    assets = payload.get("assets")
    is_github_payload = bool(payload.get("tag_name") or isinstance(assets, list))
    exe_asset = _select_exe_asset(assets) if isinstance(assets, list) else None

    raw_url = str(payload.get("url") or "").strip()
    if is_github_payload and "api.github.com" in raw_url:
        raw_url = ""

    download_url = str(
        payload.get("exe_url")
        or payload.get("download_url")
        or (exe_asset.get("browser_download_url") if exe_asset else "")
        or (exe_asset.get("url") if exe_asset else "")
        or raw_url
        or ""
    ).strip()

    # Ignore releases without a suitable .exe binary (e.g. v2.0.0, models-v1.0)
    if exe_asset is None:
        if not download_url or not urlparse(download_url).path.lower().endswith(".exe"):
            return None

    asset_name = (
        str(exe_asset.get("name") or "").strip()
        if exe_asset
        else Path(urlparse(download_url).path).name
    )

    tag_name = str(payload.get("tag_name") or "").strip()
    raw_version = str(
        payload.get("version")
        or payload.get("latest_version")
        or tag_name
        or ""
    ).strip()

    if parse_semver(raw_version) is not None:
        version = re.sub(r"^[vV]\s*", "", raw_version).strip()
    else:
        extracted = (
            _extract_semver_from_text(asset_name)
            or _extract_semver_from_text(str(payload.get("name") or ""))
        )
        version = extracted or re.sub(r"^[vV]\s*", "", raw_version).strip()

    if not version:
        return None

    sha256_asset_url = (
        _select_sha256_asset_url(assets, exe_asset, version=version)
        if isinstance(assets, list)
        else ""
    ) or str(payload.get("sha256_url") or "").strip()

    # Extract SHA256: 1) sha256/checksum field, 2) GitHub asset digest ("sha256:..."), 3) body text
    sha256 = ""
    raw_sha = str(payload.get("sha256") or payload.get("checksum") or "").strip()
    m_sha = re.search(r"\b([a-fA-F0-9]{64})\b", raw_sha)
    if m_sha:
        sha256 = m_sha.group(1).lower()

    if not sha256 and exe_asset:
        digest_str = str(exe_asset.get("digest") or exe_asset.get("sha256") or "").strip()
        m_dig = re.search(r"\b([a-fA-F0-9]{64})\b", digest_str)
        if m_dig:
            sha256 = m_dig.group(1).lower()

    body = str(payload.get("body") or "").strip()
    if not sha256 and body:
        m_body = re.search(r"\b([a-fA-F0-9]{64})\b", body)
        if m_body:
            sha256 = m_body.group(1).lower()

    rel_name = str(payload.get("name") or "").strip()
    headline = str(payload.get("headline") or "").strip()
    if not headline and rel_name:
        if re.sub(r"^[vV]\s*", "", rel_name) != version:
            headline = rel_name

    notes = payload.get("notes") or []
    if isinstance(notes, str):
        notes = [notes]
    elif not isinstance(notes, list):
        notes = []
    notes = [str(note).strip() for note in notes if str(note).strip()]

    if not notes and body:
        parsed_notes = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("```"):
                continue
            is_heading = line.startswith("#")
            line = re.sub(r"^#{1,6}\s*", "", line)
            line = re.sub(r"^[-*•]\s+", "", line)
            line = line.replace("**", "").strip()
            if not line:
                continue
            if re.fullmatch(
                r"(?:sha256\s*[:=]\s*)?[a-fA-F0-9]{64}(?:\s+\S+)?",
                line,
                flags=re.IGNORECASE,
            ):
                continue
            if is_heading and not headline and not parsed_notes and len(line) < 120:
                headline = line
                continue
            parsed_notes.append(line)
        notes = parsed_notes

    raw_published_at = str(payload.get("published_at") or "").strip()
    published_at = raw_published_at[:10] if re.match(r"^\d{4}-\d{2}-\d{2}T", raw_published_at) else raw_published_at

    asset_size = int(exe_asset.get("size") or 0) if exe_asset else int(payload.get("size") or 0)
    html_url = str(payload.get("html_url") or APP_GITHUB_RELEASES_HTML_URL).strip()

    source_arg = str(source or "").strip()
    effective_feed_url = str(feed_url or "").strip()
    if source_arg.startswith(("http://", "https://")):
        if not effective_feed_url:
            effective_feed_url = source_arg
        effective_source = "github" if (is_github_payload or "github.com" in effective_feed_url) else "feed"
    elif source_arg:
        if (
            source_arg == "github"
            and not is_github_payload
            and "github.com" not in effective_feed_url
            and not _is_trusted_github_url(download_url)
        ):
            effective_source = "feed"
        else:
            effective_source = source_arg
    else:
        effective_source = "github" if (is_github_payload or "github.com" in effective_feed_url) else "feed"

    display_name = rel_name or headline or tag_name or f"v{version}"

    return {
        "feed_url": effective_feed_url,
        "version": version,
        "tag_name": tag_name,
        "name": display_name,
        "download_url": download_url,
        "asset_name": asset_name,
        "asset_size": asset_size,
        "sha256": sha256,
        "sha256_url": sha256_asset_url,
        "published_at": published_at,
        "published_at_iso": raw_published_at,
        "notes": notes,
        "html_url": html_url,
        "headline": headline,
        "body": body,
        "history": payload.get("history") or [],
        "prerelease": bool(payload.get("prerelease", False)),
        "source": effective_source,
        "same_binary_as": "",
        "raw": payload,
    }


def _is_trusted_github_url(url: str) -> bool:
    """Return True if URL points to official GitHub release download domains."""
    parsed = urlparse(str(url or ""))
    host = (parsed.hostname or "").lower()
    return (
        parsed.scheme == "https"
        and (
            host == "github.com"
            or host.endswith(".github.com")
            or host == "githubusercontent.com"
            or host.endswith(".githubusercontent.com")
        )
    )


def _is_trusted_sha256_url(sha256_url: str, download_url: str = "") -> bool:
    """Return True if sha256_url is an HTTPS URL on GitHub or the same host as the release download."""
    parsed = urlparse(str(sha256_url or ""))
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        return False
    if _is_trusted_github_url(sha256_url):
        return True
    feed_host = (urlparse(APP_UPDATE_FEED_URL).hostname or "").lower()
    if feed_host and host == feed_host:
        return True
    if download_url:
        dl_parsed = urlparse(str(download_url))
        dl_host = (dl_parsed.hostname or "").lower()
        if dl_parsed.scheme == "https" and dl_host and host == dl_host:
            return True
    return False


def _extract_sha256_from_checksum_text(text: str, asset_name: str = "") -> str:
    """Extract a 64-hex SHA256 digest from checksum file text, preferring lines matching asset_name."""
    content = str(text or "")
    target_name = str(asset_name or "").strip().lower()
    if target_name:
        for line in content.splitlines():
            if target_name in line.lower():
                m = re.search(r"\b([a-fA-F0-9]{64})\b", line)
                if m:
                    return m.group(1).lower()
    m_any = re.search(r"\b([a-fA-F0-9]{64})\b", content)
    return m_any.group(1).lower() if m_any else ""


def resolve_release_sha256(release_info: dict, timeout: int = 12, *, is_cancelled=None) -> dict:
    """Return a copy of release_info, resolving sha256 from sha256_url if missing."""
    result = dict(release_info or {})
    existing = str(result.get("sha256") or "").strip().lower()
    if re.fullmatch(r"[a-f0-9]{64}", existing):
        result["sha256"] = existing
        return result

    sha256_url = str(result.get("sha256_url") or "").strip()
    download_url = str(result.get("download_url") or "").strip()
    if not sha256_url or not _is_trusted_sha256_url(sha256_url, download_url):
        return result

    _check_update_cancelled(is_cancelled)
    try:
        sha_req = Request(sha256_url, headers={"User-Agent": USER_AGENT})
        with urlopen(sha_req, timeout=timeout, context=_ssl_context()) as sha_resp:
            sha_text = _read_update_response(sha_resp, is_cancelled, limit=65536).decode("utf-8", errors="ignore")
        digest = _extract_sha256_from_checksum_text(sha_text, str(result.get("asset_name") or ""))
        if digest:
            result["sha256"] = digest
    except Exception:
        _check_update_cancelled(is_cancelled)
    return result


def _mark_duplicate_binaries(releases: List[dict]) -> List[dict]:
    """Mark older releases whose sha256 matches a newer release via same_binary_as."""
    seen_sha_to_version: Dict[str, str] = {}
    for rel in releases:
        rel["same_binary_as"] = ""
        sha = str(rel.get("sha256") or "").strip().lower()
        if sha:
            if sha in seen_sha_to_version:
                rel["same_binary_as"] = seen_sha_to_version[sha]
            else:
                seen_sha_to_version[sha] = str(rel.get("version") or "")
    return releases


def _release_sort_cmp(a: dict, b: dict) -> int:
    """Sort comparator for releases: version descending, then published_at descending."""
    ver_cmp = compare_versions(str(a.get("version") or ""), str(b.get("version") or ""))
    if ver_cmp != 0:
        return -ver_cmp
    pub_a = str(a.get("published_at_iso") or a.get("published_at") or "")
    pub_b = str(b.get("published_at_iso") or b.get("published_at") or "")
    if pub_a != pub_b:
        return -1 if pub_a > pub_b else 1
    return 0


def fetch_available_releases(timeout: int = 12, limit: int = 20, *, is_cancelled=None) -> List[dict]:
    """Fetch, normalize, sort, and deduplicate GitHub Releases with .exe assets."""
    url = APP_GITHUB_RELEASES_LIST_API_URL
    if limit and limit > 20:
        parsed = urlparse(url)
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query["per_page"] = str(min(int(limit), 100))
        url = urlunparse(parsed._replace(query=urlencode(query)))

    headers = {
        "User-Agent": USER_AGENT,
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
        "Accept": "application/vnd.github+json",
    }
    request = Request(url, headers=headers)
    _check_update_cancelled(is_cancelled)
    with urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        data = json.loads(_read_update_response(response, is_cancelled))

    if isinstance(data, dict):
        raw_items = [data]
    elif isinstance(data, list):
        raw_items = data
    else:
        raise UpdateError("Некорректный формат списка релизов GitHub.")

    releases: List[dict] = []
    for item in raw_items:
        info = normalize_update_info(item, source="github", feed_url=url)
        if info is not None:
            releases.append(info)

    releases.sort(key=cmp_to_key(_release_sort_cmp))
    _mark_duplicate_binaries(releases)

    if limit and limit > 0:
        releases = releases[:limit]
    return releases


def fetch_update_feed(feed_url: str = "", timeout: int = 12, *, is_cancelled=None) -> dict:
    """Load and normalize update feed JSON (tries GitHub Releases API first, then fallback feed)."""
    if isinstance(feed_url, (list, tuple)):
        candidate_urls = [str(u).strip() for u in feed_url if str(u).strip()]
    else:
        url_str = str(feed_url or "").strip()
        if not url_str or url_str in (
            APP_UPDATE_FEED_URL,
            APP_GITHUB_RELEASES_API_URL,
            APP_GITHUB_RELEASES_LIST_API_URL,
        ):
            candidate_urls = []
            for u in (APP_GITHUB_RELEASES_API_URL, APP_UPDATE_FEED_URL):
                if u and u not in candidate_urls:
                    candidate_urls.append(u)
        else:
            candidate_urls = [url_str]

    last_exc = None
    for url in candidate_urls:
        _check_update_cancelled(is_cancelled)
        try:
            headers = {
                "User-Agent": USER_AGENT,
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
            }
            if "api.github.com" in url:
                headers["Accept"] = "application/vnd.github+json"
            request = Request(url, headers=headers)
            with urlopen(request, timeout=timeout, context=_ssl_context()) as response:
                data = json.loads(_read_update_response(response, is_cancelled))
            _check_update_cancelled(is_cancelled)
            info = normalize_update_info(data, url)
            if info is None:
                raise UpdateError("В ответе сервера обновлений не найден подходящий релиз с EXE-файлом.")
            if not info.get("sha256") and info.get("sha256_url"):
                info = resolve_release_sha256(info, timeout=min(timeout, 5), is_cancelled=is_cancelled)
            return info
        except Exception as exc:
            last_exc = exc

    if last_exc is not None:
        raise last_exc
    raise UpdateError("Не удалось загрузить информацию об обновлениях.")


def fetch_update_bundle(feed_url: str = "", timeout: int = 12, *, is_cancelled=None) -> dict:
    """Fetch latest update info together with all available releases in a single GitHub API request."""
    url_str = str(feed_url or "").strip()
    use_github_list = (
        not url_str
        or url_str in (APP_GITHUB_RELEASES_API_URL, APP_GITHUB_RELEASES_LIST_API_URL)
    )

    if use_github_list:
        _check_update_cancelled(is_cancelled)
        try:
            releases = fetch_available_releases(timeout=timeout, is_cancelled=is_cancelled)
            _check_update_cancelled(is_cancelled)
            if releases:
                latest = dict(releases[0])
                if not latest.get("sha256") and latest.get("sha256_url"):
                    latest = resolve_release_sha256(latest, timeout=timeout, is_cancelled=is_cancelled)
                    releases[0] = dict(latest)
                    if latest.get("sha256"):
                        _mark_duplicate_binaries(releases)
                return {
                    "latest": latest,
                    "releases": releases,
                    "source": "github",
                }
        except Exception:
            pass

    _check_update_cancelled(is_cancelled)
    latest = fetch_update_feed(feed_url, timeout=timeout, is_cancelled=is_cancelled)
    return {
        "latest": latest,
        "releases": [latest],
        "source": latest.get("source", "custom"),
    }


def _get_update_prefs_path() -> Path:
    return Path.home() / ".neurowings_updater.json"


def load_update_prefs() -> dict:
    """Safely load updater preferences from ~/.neurowings_updater.json."""
    prefs_path = _get_update_prefs_path()
    try:
        if not prefs_path.exists():
            return {}
        data = json.loads(prefs_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_update_prefs(prefs: dict) -> None:
    """Atomically save updater preferences to ~/.neurowings_updater.json."""
    if not isinstance(prefs, dict):
        raise TypeError("prefs must be a dict")
    prefs_path = _get_update_prefs_path()
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(prefs, ensure_ascii=False, indent=2) + "\n"
    tmp_path = prefs_path.parent / f".{prefs_path.name}.{os.getpid()}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, prefs_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def is_direct_download_url(url: str) -> bool:
    """Return True when URL points directly to an EXE file."""
    parsed = urlparse(url)
    return parsed.scheme == "https" and bool(parsed.hostname) and parsed.path.lower().endswith(".exe")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ssl_context():
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def download_update(
    info: dict, destination: Path, progress_callback=None, timeout: int = 30, *, is_cancelled=None,
) -> Path:
    """Download the update EXE to destination."""
    download_url = info.get("download_url", "").strip()
    if not download_url:
        raise UpdateError("В update-feed.json не указана ссылка на EXE файл.")
    if not is_direct_download_url(download_url):
        raise UpdateError("Ссылка на обновление должна вести прямо на .exe файл.")

    expected = str(info.get("sha256") or "").strip().lower()
    is_github_dl = _is_trusted_github_url(download_url)
    if expected:
        if not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
            raise UpdateError("Для обновления обязательна корректная SHA256.")
    elif not is_github_dl:
        raise UpdateError("Для обновления обязательна корректная SHA256.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None

    request = Request(download_url, headers={"User-Agent": USER_AGENT})
    try:
        _check_update_cancelled(is_cancelled)
        with urlopen(request, timeout=timeout, context=_ssl_context()) as response:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=destination.name + ".", suffix=".part", delete=False,
            ) as fh:
                temp_path = Path(fh.name)
                total_header = response.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else int(info.get("asset_size") or 0)
                downloaded = 0
                read = response.read
                if is_cancelled is not None:
                    read = getattr(response, "read1", read)

                while True:
                    _check_update_cancelled(is_cancelled)
                    chunk = read(1024 * 512)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback:
                        progress_callback(downloaded, total_bytes)

        if total_bytes > 0 and downloaded != total_bytes:
            raise UpdateError("Загрузка прервалась. Получен неполный файл обновления.")
        _check_update_cancelled(is_cancelled)
        if expected:
            if _sha256(temp_path) != expected:
                raise UpdateError("Контрольная сумма обновления не совпадает.")
        else:
            # Для GitHub Releases без SHA256 проверяем размер и PE-заголовок.
            with temp_path.open("rb") as fh:
                magic = fh.read(2)
            if downloaded <= 1_000_000 or magic != b"MZ":
                raise UpdateError("Скачанный EXE-файл повреждён или имеет недопустимый размер.")

        _check_update_cancelled(is_cancelled)
        temp_path.replace(destination)
        return destination
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _build_clean_windows_env() -> dict:
    """Build a clean environment copy free of PyInstaller OneFile/MEI variables."""
    env = dict(os.environ)
    for key in list(env.keys()):
        upper_key = key.upper()
        if upper_key.startswith("_PYI_") or upper_key in _PYI_ENV_KEYS_TO_STRIP:
            env.pop(key, None)

    meipass_raw = str(getattr(sys, "_MEIPASS", "") or "").strip()
    meipass_norm = os.path.normcase(os.path.normpath(meipass_raw)) if meipass_raw else ""
    meipass_win = meipass_raw.replace("/", "\\").rstrip("\\").lower() if meipass_raw else ""

    path_keys = [k for k in list(env.keys()) if k.upper() == "PATH"]
    for path_key in path_keys:
        raw_path = env.get(path_key, "")
        if not raw_path:
            continue
        sep = (
            ";"
            if (
                os.name == "nt"
                or (";" in raw_path and ":" not in raw_path)
                or re.search(r"[A-Za-z]:[\\/]", raw_path)
            )
            else os.pathsep
        )
        cleaned_segments = []
        for seg in raw_path.split(sep):
            seg_stripped = seg.strip()
            if not seg_stripped:
                continue
            if meipass_norm:
                seg_norm = os.path.normcase(os.path.normpath(seg_stripped))
                if seg_norm == meipass_norm or seg_norm.startswith(meipass_norm + os.sep):
                    continue
                seg_win = seg_stripped.replace("/", "\\").rstrip("\\").lower()
                if seg_win == meipass_win or seg_win.startswith(meipass_win + "\\"):
                    continue
            if _MEI_PATH_SEGMENT_RE.search(seg_stripped):
                continue
            cleaned_segments.append(seg)
        env[path_key] = sep.join(cleaned_segments)

    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def _is_directory_writable(target_dir: Path) -> bool:
    """Return True if target_dir is writable (checks os.access first, then real file probe on Windows)."""
    target_path = Path(target_dir)
    if not os.access(str(target_path), os.W_OK):
        return False
    if os.name == "nt" and target_path.exists():
        probe_path = target_path / f".nw_write_probe_{os.getpid()}.tmp"
        try:
            with probe_path.open("wb") as fh:
                fh.write(b"ok")
            return True
        except OSError:
            return False
        finally:
            try:
                if probe_path.exists():
                    probe_path.unlink()
            except OSError:
                pass
    return True


_EXE_VERSION = r"[0-9]+(?:\.[0-9]+){1,3}(?:[-._]?(?:rc|alpha|beta|dev|pre|[ab])\.?[0-9]*)?"
_VERSIONED_EXE = re.compile(
    rf"NeuroWings[-_ ]v?({_EXE_VERSION})(?: ?\([0-9]+\))*\.exe", re.IGNORECASE,
)


def resolve_updated_exe_path(current_exe: Path, new_version: str) -> Path:
    """Сохраняем произвольные имена и не занимаем путь другого EXE."""
    current_exe = Path(current_exe)
    match = _VERSIONED_EXE.fullmatch(current_exe.name)
    ver = str(new_version or "").strip().lstrip("vV").strip()
    if not match or match[1].lower() == ver.lower() or not re.fullmatch(_EXE_VERSION, ver, re.I):
        return current_exe
    candidate = current_exe.with_name(f"NeuroWings-{ver}.exe")
    n = 0
    while os.path.lexists(candidate):
        n += 1
        candidate = current_exe.with_name(f"NeuroWings-{ver} ({n}).exe")
    return candidate


def copy_versioned_exe(current_exe: Path, version: str) -> Path:
    """Явное исправление имени старого обновлятора. Прежние ярлыки остаются рабочими."""
    target = resolve_updated_exe_path(current_exe, version)
    if target == current_exe:
        raise UpdateError("Имя файла уже соответствует версии программы.")
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        shutil.copyfile(current_exe, staged)
        if os.name == "nt":
            # На Windows rename запрещает замену существующего назначения.
            os.rename(staged, target)
        else:
            os.link(staged, target)
        return target
    finally:
        staged.unlink(missing_ok=True)


def _powershell_path(path: str) -> str:
    encoded = b64encode(path.encode("utf-8")).decode("ascii")
    return f"[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{encoded}'))"


def create_windows_update_script(
    source_exe: Path,
    target_exe: Path,
    pid_to_wait: int,
    parent_pid_to_wait: int = 0,
    old_exe_to_remove: Optional[Path] = None,
    *,
    old_exe_to_keep: Optional[Path] = None,
) -> Path:
    """Create a PowerShell script that waits for Python and PyInstaller OneFile parent bootloader to exit, replaces the EXE, and restarts the app cleanly."""
    script_dir = Path(tempfile.gettempdir()) / "neurowings-updater"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(tempfile.mkdtemp(dir=script_dir)) / "apply_update.ps1"

    pid_val = int(pid_to_wait or 0)
    parent_pid_val = int(parent_pid_to_wait or 0)
    old_exe = str(old_exe_to_keep or old_exe_to_remove or "")
    remove_old_exe = bool(old_exe) and not old_exe_to_keep and (
        ntpath.normcase(ntpath.normpath(old_exe))
        != ntpath.normcase(ntpath.normpath(str(target_exe)))
    )

    script = f"""$ErrorActionPreference = 'Stop'
$pidToWait = {pid_val}
$parentPidToWait = {parent_pid_val}
$source = {_powershell_path(str(source_exe))}
$target = {_powershell_path(str(target_exe))}
$oldExe = {_powershell_path(old_exe)}
$removeOldExe = ${str(remove_old_exe).lower()}
$keepOldExe = ${str(bool(old_exe_to_keep)).lower()}
$targetDir = Split-Path -Parent $target
if (-not $targetDir) {{ $targetDir = (Get-Location).Path }}
$logFile = Join-Path $PSScriptRoot 'updater.log'

function Write-UpdaterLog($msg) {{
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff'
    Add-Content -LiteralPath $logFile -Value "$ts | $msg" -Encoding UTF8 -ErrorAction SilentlyContinue
}}

Write-UpdaterLog "=== Updater started ==="
Write-UpdaterLog "source=$source | target=$target | pidToWait=$pidToWait | parentPidToWait=$parentPidToWait"
if ($removeOldExe) {{ Write-UpdaterLog "oldExe=$oldExe" }}

if ($pidToWait -gt 0) {{
    Write-UpdaterLog "Waiting for PID $pidToWait to exit (up to 60s)"
    for ($i = 0; $i -lt 120; $i++) {{
        if (-not (Get-Process -Id $pidToWait -ErrorAction SilentlyContinue)) {{
            break
        }}
        Start-Sleep -Milliseconds 500
    }}
    if (Get-Process -Id $pidToWait -ErrorAction SilentlyContinue) {{
        Write-UpdaterLog "ERROR: Application PID $pidToWait is still running after 60s"
        throw 'Application is still running'
    }}
    Write-UpdaterLog "PID $pidToWait exited"
}}

if ($parentPidToWait -gt 0 -and $parentPidToWait -ne $pidToWait) {{
    $parentExe = $null
    try {{
        $procInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$parentPidToWait" -ErrorAction Stop
        if ($procInfo) {{ $parentExe = $procInfo.ExecutablePath }}
    }} catch {{
        try {{
            $procInfo = Get-WmiObject Win32_Process -Filter "ProcessId=$parentPidToWait" -ErrorAction SilentlyContinue
            if ($procInfo) {{ $parentExe = $procInfo.ExecutablePath }}
        }} catch {{}}
    }}

    $expectedParentExe = if ($oldExe) {{ $oldExe }} else {{ $target }}
    $normExpectedParent = [System.IO.Path]::GetFullPath($expectedParentExe)
    $normParent = if ($parentExe) {{ [System.IO.Path]::GetFullPath($parentExe) }} else {{ '' }}
    Write-UpdaterLog "Parent PID $parentPidToWait ExecutablePath='$parentExe'"

    if ($normParent -and ($normParent -eq $normExpectedParent)) {{
        Write-UpdaterLog "Waiting for PyInstaller OneFile parent bootloader PID $parentPidToWait to exit (up to 60s)"
        for ($j = 0; $j -lt 120; $j++) {{
            if (-not (Get-Process -Id $parentPidToWait -ErrorAction SilentlyContinue)) {{
                break
            }}
            Start-Sleep -Milliseconds 500
        }}
        if (Get-Process -Id $parentPidToWait -ErrorAction SilentlyContinue) {{
            Write-UpdaterLog "WARNING: Parent bootloader PID $parentPidToWait is still running after 60s"
        }} else {{
            Write-UpdaterLog "Parent bootloader PID $parentPidToWait exited"
        }}
    }} else {{
        Write-UpdaterLog "Parent PID $parentPidToWait does not match expected EXE, skipping parent wait"
    }}
}}

# Wait for PyInstaller OneFile parent bootloader (_MEI cleanup) and Windows Defender to release file lock on $target
Start-Sleep -Milliseconds 1200

$backup = "$target.previous"
if (Test-Path -LiteralPath $backup) {{
    $backup = "$target.$([System.Guid]::NewGuid()).previous"
}}
if (Test-Path -LiteralPath $target -PathType Container) {{
    Write-UpdaterLog "ERROR: The target path points to a directory."
    exit 1
}}
$targetExisted = Test-Path -LiteralPath $target
$backupOrigin = if ($targetExisted) {{ $target }} elseif ($removeOldExe) {{ $oldExe }}
$backedUp = $false
$copyAttempted = $false
$replaced = $false
$lastErr = $null

function Restore-PreviousExe {{
    if (-not $copyAttempted) {{ return }}
    if ($backedUp) {{
        try {{
            if (-not (Test-Path -LiteralPath $backup -PathType Leaf)) {{
                throw "Backup file not found: $backup"
            }}
            if ($targetExisted) {{
                Copy-Item -LiteralPath $backup -Destination $target -Force
            }} else {{
                Copy-Item -LiteralPath $backup -Destination $oldExe -Force
            }}
            Write-UpdaterLog "Restored $backupOrigin from $backup"
        }} catch {{
            Write-UpdaterLog "ERROR: Could not restore $backupOrigin from backup: $($_.Exception.Message)"
        }}
    }}
    if (-not $targetExisted) {{
        try {{
            if (Test-Path -LiteralPath $target) {{
                Remove-Item -LiteralPath $target -Force
                Write-UpdaterLog "Removed unsuccessful update $target"
            }}
        }} catch {{
            Write-UpdaterLog "ERROR: Could not remove $target after failure: $($_.Exception.Message)"
        }}
    }}
}}

for ($attempt = 1; $attempt -le 40; $attempt++) {{
    try {{
        if ($keepOldExe) {{
            # A different EXE may have appeared since confirmation. Never overwrite it.
            if (Test-Path -LiteralPath $target) {{
                $lastErr = "Target already exists: $target"
                break
            }}
            [System.IO.File]::Copy($source, $target, $false)
            $copyAttempted = $true
            $replaced = $true
            break
        }}
        if (-not $backedUp -and $backupOrigin -and (Test-Path -LiteralPath $backupOrigin -PathType Leaf)) {{
            Copy-Item -LiteralPath $backupOrigin -Destination $backup -Force
            $backedUp = $true
            Write-UpdaterLog "Backup saved to $backup on attempt $attempt"
        }}
        $copyAttempted = $true
        Copy-Item -LiteralPath $source -Destination $target -Force
        $replaced = $true
        Write-UpdaterLog "Successfully replaced $target on attempt $attempt"
        break
    }} catch {{
        $lastErr = $_
        Write-UpdaterLog "Attempt $attempt failed (file locked): $($_.Exception.Message)"
        Start-Sleep -Milliseconds 750
    }}
}}

if (-not $replaced) {{
    Write-UpdaterLog "FATAL: Could not install $target - $lastErr"
    Restore-PreviousExe
    try {{
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        [System.Windows.Forms.MessageBox]::Show(
            "Не удалось установить программу. Возможно, имя уже занято или файл открыт:`n$target`n`nЗакройте все окна программы и запустите скачанный файл обновления:`n$source",
            "Обновление НейроКрылья",
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Warning
        ) | Out-Null
    }} catch {{}}
    exit 1
}}

Unblock-File -LiteralPath $target -ErrorAction SilentlyContinue
Write-UpdaterLog "Unblock-File completed for $target"
Start-Sleep -Milliseconds 500

# Clean inherited PyInstaller environment variables before launching the updated EXE
try {{
    Get-ChildItem Env:_PYI_* -ErrorAction SilentlyContinue | Remove-Item -ErrorAction SilentlyContinue
}} catch {{}}
foreach ($envName in @('_MEIPASS2', 'PYTHONHOME', 'PYTHONPATH', 'TCL_LIBRARY', 'TK_LIBRARY', 'QT_PLUGIN_PATH', 'QML2_IMPORT_PATH', 'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE')) {{
    Remove-Item -Path ("Env:" + $envName) -ErrorAction SilentlyContinue
}}
if ($env:PATH) {{
    $cleanPathParts = @($env:PATH -split ';' | Where-Object {{ $_ -and ($_ -notmatch '(?i)(^|[\\\\/])_MEI[0-9a-zA-Z_]+($|[\\\\/])') }})
    $env:PATH = $cleanPathParts -join ';'
}}
$env:PYINSTALLER_RESET_ENVIRONMENT = '1'
Write-UpdaterLog "Environment cleaned, PYINSTALLER_RESET_ENVIRONMENT=1 set"

$started = $false
$startErr = $null

for ($startAttempt = 1; $startAttempt -le 5; $startAttempt++) {{
    try {{
        Write-UpdaterLog "Launching $target (attempt $startAttempt of 5, workingDir=$targetDir)"
        $proc = Start-Process -FilePath $target -WorkingDirectory $targetDir -WindowStyle Normal -PassThru
        if ($proc) {{
            Write-UpdaterLog "Started process PID $($proc.Id) on attempt $startAttempt"
            Start-Sleep -Milliseconds 1000
            $alive = $false
            if (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) {{
                $alive = $true
            }} else {{
                $children = $null
                try {{
                    $children = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($proc.Id)" -ErrorAction Stop
                }} catch {{
                    try {{
                        $children = Get-WmiObject Win32_Process -Filter "ParentProcessId=$($proc.Id)" -ErrorAction SilentlyContinue
                    }} catch {{}}
                }}
                if ($children) {{
                    $alive = $true
                }}
            }}
            if ($alive) {{
                $started = $true
                Write-UpdaterLog "Confirmed process PID $($proc.Id) is alive on attempt $startAttempt"
                break
            }} else {{
                $exitCode = $null
                try {{ $exitCode = $proc.ExitCode }} catch {{}}
                $startErr = "Process PID $($proc.Id) exited prematurely (exitCode=$exitCode)"
                Write-UpdaterLog "WARNING: $startErr"
            }}
        }} else {{
            $startErr = 'Start-Process returned null'
            Write-UpdaterLog "WARNING: $startErr"
        }}
    }} catch {{
        $startErr = $_.Exception.Message
        Write-UpdaterLog "Launch attempt $startAttempt failed: $startErr"
    }}
    if ($startAttempt -lt 5) {{
        Start-Sleep -Milliseconds 1000
    }}
}}

if ($started) {{
    if ($removeOldExe) {{
        foreach ($obsoleteExe in @($source, $oldExe)) {{
            if ([System.IO.Path]::GetFullPath($obsoleteExe) -eq [System.IO.Path]::GetFullPath($target)) {{ continue }}
            for ($removeAttempt = 1; $removeAttempt -le 5; $removeAttempt++) {{
                Remove-Item -LiteralPath $obsoleteExe -Force -ErrorAction SilentlyContinue
                $stillExists = Test-Path -LiteralPath $obsoleteExe -ErrorAction SilentlyContinue -ErrorVariable pathCheckError
                if (-not $stillExists -and -not $pathCheckError) {{
                    Write-UpdaterLog "Removed $obsoleteExe on attempt $removeAttempt"
                    break
                }}
                if ($removeAttempt -lt 5) {{ Start-Sleep -Milliseconds 400 }}
            }}
            if ($removeAttempt -gt 5) {{
                Write-UpdaterLog "WARNING: Could not remove $obsoleteExe after 5 attempts"
            }}
        }}
        Write-UpdaterLog "Update completed successfully."
    }} elseif ([System.IO.Path]::GetFullPath($source) -ne [System.IO.Path]::GetFullPath($target)) {{
        Remove-Item -LiteralPath $source -Force -ErrorAction SilentlyContinue
        Write-UpdaterLog "Removed source file $source. Update completed successfully."
    }}
    exit 0
}}

Write-UpdaterLog "FATAL: Could not launch $target after 5 attempts: $startErr"
Restore-PreviousExe
try {{
    Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
    [System.Windows.Forms.MessageBox]::Show(
        "Не удалось запустить новую версию. Скачанный файл сохранён:`n$source`n`nПроверьте прежний файл программы. Подробности в журнале:`n$logFile",
        "Обновление НейроКрылья",
        [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Warning
    ) | Out-Null
}} catch {{}}
exit 1
"""
    with script_path.open("x", encoding="utf-8-sig") as file:
        file.write(script)
    return script_path


def launch_windows_update_script(script_path: Path, target_exe: Optional[Path] = None) -> bool:
    """Run the update script directly if target directory is writable, or with RunAs elevation as fallback."""
    target_path = Path(target_exe) if target_exe is not None else Path(sys.executable)
    target_dir = target_path.resolve().parent
    can_write = _is_directory_writable(target_dir)
    clean_env = _build_clean_windows_env()

    if can_write:
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
        try:
            subprocess.Popen(
                [
                    "powershell.exe",
                    "-WindowStyle", "Hidden",
                    "-NoProfile",
                    "-ExecutionPolicy", "Bypass",
                    "-File", str(script_path),
                ],
                creationflags=creationflags,
                env=clean_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            return True
        except OSError:
            pass

    script_name = str(script_path)
    if re.fullmatch(r"[A-Za-z0-9 _.~/:\\-]+", script_name):
        file_arg = f"""'-File "{script_name}"'"""
    else:
        script_command = f"& ({_powershell_path(script_name)}); exit $LASTEXITCODE"
        encoded_command = b64encode(script_command.encode("utf-16-le")).decode("ascii")
        file_arg = f"'-EncodedCommand {encoded_command}'"
    command = (
        "Start-Process -Verb RunAs -FilePath 'powershell.exe' -ArgumentList "
        f"('-WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass ' + {file_arg})"
    )
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
        env=clean_env,
        check=True,
    )
    return True
