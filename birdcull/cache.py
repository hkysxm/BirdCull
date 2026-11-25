"""Verified atomic cache relocation; originals and the source cache are never removed."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path


def configured_cache(config_file: str | Path, default: str | Path) -> Path:
    try:
        value = json.loads(Path(config_file).read_text('utf-8'))['cache_directory']
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError('缓存路径无效')
        return Path(value).resolve()
    except FileNotFoundError:
        return Path(default).resolve()


def save_cache_location(config_file: str | Path, directory: str | Path) -> None:
    config_file = Path(config_file)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.cache-location-', dir=config_file.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump({'cache_directory': str(Path(directory).resolve())}, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, config_file)
    finally:
        Path(name).unlink(missing_ok=True)


def _rename_with_retry(src: Path, dst: Path, retries: int = 5) -> None:
    last_exc: OSError | None = None
    for attempt in range(retries):
        try:
            src.rename(dst)
            return
        except OSError as exc:
            last_exc = exc
            time.sleep(0.15 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def relocate_cache(source: str | Path, destination: str | Path, migrate: bool = True, progress=None) -> Path:
    source = Path(source).resolve()
    destination = Path(destination).expanduser().resolve()
    if source == destination:
        return destination
    if source in destination.parents or destination in source.parents:
        raise ValueError('新旧缓存目录不能互相包含。')
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError('请选择空目录或尚不存在的新目录；不会覆盖已有文件。')

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.birdcull-migrate-', dir=destination.parent))
    try:
        if migrate and source.exists():
            files: list[Path] = []
            for path in source.rglob('*'):
                if path.is_symlink() and (not path.resolve().is_relative_to(source) or path.is_dir()):
                    raise ValueError(f'缓存含外部或目录符号链接，不能安全迁移：{path}')
                rel = path.relative_to(source).as_posix()
                if path.is_file() and rel not in ('catalog.sqlite3', 'catalog.sqlite3-wal', 'catalog.sqlite3-shm'):
                    files.append(path)

            catalog_src = source / 'catalog.sqlite3'
            catalog_size = catalog_src.stat().st_size if catalog_src.is_file() else 0
            total = sum(p.stat().st_size for p in files)
            if shutil.disk_usage(stage).free < total + catalog_size + 1024 * 1024:
                raise OSError('目标磁盘空间不足。')

            for n, path in enumerate(files):
                target = stage / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with path.open('rb') as src_f, target.open('wb') as dst_f:
                    while block := src_f.read(4 * 1024 * 1024):
                        dst_f.write(block)
                        digest.update(block)
                check = hashlib.sha256()
                with target.open('rb') as check_f:
                    while block := check_f.read(4 * 1024 * 1024):
                        check.update(block)
                if digest.digest() != check.digest():
                    raise OSError(f'缓存校验失败：{path.name}')
                if progress:
                    progress(n + 1, max(1, len(files)), f'迁移并校验缓存 {n + 1}/{len(files)} · {path.name}')

            if catalog_src.is_file():
                with closing(sqlite3.connect(catalog_src)) as old, closing(sqlite3.connect(stage / 'catalog.sqlite3')) as new, new:
                    old.backup(new)
                    rows = list(new.execute('SELECT signature, data FROM photos'))
                    for sig, raw in rows:
                        data = json.loads(raw)
                        for path_key in ('preview', 'thumb'):
                            raw_val = data.get(path_key)
                            if raw_val:
                                p_old = Path(raw_val).resolve()
                                if p_old.is_relative_to(source):
                                    data[path_key] = str(destination / p_old.relative_to(source))
                        new.execute(
                            'UPDATE photos SET data=? WHERE signature=?',
                            (json.dumps(data, ensure_ascii=False), sig),
                        )
                    if new.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                        raise OSError('迁移后的目录库校验失败。')

            prefs = stage / 'preferences.json'
            if prefs.is_file():
                data = json.loads(prefs.read_text('utf-8'))
                for key in ('detector', 'classifier'):
                    raw_val = data.get(key, '')
                    if raw_val:
                        p = Path(raw_val)
                        if p.is_absolute() and p.resolve().is_relative_to(source):
                            data[key] = str(destination / p.resolve().relative_to(source))
                prefs.write_text(json.dumps(data, ensure_ascii=False, indent=2), 'utf-8')

        if destination.exists():
            destination.rmdir()  # Fails safely if another process populated it.
        _rename_with_retry(stage, destination)
        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
