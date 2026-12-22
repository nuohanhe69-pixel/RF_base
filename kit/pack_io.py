"""Shared zero-pickle binary shard I/O, SQLite reward store, echo 4-bit codec,
and manifest SHA-256 generator/verifier for the RFWorld Colab P0/P1 kit.

Compatible with Python 3.9+ and fork/spawn PyTorch DataLoader workers.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

PACK_FORMAT_VERSION = "rfworld_pack_v1"
PACK_MAGIC = b"RFWPACK1"

REWARD_PROTOCOL = "rfworld_e7435529_batch1024_yaml_ep5"
NUM_ANCHORS = 1024
ANCHOR_BYTES = NUM_ANCHORS * 4  # 4096 B per float32[1024]
REWARD_DB_COLUMNS: Tuple[str, ...] = ("nc", "dac", "ep", "ttc", "comfort", "ddc", "score")
SIM_REWARD_KEYS: Tuple[str, ...] = ("nc", "dac", "ep", "ttc", "comfort")
ROW_PAYLOAD_BYTES = len(REWARD_DB_COLUMNS) * ANCHOR_BYTES  # 28672 B per token

RFWORLD_RAW_TO_SHORT_SCORE_KEY: Dict[str, str] = {
    "no_at_fault_collisions": "nc",
    "drivable_area_compliance": "dac",
    "ego_progress": "ep",
    "time_to_collision_within_bound": "ttc",
    "comfort": "comfort",
    "driving_direction_compliance": "ddc",
    "score": "score",
}
SHORT_TO_RFWORLD_RAW_SCORE_KEY: Dict[str, str] = {
    v: k for k, v in RFWORLD_RAW_TO_SHORT_SCORE_KEY.items()
}

# Canonical field schemas matching the Shared Data Package Contract.
FIELD_SCHEMAS: Dict[str, Dict[str, Tuple[str, Tuple[int, ...]]]] = {
    "features": {
        "camera_feature": ("uint8", (256, 1024, 3)),
        "lidar_feature": ("uint8", (4, 1, 256, 256)),
        "ego_poses": ("float32", (4, 3)),
        "status_feature": ("float32", (4, 8)),
    },
    "trajectories": {
        "trajectory": ("float32", (1, 8, 3)),
    },
    "semantic": {
        "bev_semantic_map": ("uint8", (9, 128, 256)),
        "fut_valid_mask": ("uint8", (8,)),
        "fut_valid_ratio": ("float32", (8,)),
    },
    "echo": {
        "echo_4bit": ("uint8", (9, 16384)),
        "rel_poses": ("float32", (9, 4, 4)),
        "timestamps_us": ("int64", (9,)),
        "readable_mask": ("uint8", (9,)),
    },
}

REQUIRED_MANIFEST_KEYS: Tuple[str, ...] = (
    "version",
    "package_type",
    "created_utc",
    "anchor_sha256",
    "split_sha256",
    "train_count",
    "val_count",
    "fields",
    "files",
)


# ---------------------------------------------------------------------------
# Generic hashing, atomic file & token-list helpers
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Union[str, Path], data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_json(path: Union[str, Path], obj: Any, indent: int = 2) -> None:
    payload = (json.dumps(obj, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")
    atomic_write_bytes(path, payload)


def load_token_list(path: Union[str, Path], allow_empty: bool = False) -> List[str]:
    p = Path(path)
    tokens = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(tokens, list):
        raise ValueError(f"Expected JSON array of token strings in {p}")
    if not allow_empty and not tokens:
        raise ValueError(f"Token list is empty in {p}")
    seen = set()
    for t in tokens:
        if not isinstance(t, str) or not t or t != t.strip():
            raise ValueError(f"Invalid token {t!r} in {p}")
        if t in seen:
            raise ValueError(f"Duplicate token {t!r} in {p}")
        seen.add(t)
    return tokens


def save_token_list(path: Union[str, Path], tokens: Sequence[str], allow_empty: bool = False) -> str:
    tok_list = list(tokens)
    if not allow_empty and not tok_list:
        raise ValueError("Refusing to write empty token list")
    seen = set()
    for t in tok_list:
        if not isinstance(t, str) or not t or t != t.strip():
            raise ValueError(f"Invalid token {t!r}")
        if t in seen:
            raise ValueError(f"Duplicate token {t!r}")
        seen.add(t)
    payload = (json.dumps(tok_list, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    atomic_write_bytes(path, payload)
    return sha256_bytes(payload)


def compute_split_sha256(train_tokens: Sequence[str], val_tokens: Sequence[str]) -> str:
    canonical = json.dumps(
        {"train": list(train_tokens), "val": list(val_tokens)},
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256_bytes(canonical)


def _canonical_dtype_name(dt: np.dtype) -> str:
    dt = np.dtype(dt)
    if dt.hasobject or dt == np.dtype("O"):
        raise ValueError("Zero-pickle pack format forbids object dtype")
    return dt.newbyteorder("=").name


def _little_endian_dtype(dtype_name: str) -> np.dtype:
    dt = np.dtype(dtype_name)
    if dt.hasobject or dt == np.dtype("O"):
        raise ValueError(f"Forbidden object dtype: {dtype_name}")
    if dt.itemsize > 1:
        return dt.newbyteorder("<")
    return dt


def _as_little_endian_bytes(arr: np.ndarray) -> Tuple[bytes, str, List[int]]:
    a = np.asarray(arr)
    if a.dtype.hasobject or a.dtype == np.dtype("O"):
        raise ValueError("Zero-pickle pack format forbids object dtype")
    name = _canonical_dtype_name(a.dtype)
    le_dt = _little_endian_dtype(name)
    a_le = np.ascontiguousarray(a, dtype=le_dt)
    return a_le.tobytes(), name, [int(d) for d in a_le.shape]


def index_path_for(pack_path: Union[str, Path]) -> Path:
    p = Path(pack_path)
    if p.suffix == ".pack":
        return p.with_suffix(".idx.json")
    return Path(f"{p}.idx.json")


def _resolve_schema(
    schema: Optional[Union[str, Mapping[str, Tuple[str, Tuple[int, ...]]]]]
) -> Optional[Dict[str, Tuple[str, Tuple[int, ...]]]]:
    if schema is None:
        return None
    if isinstance(schema, str):
        if schema not in FIELD_SCHEMAS:
            raise ValueError(f"Unknown pack schema {schema!r}; expected one of {sorted(FIELD_SCHEMAS)}")
        return dict(FIELD_SCHEMAS[schema])
    return {k: (str(v[0]), tuple(int(d) for d in v[1])) for k, v in schema.items()}


# ---------------------------------------------------------------------------
# Zero-pickle binary .pack shard Writer / Reader / Multi-shard set
# ---------------------------------------------------------------------------


class PackWriter:
    """Atomic zero-pickle binary shard writer paired with an O(1) .idx.json index."""

    def __init__(
        self,
        pack_path: Union[str, Path],
        schema: Optional[Union[str, Mapping[str, Tuple[str, Tuple[int, ...]]]]] = None,
        overwrite: bool = False,
    ) -> None:
        self.pack_path = Path(pack_path)
        self.idx_path = index_path_for(self.pack_path)
        self.schema = _resolve_schema(schema)
        if not overwrite and (self.pack_path.exists() or self.idx_path.exists()):
            raise FileExistsError(f"Pack shard already exists: {self.pack_path}")

        self.pack_path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_pack = self.pack_path.with_name(f".{self.pack_path.name}.{uuid.uuid4().hex}.tmp")
        self._fh = self._tmp_pack.open("wb")
        self._hasher = hashlib.sha256()
        self._fh.write(PACK_MAGIC)
        self._hasher.update(PACK_MAGIC)
        self._offset = len(PACK_MAGIC)
        self._tokens: Dict[str, Dict[str, Any]] = {}
        self._closed = False
        self._aborted = False

    @property
    def current_bytes(self) -> int:
        return self._offset

    @property
    def token_count(self) -> int:
        return len(self._tokens)

    def add(self, token: str, fields: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        if self._closed:
            raise RuntimeError("PackWriter is already closed")
        if not isinstance(token, str) or not token or token != token.strip():
            raise ValueError(f"Invalid token: {token!r}")
        if token in self._tokens:
            raise ValueError(f"Duplicate token in pack shard {self.pack_path.name}: {token}")
        if not fields:
            raise ValueError("Cannot write empty field dict")

        if self.schema is not None:
            expected_keys = set(self.schema)
            actual_keys = set(fields)
            if actual_keys != expected_keys:
                raise ValueError(
                    f"Schema mismatch for token {token}: expected keys {sorted(expected_keys)}, "
                    f"got {sorted(actual_keys)}"
                )
            ordered_names = list(self.schema.keys())
        else:
            ordered_names = sorted(fields.keys())

        rec_offset = self._offset
        field_meta: Dict[str, Dict[str, Any]] = {}
        rel_offset = 0

        for name in ordered_names:
            raw_arr = fields[name]
            raw_bytes, dtype_name, shape = _as_little_endian_bytes(raw_arr)
            if self.schema is not None:
                exp_dtype, exp_shape = self.schema[name]
                if dtype_name != exp_dtype or tuple(shape) != exp_shape:
                    raise ValueError(
                        f"Field {name!r} for token {token} expected ({exp_dtype}, {exp_shape}), "
                        f"got ({dtype_name}, {tuple(shape)})"
                    )
            self._fh.write(raw_bytes)
            self._hasher.update(raw_bytes)
            nbytes = len(raw_bytes)
            field_meta[name] = {
                "offset": rel_offset,
                "nbytes": nbytes,
                "shape": shape,
                "dtype": dtype_name,
            }
            rel_offset += nbytes

        self._offset += rel_offset
        entry = {"offset": rec_offset, "nbytes": rel_offset, "fields": field_meta}
        self._tokens[token] = entry
        return entry

    def abort(self) -> None:
        if not self._closed:
            self._aborted = True
            self._closed = True
            try:
                self._fh.close()
            finally:
                self._tmp_pack.unlink(missing_ok=True)

    def close(self) -> Dict[str, Any]:
        if self._closed:
            return {}
        self._closed = True
        try:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            os.replace(self._tmp_pack, self.pack_path)
        except BaseException:
            try:
                self._fh.close()
            except Exception:
                pass
            self._tmp_pack.unlink(missing_ok=True)
            raise

        idx_doc = {
            "version": PACK_FORMAT_VERSION,
            "pack_file": self.pack_path.name,
            "pack_bytes": self._offset,
            "pack_sha256": self._hasher.hexdigest(),
            "token_count": len(self._tokens),
            "tokens": self._tokens,
        }
        atomic_write_json(self.idx_path, idx_doc, indent=2)
        return idx_doc

    def __enter__(self) -> "PackWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()


class ShardedPackWriter:
    """Rolls records into ~max_shard_bytes .pack shards atomically."""

    def __init__(
        self,
        output_dir: Union[str, Path],
        prefix: str = "shard",
        max_shard_bytes: int = 768 * 1024 * 1024,
        schema: Optional[Union[str, Mapping[str, Tuple[str, Tuple[int, ...]]]]] = None,
        start_index: int = 0,
        overwrite: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_shard_bytes = int(max_shard_bytes)
        if self.max_shard_bytes <= 0:
            raise ValueError("max_shard_bytes must be positive")
        self.schema = _resolve_schema(schema)
        self.overwrite = overwrite
        self._shard_idx = int(start_index)
        self._writer: Optional[PackWriter] = None
        self._seen_tokens: set = set()
        self.written_shards: List[Path] = []
        self._closed = False

    def _open_next(self) -> PackWriter:
        pack_path = self.output_dir / f"{self.prefix}_{self._shard_idx:04d}.pack"
        self._shard_idx += 1
        self._writer = PackWriter(pack_path, schema=self.schema, overwrite=self.overwrite)
        return self._writer

    def add(self, token: str, fields: Mapping[str, np.ndarray]) -> None:
        if self._closed:
            raise RuntimeError("ShardedPackWriter is closed")
        if token in self._seen_tokens:
            raise ValueError(f"Duplicate token across shards: {token}")
        if self._writer is None:
            self._open_next()
        assert self._writer is not None
        if self._writer.token_count > 0 and self._writer.current_bytes >= self.max_shard_bytes:
            self._flush_current()
            self._open_next()
        assert self._writer is not None
        self._writer.add(token, fields)
        self._seen_tokens.add(token)

    def _flush_current(self) -> None:
        if self._writer is not None:
            pack_path = self._writer.pack_path
            self._writer.close()
            self.written_shards.append(pack_path)
            self._writer = None

    def close(self) -> List[Path]:
        if not self._closed:
            self._closed = True
            self._flush_current()
        return list(self.written_shards)

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            if self._writer is not None:
                self._writer.abort()
                self._writer = None

    def __enter__(self) -> "ShardedPackWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()


class PackReader:
    """Zero-pickle O(1) seek/pread reader for a single .pack + .idx.json pair.

    Fork/spawn safe: opens per-PID read-only file descriptors lazily and uses
    os.pread so concurrent workers never corrupt file offsets.
    """

    def __init__(self, pack_path: Union[str, Path], verify_magic: bool = True) -> None:
        self.pack_path = Path(pack_path).resolve()
        self.idx_path = index_path_for(self.pack_path)
        if not self.pack_path.is_file():
            raise FileNotFoundError(f"Pack file not found: {self.pack_path}")
        if not self.idx_path.is_file():
            raise FileNotFoundError(f"Pack index not found: {self.idx_path}")

        raw_idx = json.loads(self.idx_path.read_text(encoding="utf-8-sig"))
        if isinstance(raw_idx, dict) and "tokens" in raw_idx and isinstance(raw_idx["tokens"], dict):
            self.meta: Dict[str, Any] = {k: v for k, v in raw_idx.items() if k != "tokens"}
            self._tokens: Dict[str, Dict[str, Any]] = raw_idx["tokens"]
        elif isinstance(raw_idx, dict):
            self.meta = {}
            self._tokens = raw_idx
        else:
            raise ValueError(f"Malformed index JSON in {self.idx_path}")

        actual_size = self.pack_path.stat().st_size
        expected_size = self.meta.get("pack_bytes")
        if expected_size is not None and int(expected_size) != actual_size:
            raise ValueError(
                f"Pack byte-size mismatch for {self.pack_path.name}: "
                f"index says {expected_size}, disk has {actual_size}"
            )
        if verify_magic:
            with self.pack_path.open("rb") as f:
                magic = f.read(len(PACK_MAGIC))
            if magic != PACK_MAGIC:
                raise ValueError(f"Invalid pack magic header in {self.pack_path}: {magic!r}")

        self._fd: Optional[int] = None
        self._pid: Optional[int] = None

    def _get_fd(self) -> int:
        pid = os.getpid()
        if self._fd is None or self._pid != pid:
            if self._fd is not None and self._pid == pid:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
            self._fd = os.open(str(self.pack_path), os.O_RDONLY)
            self._pid = pid
        return self._fd

    def _pread_exact(self, offset: int, nbytes: int) -> bytes:
        fd = self._get_fd()
        if hasattr(os, "pread"):
            buf = os.pread(fd, nbytes, offset)
        else:
            os.lseek(fd, offset, os.SEEK_SET)
            buf = os.read(fd, nbytes)
        if len(buf) != nbytes:
            raise EOFError(
                f"Short read in {self.pack_path.name} at offset={offset}: "
                f"expected {nbytes} B, got {len(buf)} B"
            )
        return buf

    @property
    def tokens(self) -> List[str]:
        return list(self._tokens.keys())

    def __len__(self) -> int:
        return len(self._tokens)

    def __contains__(self, token: object) -> bool:
        return isinstance(token, str) and token in self._tokens

    def has_token(self, token: str) -> bool:
        return token in self._tokens

    def get_meta(self, token: str) -> Dict[str, Any]:
        return self._tokens[token]

    def read(
        self, token: str, fields: Optional[Sequence[str]] = None
    ) -> Dict[str, np.ndarray]:
        rec = self._tokens[token]
        rec_offset = int(rec["offset"])
        rec_nbytes = int(rec["nbytes"])
        rec_fields: Dict[str, Dict[str, Any]] = rec["fields"]

        out: Dict[str, np.ndarray] = {}
        if fields is None:
            blob = self._pread_exact(rec_offset, rec_nbytes)
            mv = memoryview(blob)
            for name, fm in rec_fields.items():
                f_off = int(fm["offset"])
                dt_name = str(fm["dtype"])
                shape = tuple(int(d) for d in fm["shape"])
                le_dt = _little_endian_dtype(dt_name)
                f_nbytes = int(fm.get("nbytes", int(np.prod(shape)) * le_dt.itemsize))
                arr = np.frombuffer(mv[f_off : f_off + f_nbytes], dtype=le_dt).reshape(shape)
                out[name] = np.array(arr, dtype=np.dtype(dt_name), copy=True)
            return out

        for name in fields:
            fm = rec_fields[name]
            f_off = int(fm["offset"])
            dt_name = str(fm["dtype"])
            shape = tuple(int(d) for d in fm["shape"])
            le_dt = _little_endian_dtype(dt_name)
            f_nbytes = int(fm.get("nbytes", int(np.prod(shape)) * le_dt.itemsize))
            blob = self._pread_exact(rec_offset + f_off, f_nbytes)
            arr = np.frombuffer(blob, dtype=le_dt).reshape(shape)
            out[name] = np.array(arr, dtype=np.dtype(dt_name), copy=True)
        return out

    def read_field(self, token: str, field: str) -> np.ndarray:
        return self.read(token, fields=(field,))[field]

    def verify_sha256(self) -> bool:
        expected = self.meta.get("pack_sha256")
        if not expected:
            return True
        return sha256_file(self.pack_path) == expected

    def close(self) -> None:
        if self._fd is not None and self._pid == os.getpid():
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd = None
        self._pid = None

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_fd"] = None
        state["_pid"] = None
        return state

    def __enter__(self) -> "PackReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class PackShardSet:
    """Unified O(1) reader over a directory or list of .pack shards."""

    def __init__(
        self,
        source: Union[str, Path, Sequence[Union[str, Path]]],
        pattern: str = "*.pack",
        verify_magic: bool = True,
    ) -> None:
        if isinstance(source, (str, Path)):
            root = Path(source)
            if not root.is_dir():
                raise FileNotFoundError(f"Shard directory not found: {root}")
            paths = sorted(root.glob(pattern))
        else:
            paths = [Path(p) for p in source]

        if not paths:
            raise FileNotFoundError(f"No .pack shards found for {source!r} (pattern={pattern!r})")

        self._readers: List[PackReader] = []
        self._token_to_shard: Dict[str, int] = {}
        for idx, p in enumerate(paths):
            reader = PackReader(p, verify_magic=verify_magic)
            for tok in reader.tokens:
                if tok in self._token_to_shard:
                    prev = self._readers[self._token_to_shard[tok]].pack_path.name
                    raise ValueError(
                        f"Duplicate token {tok!r} across shards {prev} and {reader.pack_path.name}"
                    )
                self._token_to_shard[tok] = idx
            self._readers.append(reader)

    @property
    def shard_paths(self) -> List[Path]:
        return [r.pack_path for r in self._readers]

    @property
    def tokens(self) -> List[str]:
        return list(self._token_to_shard.keys())

    def __len__(self) -> int:
        return len(self._token_to_shard)

    def __contains__(self, token: object) -> bool:
        return isinstance(token, str) and token in self._token_to_shard

    def has_token(self, token: str) -> bool:
        return token in self._token_to_shard

    def read(
        self, token: str, fields: Optional[Sequence[str]] = None
    ) -> Dict[str, np.ndarray]:
        shard_idx = self._token_to_shard[token]
        return self._readers[shard_idx].read(token, fields=fields)

    def read_field(self, token: str, field: str) -> np.ndarray:
        shard_idx = self._token_to_shard[token]
        return self._readers[shard_idx].read_field(token, field)

    def close(self) -> None:
        for r in self._readers:
            r.close()

    def __enter__(self) -> "PackShardSet":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# SQLite reward store (pdm_scores_1024.sqlite)
# ---------------------------------------------------------------------------


def _normalize_score_dict(scores: Mapping[str, Any]) -> Dict[str, bytes]:
    short_map: Dict[str, Any] = {}
    for k, v in scores.items():
        short_k = RFWORLD_RAW_TO_SHORT_SCORE_KEY.get(k, k)
        if short_k in short_map:
            raise ValueError(f"Duplicate score key after normalization: {k!r} -> {short_k!r}")
        short_map[short_k] = v

    missing = [col for col in REWARD_DB_COLUMNS if col not in short_map]
    extra = [col for col in short_map if col not in REWARD_DB_COLUMNS]
    if missing or extra:
        raise ValueError(f"Reward score keys mismatch: missing={missing}, extra={extra}")

    blobs: Dict[str, bytes] = {}
    for col in REWARD_DB_COLUMNS:
        arr = np.asarray(short_map[col], dtype=np.dtype("<f4"))
        if arr.shape != (NUM_ANCHORS,):
            raise ValueError(f"Reward field {col!r} expected shape ({NUM_ANCHORS},), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Reward field {col!r} contains non-finite values")
        raw = np.ascontiguousarray(arr, dtype=np.dtype("<f4")).tobytes()
        if len(raw) != ANCHOR_BYTES:
            raise ValueError(f"Reward field {col!r} expected {ANCHOR_BYTES} B, got {len(raw)} B")
        blobs[col] = raw
    return blobs


class SQLiteRewardWriter:
    """Writes per-token 1,024-anchor PDM rewards to SQLite with UNIQUE(token)."""

    def __init__(
        self,
        db_path: Union[str, Path],
        anchor_sha256: str,
        protocol_version: str = REWARD_PROTOCOL,
        extra_meta: Optional[Mapping[str, str]] = None,
        overwrite: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and self.db_path.exists():
            self.db_path.unlink()
            for suffix in ("-wal", "-shm", "-journal"):
                sidecar = Path(str(self.db_path) + suffix)
                sidecar.unlink(missing_ok=True)

        self.anchor_sha256 = str(anchor_sha256)
        self.protocol_version = str(protocol_version)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pdm_scores (
                token TEXT PRIMARY KEY,
                nc BLOB NOT NULL,
                dac BLOB NOT NULL,
                ep BLOB NOT NULL,
                ttc BLOB NOT NULL,
                comfort BLOB NOT NULL,
                ddc BLOB NOT NULL,
                score BLOB NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        meta_rows = {
            "anchor_sha256": self.anchor_sha256,
            "protocol_version": self.protocol_version,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "num_anchors": str(NUM_ANCHORS),
        }
        if extra_meta:
            for k, v in extra_meta.items():
                meta_rows[str(k)] = str(v)
        self._conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            list(meta_rows.items()),
        )
        self._conn.commit()
        self._closed = False

    def add_token(self, token: str, scores: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("SQLiteRewardWriter is closed")
        if not isinstance(token, str) or not token or token != token.strip():
            raise ValueError(f"Invalid token: {token!r}")
        blobs = _normalize_score_dict(scores)
        self._conn.execute(
            """
            INSERT INTO pdm_scores(token, nc, dac, ep, ttc, comfort, ddc, score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                token,
                sqlite3.Binary(blobs["nc"]),
                sqlite3.Binary(blobs["dac"]),
                sqlite3.Binary(blobs["ep"]),
                sqlite3.Binary(blobs["ttc"]),
                sqlite3.Binary(blobs["comfort"]),
                sqlite3.Binary(blobs["ddc"]),
                sqlite3.Binary(blobs["score"]),
            ),
        )

    def add_many(self, items: Iterable[Tuple[str, Mapping[str, Any]]]) -> int:
        count = 0
        for token, scores in items:
            self.add_token(token, scores)
            count += 1
        return count

    def commit(self) -> None:
        if not self._closed:
            self._conn.commit()

    def close(self) -> int:
        if self._closed:
            return 0
        self._closed = True
        try:
            cur = self._conn.execute("SELECT COUNT(*) FROM pdm_scores")
            total = int(cur.fetchone()[0])
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                ("token_count", str(total)),
            )
            self._conn.commit()
            # Flush WAL into main DB file and switch to DELETE so only one file is needed.
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.execute("PRAGMA journal_mode=DELETE")
            self._conn.commit()
        finally:
            self._conn.close()
        return total

    def __enter__(self) -> "SQLiteRewardWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            try:
                self._conn.rollback()
            finally:
                self._closed = True
                self._conn.close()
        else:
            self.close()


class SQLiteRewardReader:
    """Per-worker read-only SQLite reward reader.

    Opens with SQLite URI `mode=ro` lazily per OS PID so PyTorch DataLoader
    workers never share mutable connections or lock Drive/filesystem caches.
    """

    def __init__(self, db_path: Union[str, Path]) -> None:
        self.db_path = Path(db_path).resolve()
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Reward SQLite file not found: {self.db_path}")
        self._conn: Optional[sqlite3.Connection] = None
        self._pid: Optional[int] = None

    def _get_conn(self) -> sqlite3.Connection:
        pid = os.getpid()
        if self._conn is None or self._pid != pid:
            encoded = urllib.parse.quote(str(self.db_path), safe="/:")
            uri = f"file:{encoded}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.execute("PRAGMA query_only=ON")
            self._conn = conn
            self._pid = pid
        return self._conn

    def meta(self) -> Dict[str, str]:
        cur = self._get_conn().execute("SELECT key, value FROM meta")
        return {str(k): str(v) for k, v in cur.fetchall()}

    def count(self) -> int:
        cur = self._get_conn().execute("SELECT COUNT(*) FROM pdm_scores")
        return int(cur.fetchone()[0])

    def __len__(self) -> int:
        return self.count()

    def tokens(self) -> List[str]:
        cur = self._get_conn().execute("SELECT token FROM pdm_scores ORDER BY rowid")
        return [str(row[0]) for row in cur.fetchall()]

    def __contains__(self, token: object) -> bool:
        if not isinstance(token, str):
            return False
        cur = self._get_conn().execute("SELECT 1 FROM pdm_scores WHERE token = ? LIMIT 1", (token,))
        return cur.fetchone() is not None

    @staticmethod
    def _decode_blob(blob: Union[bytes, memoryview], col: str) -> np.ndarray:
        if len(blob) != ANCHOR_BYTES:
            raise ValueError(f"Corrupt blob for {col!r}: expected {ANCHOR_BYTES} B, got {len(blob)} B")
        arr = np.frombuffer(blob, dtype=np.dtype("<f4"))
        return np.array(arr, dtype=np.float32, copy=True)

    def get_all_scores(self, token: str) -> Dict[str, np.ndarray]:
        cur = self._get_conn().execute(
            "SELECT nc, dac, ep, ttc, comfort, ddc, score FROM pdm_scores WHERE token = ?",
            (token,),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"Token not found in {self.db_path.name}: {token}")
        return {col: self._decode_blob(row[i], col) for i, col in enumerate(REWARD_DB_COLUMNS)}

    def get_sim_reward(self, token: str) -> np.ndarray:
        """Returns float32[1, 5, 1024] in exact [NC, DAC, EP, TTC, Comfort] order."""
        cur = self._get_conn().execute(
            "SELECT nc, dac, ep, ttc, comfort FROM pdm_scores WHERE token = ?",
            (token,),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"Token not found in {self.db_path.name}: {token}")
        stacked = np.stack(
            [self._decode_blob(row[i], SIM_REWARD_KEYS[i]) for i in range(5)],
            axis=0,
        )  # [5, 1024]
        return stacked[np.newaxis, :, :].astype(np.float32, copy=False)  # [1, 5, 1024]

    def verify_integrity(
        self,
        expected_tokens: Optional[Sequence[str]] = None,
        expected_anchor_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        conn = self._get_conn()
        integrity_rows = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        if integrity_rows != ["ok"]:
            raise RuntimeError(f"SQLite integrity_check failed for {self.db_path}: {integrity_rows}")

        meta_dict = self.meta()
        for req_key in ("anchor_sha256", "protocol_version", "token_count"):
            if req_key not in meta_dict or not meta_dict[req_key]:
                raise RuntimeError(f"Missing required meta key {req_key!r} in {self.db_path}")

        if expected_anchor_sha256 is not None and meta_dict["anchor_sha256"] != expected_anchor_sha256:
            raise RuntimeError(
                f"anchor_sha256 mismatch in {self.db_path}: "
                f"expected {expected_anchor_sha256}, got {meta_dict['anchor_sha256']}"
            )

        found_tokens: List[str] = []
        cur = conn.execute(
            "SELECT token, nc, dac, ep, ttc, comfort, ddc, score FROM pdm_scores"
        )
        for row in cur:
            tok = str(row[0])
            found_tokens.append(tok)
            for idx, col in enumerate(REWARD_DB_COLUMNS):
                arr = self._decode_blob(row[idx + 1], col)
                if not np.isfinite(arr).all():
                    raise RuntimeError(f"Non-finite reward in {self.db_path} for token {tok} col {col}")

        if int(meta_dict["token_count"]) != len(found_tokens):
            raise RuntimeError(
                f"meta.token_count={meta_dict['token_count']} != actual rows {len(found_tokens)}"
            )

        if expected_tokens is not None:
            exp_set = set(expected_tokens)
            got_set = set(found_tokens)
            missing = exp_set - got_set
            extra = got_set - exp_set
            if missing or extra:
                raise RuntimeError(
                    f"Reward DB token set mismatch: missing={len(missing)} {sorted(missing)[:3]}, "
                    f"extra={len(extra)} {sorted(extra)[:3]}"
                )

        return {
            "db_path": str(self.db_path),
            "integrity": "ok",
            "token_count": len(found_tokens),
            "meta": meta_dict,
        }

    def close(self) -> None:
        if self._conn is not None and self._pid == os.getpid():
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
        self._conn = None
        self._pid = None

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_conn"] = None
        state["_pid"] = None
        return state

    def __enter__(self) -> "SQLiteRewardReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def merge_reward_sqlite_shards(
    shard_dbs: Sequence[Union[str, Path]],
    output_db: Union[str, Path],
    expected_tokens: Optional[Sequence[str]] = None,
    expected_anchor_sha256: Optional[str] = None,
    protocol_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge independent SQLite reward shards locally with strict UNIQUE(token)
    enforcement, atomic replace, and standalone read-only integrity audit.
    """
    if not shard_dbs:
        raise ValueError("No shard SQLite files supplied to merge")

    output_path = Path(output_db)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")

    anchor_sha = expected_anchor_sha256
    proto = protocol_version
    total_rows = 0

    try:
        # Read metadata first and validate compatibility across all shards.
        resolved_shards = [Path(p).resolve() for p in shard_dbs]
        for sp in resolved_shards:
            with SQLiteRewardReader(sp) as reader:
                m = reader.meta()
                s_anchor = m.get("anchor_sha256", "")
                s_proto = m.get("protocol_version", "")
                if anchor_sha is None:
                    anchor_sha = s_anchor
                elif s_anchor != anchor_sha:
                    raise ValueError(
                        f"Anchor SHA mismatch in shard {sp.name}: {s_anchor} != {anchor_sha}"
                    )
                if proto is None:
                    proto = s_proto
                elif s_proto != proto:
                    raise ValueError(
                        f"Protocol mismatch in shard {sp.name}: {s_proto} != {proto}"
                    )

        if not anchor_sha:
            raise ValueError("anchor_sha256 could not be determined from shards")
        if not proto:
            proto = REWARD_PROTOCOL

        with SQLiteRewardWriter(
            tmp_path,
            anchor_sha256=anchor_sha,
            protocol_version=proto,
            extra_meta={"merged_shards": str(len(resolved_shards))},
            overwrite=True,
        ) as writer:
            for sp in resolved_shards:
                with SQLiteRewardReader(sp) as reader:
                    conn = reader._get_conn()
                    cur = conn.execute(
                        "SELECT token, nc, dac, ep, ttc, comfort, ddc, score FROM pdm_scores"
                    )
                    for row in cur:
                        tok = str(row[0])
                        # Re-validate blobs on merge and enforce UNIQUE(token) via INSERT.
                        scores = {
                            col: SQLiteRewardReader._decode_blob(row[i + 1], col)
                            for i, col in enumerate(REWARD_DB_COLUMNS)
                        }
                        writer.add_token(tok, scores)
                        total_rows += 1
                    writer.commit()

        # Clean any stray sidecars before atomic move.
        for suffix in ("-wal", "-shm", "-journal"):
            Path(str(tmp_path) + suffix).unlink(missing_ok=True)
        os.replace(tmp_path, output_path)
    finally:
        tmp_path.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm", "-journal"):
            Path(str(tmp_path) + suffix).unlink(missing_ok=True)

    # Read-only audit from the final main DB file alone.
    with SQLiteRewardReader(output_path) as ro_reader:
        audit = ro_reader.verify_integrity(
            expected_tokens=expected_tokens,
            expected_anchor_sha256=anchor_sha,
        )
    audit["merged_shards"] = len(shard_dbs)
    audit["db_bytes"] = output_path.stat().st_size
    audit["db_sha256"] = sha256_file(output_path)
    return audit


# ---------------------------------------------------------------------------
# Echo 4-bit codec & rasterization (exact match with 核验回波缓存.py)
# ---------------------------------------------------------------------------


def pack_echo_4bit(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Pack [128, 256] high/low counts (capped at 2) into uint8[16384].

    Exact bit-for-bit match with 核验回波缓存.py:pack(high, low).
    """
    h = np.minimum(high, 2).astype(np.uint8).ravel()
    l = np.minimum(low, 2).astype(np.uint8).ravel()
    if h.size != 128 * 256 or l.size != 128 * 256:
        raise ValueError(f"Expected 128x256 (32768) grids, got high={h.size}, low={l.size}")
    code = h | (l << 2)
    return (code[::2] | (code[1::2] << 4)).astype(np.uint8)


def unpack_echo_4bit(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack uint8[16384] into (high, low) each uint8[128, 256] in {0, 1, 2}.

    Exact bit-for-bit match with 核验回波缓存.py:unpack(data).
    """
    arr = np.asarray(data, dtype=np.uint8)
    if arr.shape != (16384,):
        raise ValueError(f"Expected shape (16384,), got {arr.shape}")
    code = np.stack((arr & 15, arr >> 4), axis=1).reshape(128, 256)
    return (code & 3).astype(np.uint8), (code >> 2).astype(np.uint8)


def coarsen_echo_counts(count: np.ndarray) -> np.ndarray:
    """Coarsen [128, 256] (0.25m) counts to [64, 128] (0.5m) capped at 2.

    Exact bit-for-bit match with 核验回波缓存.py:coarsen(count).
    """
    arr = np.asarray(count)
    if arr.shape != (128, 256):
        raise ValueError(f"Expected shape (128, 256), got {arr.shape}")
    return np.minimum(2, arr.reshape(64, 2, 128, 2).sum(axis=(1, 3))).astype(np.uint8)


def compute_echo_ego_mask(to_ref: np.ndarray, resolution: float = 0.25) -> np.ndarray:
    """Recompute ego vehicle exclusion mask at a given resolution from a 4x4 pose.

    Exact match with 世界模型监督_第二轮/surface_targets.py and 核验回波缓存.py.
    """
    T = np.asarray(to_ref, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform, got {T.shape}")
    H, W = int(round(32.0 / resolution)), int(round(64.0 / resolution))
    x, y = np.mgrid[0:H, 0:W]
    centers = np.stack([(x + 0.5) * resolution, (y + 0.5) * resolution - 32.0], axis=-1)
    local = (centers - T[:2, 3]) @ np.linalg.inv(T[:2, :2]).T
    pad = resolution / np.sqrt(2.0)
    self_mask = (
        (local[..., 0] >= -1.127 - pad)
        & (local[..., 0] <= 4.049 + pad)
        & (np.abs(local[..., 1]) <= 1.1485 + pad)
    )
    return self_mask


def count_echo_points(
    points_xyz: np.ndarray, to_ref: np.ndarray, resolution: float = 0.25
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify height in scan 3D ego frame, transform points into ref frame, and bin.

    Never rotates 2D rasterized counts; always transforms raw 3D points.
    Returns (high_count, low_count, self_mask).
    """
    p = np.asarray(points_xyz, dtype=np.float64)
    T = np.asarray(to_ref, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or T.shape != (4, 4):
        raise ValueError(f"Invalid shapes: points={p.shape}, to_ref={T.shape}")
    H, W = int(round(32.0 / resolution)), int(round(64.0 / resolution))
    p = p[np.isfinite(p).all(axis=1)]
    h = p[:, 2]
    high = (h > 0.20) & (h < 2.0)
    low = (h >= -0.60) & (h <= 0.0)
    q = p @ T[:2, :3].T + T[:2, 3]
    rc = np.floor((q + np.array([0.0, 32.0])) / resolution).astype(np.int64)
    inside = (rc[:, 0] >= 0) & (rc[:, 0] < H) & (rc[:, 1] >= 0) & (rc[:, 1] < W)
    address = rc[:, 0] * W + rc[:, 1]

    def _count(mask: np.ndarray) -> np.ndarray:
        return np.bincount(address[mask & inside], minlength=H * W).reshape(H, W)

    return _count(high), _count(low), compute_echo_ego_mask(T, resolution=resolution)


def echo_observed_state_strict(
    counts: Tuple[np.ndarray, np.ndarray, np.ndarray], threshold: int = 2
) -> np.ndarray:
    """Exact match with 世界模型监督_第二轮/surface_targets.py:observed_state."""
    high, low, self_mask = counts
    target = np.full(high.shape, -1, dtype=np.int8)
    target[(high >= threshold) & (low < threshold)] = 1
    target[(low >= threshold) & (high == 0)] = 0
    target[self_mask] = -1
    return target


def echo_high_evidence_relaxed(
    counts: Tuple[np.ndarray, np.ndarray, np.ndarray], threshold: int = 2
) -> np.ndarray:
    """Exact match with 世界模型监督_第三轮/return_evidence.py:high_evidence."""
    high, low, ego = counts
    states = np.full_like(high, -1, dtype=np.int8)
    states[(low >= threshold) & (high == 0)] = 0
    states[high >= threshold] = 1
    states[ego] = -1
    return states


# ---------------------------------------------------------------------------
# Manifest generation and verification
# ---------------------------------------------------------------------------


def default_fields_metadata() -> Dict[str, Dict[str, Dict[str, Any]]]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for domain, schema in FIELD_SCHEMAS.items():
        out[domain] = {
            fname: {"dtype": dt, "shape": list(shape)} for fname, (dt, shape) in schema.items()
        }
    out["pdm_scores_sqlite"] = {
        col: {"dtype": "float32", "shape": [NUM_ANCHORS], "bytes": ANCHOR_BYTES}
        for col in REWARD_DB_COLUMNS
    }
    return out


def generate_manifest(
    package_root: Union[str, Path],
    package_type: str,
    version: str,
    anchor_sha256: str,
    fields: Optional[Dict[str, Any]] = None,
    split_sha256: Optional[str] = None,
    train_count: Optional[int] = None,
    val_count: Optional[int] = None,
    exclude_relpaths: Sequence[str] = ("manifest.json",),
) -> Dict[str, Any]:
    """Generate and atomically write manifest.json for pilot/, core/, or echo/."""
    root = Path(package_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Package root does not exist: {root}")
    if package_type not in ("pilot", "core", "echo"):
        raise ValueError(f"Unexpected package_type {package_type!r}; expected pilot|core|echo")

    splits_dir = root / "splits"
    train_file = splits_dir / "train_tokens.json"
    val_file = splits_dir / "val_tokens.json"
    if train_file.is_file() and val_file.is_file():
        tr_tokens = load_token_list(train_file, allow_empty=True)
        va_tokens = load_token_list(val_file, allow_empty=True)
        computed_split_sha = compute_split_sha256(tr_tokens, va_tokens)
        if split_sha256 is not None and split_sha256 != computed_split_sha:
            raise ValueError("Supplied split_sha256 does not match splits/{train,val}_tokens.json")
        split_sha256 = computed_split_sha
        train_count = len(tr_tokens) if train_count is None else int(train_count)
        val_count = len(va_tokens) if val_count is None else int(val_count)
    else:
        if split_sha256 is None or train_count is None or val_count is None:
            raise ValueError(
                "splits/train_tokens.json & val_tokens.json missing and explicit "
                "split_sha256/train_count/val_count not provided"
            )

    excluded = {Path(p).as_posix() for p in exclude_relpaths}
    files_list: List[Dict[str, Any]] = []
    for fpath in sorted(root.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(root).as_posix()
        if rel in excluded or fpath.name.endswith(".tmp") or fpath.name.startswith("."):
            continue
        files_list.append(
            {
                "relpath": rel,
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }
        )

    manifest: Dict[str, Any] = {
        "version": str(version),
        "package_type": str(package_type),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "anchor_sha256": str(anchor_sha256),
        "split_sha256": str(split_sha256),
        "train_count": int(train_count),
        "val_count": int(val_count),
        "fields": fields if fields is not None else default_fields_metadata(),
        "files": files_list,
    }
    atomic_write_json(root / "manifest.json", manifest, indent=2)
    return manifest


def verify_manifest(
    package_root: Union[str, Path],
    manifest_path: Optional[Union[str, Path]] = None,
    check_extra_files: bool = True,
) -> Dict[str, Any]:
    """Verify manifest.json completeness, exact bytes, SHA-256, and split hash."""
    root = Path(package_root).resolve()
    mpath = Path(manifest_path).resolve() if manifest_path is not None else (root / "manifest.json")
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest not found: {mpath}")

    manifest = json.loads(mpath.read_text(encoding="utf-8-sig"))
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            raise ValueError(f"Manifest missing required key {key!r}: {mpath}")

    files = manifest["files"]
    if not isinstance(files, list):
        raise ValueError(f"Manifest 'files' must be a list: {mpath}")

    listed_rels = set()
    total_bytes = 0
    for entry in files:
        rel = str(entry["relpath"])
        exp_bytes = int(entry["bytes"])
        exp_sha = str(entry["sha256"])
        if rel in listed_rels:
            raise ValueError(f"Duplicate relpath in manifest: {rel}")
        listed_rels.add(rel)

        fpath = root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Manifest file missing: {rel}")
        act_bytes = fpath.stat().st_size
        if act_bytes != exp_bytes:
            raise ValueError(f"Byte mismatch for {rel}: expected {exp_bytes}, got {act_bytes}")
        act_sha = sha256_file(fpath)
        if act_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {exp_sha}, got {act_sha}")
        total_bytes += act_bytes

    if check_extra_files:
        disk_rels = {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp")
        }
        disk_rels.discard(mpath.relative_to(root).as_posix() if mpath.is_relative_to(root) else "manifest.json")
        extra = sorted(disk_rels - listed_rels)
        if extra:
            raise ValueError(f"Untracked files present in package root: {extra[:5]}")

    train_file = root / "splits" / "train_tokens.json"
    val_file = root / "splits" / "val_tokens.json"
    if train_file.is_file() and val_file.is_file():
        tr_tokens = load_token_list(train_file, allow_empty=True)
        va_tokens = load_token_list(val_file, allow_empty=True)
        if len(tr_tokens) != int(manifest["train_count"]):
            raise ValueError(
                f"train_count mismatch: manifest={manifest['train_count']}, disk={len(tr_tokens)}"
            )
        if len(va_tokens) != int(manifest["val_count"]):
            raise ValueError(
                f"val_count mismatch: manifest={manifest['val_count']}, disk={len(va_tokens)}"
            )
        act_split_sha = compute_split_sha256(tr_tokens, va_tokens)
        if act_split_sha != manifest["split_sha256"]:
            raise ValueError(
                f"split_sha256 mismatch: manifest={manifest['split_sha256']}, disk={act_split_sha}"
            )

    return {
        "manifest_path": str(mpath),
        "package_type": manifest["package_type"],
        "version": manifest["version"],
        "verified_files": len(files),
        "total_bytes": total_bytes,
        "train_count": manifest["train_count"],
        "val_count": manifest["val_count"],
    }


# ---------------------------------------------------------------------------
# Upstream archive layout resolvers (nuPlan maps & OpenScene trainval metadata)
# ---------------------------------------------------------------------------


def resolve_nuplan_maps_root(
    data_root: Union[str, Path],
    map_version: str = "nuplan-maps-v1.0",
) -> Path:
    """Resolve the exact directory containing `<map_version>.json` for GPKGMapsDB.

    Upstream `nuplan-maps-v1.1.zip` extracts `nuplan-maps-v1.0/nuplan-maps-v1.0.json`,
    and `GPKGMapsDB(map_root, "nuplan-maps-v1.0")` looks for `{map_root}/nuplan-maps-v1.0.json`.
    Checks in priority order:
      1. `<data_root>/maps/nuplan-maps-v1.0.json`
      2. `<data_root>/maps/nuplan-maps-v1.0/nuplan-maps-v1.0.json`
      3. `<data_root>/nuplan-maps-v1.0/nuplan-maps-v1.0.json`
      4. `<data_root>/nuplan-maps-v1.0.json`
    Falls back to `<data_root>/maps` if none exist yet.
    """
    root = Path(data_root).resolve()
    marker = f"{map_version}.json"
    candidates = (
        root / "maps",
        root / "maps" / map_version,
        root / map_version,
        root,
    )
    for cand in candidates:
        if (cand / marker).is_file():
            return cand.resolve()
    return (root / "maps").resolve()


def resolve_trainval_meta_dir(data_root: Union[str, Path]) -> Path:
    """Resolve the trainval metadata `.pkl` directory across canonical & raw archive layouts.

    Upstream `openscene_metadata_trainval.tgz` extracts `openscene-v1.1/meta_datas/trainval/*.pkl`.
    Checks in priority order (preferring a directory that contains `*.pkl` files):
      1. `<data_root>/navsim_logs/trainval`
      2. `<data_root>/openscene-v1.1/meta_datas/trainval`
      3. `<data_root>/meta/openscene-v1.1/meta_datas/trainval`
      4. `<data_root>/meta_datas/trainval`
    Falls back to `<data_root>/navsim_logs/trainval` if none exist yet.
    """
    root = Path(data_root).resolve()
    candidates = (
        root / "navsim_logs" / "trainval",
        root / "openscene-v1.1" / "meta_datas" / "trainval",
        root / "meta" / "openscene-v1.1" / "meta_datas" / "trainval",
        root / "meta_datas" / "trainval",
    )
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.pkl")):
            return cand.resolve()
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    return (root / "navsim_logs" / "trainval").resolve()

