# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read and write Vortex files as Arrow data.

A scan reads only the requested columns and rows, and streams the file splits
with several in flight. Local files are memory-mapped. S3 and GCS files use
Vortex's native object store, with the credentials of the fsspec filesystem.
Other remote files use fsspec.

The footer of each opened file is cached, so input files must not change
while a process reads them. Set ``VORTEX_MAX_THREADS`` to limit the Vortex
worker pool.
"""

from __future__ import annotations

import functools
import itertools
import os
import tempfile
import threading
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from fsspec.core import url_to_fs
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from types import ModuleType

    from fsspec import AbstractFileSystem

VORTEX_EXTENSION = ".vortex"

#: The number of splits in flight for a local file.
LOCAL_SCAN_CONCURRENCY = 8

#: The number of splits in flight for a remote file.
REMOTE_SCAN_CONCURRENCY = 32

_LOCAL_PROTOCOLS = frozenset({"file", "local"})

_S3_PROTOCOLS = frozenset({"s3", "s3a"})

_GCS_PROTOCOLS = frozenset({"gs", "gcs"})

#: The number of file footers that each process keeps.
_FOOTER_CACHE_SIZE = 256

_footer_cache: OrderedDict[tuple[frozenset[str], str], Any] = OrderedDict()
_footer_cache_lock = threading.Lock()


class VortexScan:
    """A scan of one Vortex file. Iterate it once to get batches in file order.

    Create it with :func:`open_vortex_scan`.
    """

    def __init__(  # noqa: PLR0913
        self,
        *,
        file: Any,  # noqa: ANN401
        reader: _FsspecReader | None,
        schema: pa.Schema,
        split_indices: list[Any],
        num_rows: int,
        limit: int | None,
        predicate: Any,  # noqa: ANN401
        concurrency: int,
    ) -> None:
        self._file = file
        self._reader = reader
        self._schema = schema
        self._split_indices = split_indices
        self._num_rows = num_rows
        self._limit = limit
        self._predicate = predicate
        self._concurrency = concurrency

    @property
    def schema(self) -> pa.Schema:
        """The Arrow schema of the batches."""
        return self._schema

    @property
    def num_rows(self) -> int:
        """The number of rows that the scan selects before the predicate."""
        return self._num_rows

    def __iter__(self) -> Iterator[pa.RecordBatch]:
        remaining = self._limit
        if remaining is not None and remaining <= 0:
            return

        pool = ThreadPoolExecutor(max_workers=self._concurrency, thread_name_prefix="vortex-scan")
        pending: deque[Future[pa.RecordBatch]] = deque()
        splits = iter(self._split_indices)

        try:
            for indices in itertools.islice(splits, self._concurrency):
                pending.append(pool.submit(self._read_split, indices, remaining))

            while pending:
                batch = self._result(pending.popleft())

                indices = next(splits, None)
                if indices is not None:
                    pending.append(pool.submit(self._read_split, indices, remaining))

                if remaining is not None:
                    batch = batch.slice(0, remaining)
                    remaining -= batch.num_rows

                if batch.num_rows:
                    yield batch

                if remaining == 0:
                    return

        finally:
            # Cancel the splits that did not start.
            pool.shutdown(wait=True, cancel_futures=True)

    def to_table(self) -> pa.Table:
        """Read all selected rows into one Arrow table."""
        return pa.Table.from_batches(list(self), schema=self._schema)

    def _read_split(self, indices: Any, limit: int | None) -> pa.RecordBatch:  # noqa: ANN401
        """Read and export the selected rows of one split."""
        scan = self._file.scan(
            list(self._schema.names),
            expr=self._predicate,
            indices=indices,
            limit=limit,
        )

        array = scan.to_arrow_array(arrow_type=pa.struct(self._schema), combine_chunks=True)
        return pa.RecordBatch.from_struct_array(array)

    def _result(self, future: Future[pa.RecordBatch]) -> pa.RecordBatch:
        try:
            return future.result()
        except Exception:
            # Vortex's native bridge keeps only the text of a Python IO error.
            if self._reader is not None and self._reader.error is not None:
                raise self._reader.error from None
            raise


def open_vortex_scan(  # noqa: PLR0913
    path: str,
    *,
    storage_options: Mapping[str, Any] | None = None,
    columns: Sequence[str] | None = None,
    row_range: tuple[int, int] | None = None,
    row_modulus: int | None = None,
    row_remainder: int | None = None,
    limit: int | None = None,
    predicate: Any = None,  # noqa: ANN401
    min_byte_lengths: Mapping[str, int] | None = None,
    concurrency: int | None = None,
    view_types: bool = False,
) -> VortexScan:
    """Open a Vortex file and prepare a scan of it.

    Args:
        path: Path or URL of the file.
        storage_options: Options for the fsspec filesystem of ``path``.
        columns: The columns to read. ``None`` reads all columns.
        row_range: Read only the rows in ``[start, stop)``.
        row_modulus: With ``row_remainder``, read only the rows where
            ``row_index % row_modulus == row_remainder``.
        row_remainder: See ``row_modulus``.
        limit: The maximum number of rows to read, after the row selection and
            the predicate.
        predicate: A ``vortex.expr`` expression. The scan reads only the rows
            where it is true. Its columns do not need to be in ``columns``.
        min_byte_lengths: Read only the rows where each named string or binary
            column is not null and has at least this number of bytes.
        concurrency: The number of splits in flight. ``None`` uses a default
            for local or remote files.
        view_types: Return Arrow string and binary view types. When False,
            return large string and large binary types.
    """
    if concurrency is not None and concurrency < 1:
        msg = f"concurrency must be at least 1, got {concurrency}"
        raise ValueError(msg)

    if (row_modulus is None) != (row_remainder is None):
        msg = "row_modulus and row_remainder must be given together"
        raise ValueError(msg)

    if row_modulus is not None and not 0 <= row_remainder < row_modulus:
        msg = f"row_remainder must be in [0, {row_modulus}), got {row_remainder}"
        raise ValueError(msg)

    vortex = require_vortex()
    fs, fs_path = url_to_fs(path, **dict(storage_options or {}))
    file, reader = _open(vortex, fs_path, fs)

    if concurrency is None:
        is_local = bool(_protocols(fs) & _LOCAL_PROTOCOLS)
        concurrency = LOCAL_SCAN_CONCURRENCY if is_local else REMOTE_SCAN_CONCURRENCY

    schema = _export_schema(file, columns, view_types=view_types)
    split_indices, num_rows = _split_indices(vortex, file, row_range, row_modulus, row_remainder)

    predicate = _combine_predicates(vortex, predicate, min_byte_lengths)

    return VortexScan(
        file=file,
        reader=reader,
        schema=schema,
        split_indices=split_indices,
        num_rows=num_rows,
        limit=limit,
        predicate=predicate,
        concurrency=concurrency,
    )


def read_vortex_table(  # noqa: PLR0913
    paths: Sequence[str],
    *,
    storage_options: Mapping[str, Any] | None = None,
    columns: Sequence[str] | None = None,
    predicate: Any = None,  # noqa: ANN401
    concurrency: int | None = None,
    view_types: bool = False,
) -> pa.Table:
    """Read Vortex files into one Arrow table, in the order of ``paths``.

    The arguments have the same meaning as in :func:`open_vortex_scan`.
    """
    tables = []
    for path in paths:
        scan = open_vortex_scan(
            path,
            storage_options=storage_options,
            columns=columns,
            predicate=predicate,
            concurrency=concurrency,
            view_types=view_types,
        )
        tables.append(scan.to_table())

    if not tables:
        msg = "read_vortex_table needs at least one path"
        raise ValueError(msg)

    return pa.concat_tables(tables, promote_options="permissive")


def write_vortex_table(
    table: pa.Table,
    path: str,
    *,
    storage_options: Mapping[str, Any] | None = None,
    compact: bool = False,
) -> None:
    """Write an Arrow table to a Vortex file.

    Args:
        table: The data to write.
        path: Path or URL of the file.
        storage_options: Options for the fsspec filesystem of ``path``.
        compact: Use stronger compression. The file is smaller, and writes are
            slower.
    """
    vortex = require_vortex()
    fs, fs_path = url_to_fs(path, **dict(storage_options or {}))
    protocols = _protocols(fs)

    def write(target: str, store: Any = None) -> None:  # noqa: ANN401
        if compact:
            vortex.io.VortexWriteOptions.compact().write(table, target, store=store)
        else:
            vortex.io.write(table, target, store=store)

    if protocols & _LOCAL_PROTOCOLS:
        fs.makedirs(fs._parent(fs_path), exist_ok=True)
        write(fs_path)
        return

    if protocols & (_S3_PROTOCOLS | _GCS_PROTOCOLS):
        store, key = _native_store(fs_path, fs, protocols)
        if store is not None:
            write(key, store)
            return

    # Other filesystems: write a local file, then upload it.
    with tempfile.TemporaryDirectory(prefix="curator-vortex-") as tmp_dir:
        local_path = os.path.join(tmp_dir, "data" + VORTEX_EXTENSION)
        write(local_path)
        fs.put_file(local_path, fs_path)


def set_vortex_worker_threads(threads: int) -> None:
    """Size the Vortex worker pool of this process to ``threads``, at least one thread.

    The ``VORTEX_MAX_THREADS`` environment variable, when set, has priority.
    """
    if os.environ.get("VORTEX_MAX_THREADS"):
        return

    vortex = require_vortex()
    threads = max(1, threads)

    # A new pool is expensive, so keep the pool if it already has the correct size.
    if vortex.worker_threads() != threads:
        vortex.set_worker_threads(threads)


def require_vortex() -> ModuleType:
    """Return the Vortex module, or tell the user how to install it."""
    try:
        import vortex
    except ImportError as exc:
        msg = 'Vortex files require vortex-data>=0.90.0; install it with: pip install "nemo-curator[vortex]"'
        raise ImportError(msg) from exc

    # Older releases cannot export a scan into a requested Arrow schema.
    if not hasattr(getattr(vortex, "ArrayIterator", None), "to_arrow_array"):
        msg = 'Vortex files require vortex-data>=0.90.0; upgrade it with: pip install -U "nemo-curator[vortex]"'
        raise ImportError(msg)

    return vortex


def _split_indices(
    vortex: ModuleType,
    file: Any,  # noqa: ANN401
    row_range: tuple[int, int] | None,
    row_modulus: int | None,
    row_remainder: int | None,
) -> tuple[list[Any], int]:
    """Return the row indices to read in each split, and their total count."""
    range_start, range_stop = row_range if row_range is not None else (0, None)
    step = row_modulus or 1

    split_indices = []
    num_rows = 0
    for split_start, split_stop in file.splits():
        start = max(split_start, range_start)
        stop = split_stop if range_stop is None else min(split_stop, range_stop)

        # The first row of this shard at or after start.
        if row_modulus is not None:
            start += (row_remainder - start) % row_modulus

        selected = range(start, stop, step)
        if selected:
            split_indices.append(vortex.Array.from_range(selected))
            num_rows += len(selected)

    return split_indices, num_rows


def _combine_predicates(
    vortex: ModuleType,
    predicate: Any,  # noqa: ANN401
    min_byte_lengths: Mapping[str, int] | None,
) -> Any:  # noqa: ANN401
    """Return one Vortex expression for the predicate and the length limits."""
    from vortex import expr as ve

    terms = [] if predicate is None else [predicate]
    for name, min_length in (min_byte_lengths or {}).items():
        terms.append(ve.byte_length(ve.column(name)) >= ve.literal(vortex.uint(64), int(min_length)))

    if not terms:
        return None

    return ve.and_collect(terms) if len(terms) > 1 else terms[0]


def _open(vortex: ModuleType, path: str, fs: AbstractFileSystem) -> tuple[Any, _FsspecReader | None]:
    """Open ``path`` with the fastest IO path that ``fs`` permits."""
    protocols = _protocols(fs)
    cache_key = (protocols, path)
    footer = _cached_footer(cache_key)

    try:
        file, reader = _open_uncached(vortex, path, fs, protocols, footer)
    except Exception:
        if footer is None:
            raise

        # The cached footer is stale.
        _forget_footer(cache_key)
        file, reader = _open_uncached(vortex, path, fs, protocols, None)

    if footer is None:
        _remember_footer(cache_key, file.footer)

    return file, reader


def _open_uncached(
    vortex: ModuleType,
    path: str,
    fs: AbstractFileSystem,
    protocols: frozenset[str],
    footer: Any | None,  # noqa: ANN401
) -> tuple[Any, _FsspecReader | None]:
    if protocols & _LOCAL_PROTOCOLS:
        return vortex.open(path, memory_map=True, footer=footer), None

    if protocols & (_S3_PROTOCOLS | _GCS_PROTOCOLS):
        store, key = _native_store(path, fs, protocols)
        if store is not None:
            try:
                return vortex.open(key, store=store, footer=footer, without_segment_cache=True), None
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Native Vortex open failed for {path}, using fsspec: {exc}")

    reader = _FsspecReader(fs=fs, path=path, file_size=int(fs.size(path)))
    try:
        return vortex.open_readable(reader, footer=footer, without_segment_cache=True), reader
    except Exception:
        # Vortex's native bridge keeps only the text of a Python IO error.
        if reader.error is not None:
            raise reader.error from None
        raise


def _cached_footer(key: tuple[frozenset[str], str]) -> Any | None:  # noqa: ANN401
    with _footer_cache_lock:
        footer = _footer_cache.get(key)
        if footer is not None:
            _footer_cache.move_to_end(key)
        return footer


def _remember_footer(key: tuple[frozenset[str], str], footer: Any) -> None:  # noqa: ANN401
    with _footer_cache_lock:
        _footer_cache[key] = footer
        _footer_cache.move_to_end(key)
        while len(_footer_cache) > _FOOTER_CACHE_SIZE:
            _footer_cache.popitem(last=False)


def _forget_footer(key: tuple[frozenset[str], str]) -> None:
    with _footer_cache_lock:
        _footer_cache.pop(key, None)


def _protocols(fs: AbstractFileSystem) -> frozenset[str]:
    if isinstance(fs.protocol, str):
        return frozenset({fs.protocol})

    return frozenset(fs.protocol)


def _export_schema(file: Any, columns: Sequence[str] | None, *, view_types: bool) -> pa.Schema:  # noqa: ANN401
    """Return the Arrow schema of the requested columns."""
    file_type = file.dtype.to_arrow_type()
    if not view_types:
        file_type = _plain_type(file_type)

    if not pa.types.is_struct(file_type):
        msg = f"Vortex files must hold a struct of columns, got {file_type}"
        raise ValueError(msg)

    fields = list(file_type)
    if columns is not None:
        missing = [name for name in columns if file_type.get_field_index(name) < 0]
        if missing:
            msg = f"Columns {missing} are not in the Vortex file"
            raise KeyError(msg)

        fields = [file_type.field(name) for name in columns]

    return pa.schema(fields)


def _plain_type(kind: pa.DataType) -> pa.DataType:
    """Replace Arrow view types with their large, non-view equivalents."""
    if pa.types.is_struct(kind):
        return pa.struct([f.with_type(_plain_type(f.type)) for f in kind])

    if pa.types.is_string_view(kind) or pa.types.is_string(kind):
        return pa.large_string()

    if pa.types.is_binary_view(kind) or pa.types.is_binary(kind):
        return pa.large_binary()

    if (
        pa.types.is_list(kind)
        or pa.types.is_large_list(kind)
        or pa.types.is_list_view(kind)
        or pa.types.is_large_list_view(kind)
    ):
        return pa.large_list(kind.value_field.with_type(_plain_type(kind.value_type)))

    if pa.types.is_fixed_size_list(kind):
        value_field = kind.value_field.with_type(_plain_type(kind.value_type))
        return pa.list_(value_field, kind.list_size)

    return kind


# =============================================================================
# Native object stores
# =============================================================================


def _native_store(
    path: str,
    fs: AbstractFileSystem,
    protocols: frozenset[str],
) -> tuple[Any | None, str]:
    """Return a native object store for ``path`` and the key in it, or None."""
    bucket, _, key = fs._strip_protocol(path).partition("/")

    try:
        if protocols & _S3_PROTOCOLS:
            return _s3_store(bucket, _S3Settings.from_fs(fs)), key

        return _gcs_store_for(bucket, fs), key

    except Exception as exc:  # noqa: BLE001
        logger.debug(f"No native Vortex store for {path}, using fsspec: {exc}")
        return None, key


@dataclass(frozen=True)
class _S3Settings:
    """The S3 settings of an fsspec filesystem."""

    profile: str | None
    key: str | None
    secret: str | None
    token: str | None
    anon: bool
    endpoint_url: str | None
    region: str | None
    requester_pays: bool

    @classmethod
    def from_fs(cls, fs: AbstractFileSystem) -> _S3Settings:
        client_kwargs = getattr(fs, "client_kwargs", None) or {}
        fs_kwargs = getattr(fs, "kwargs", None) or {}

        return cls(
            profile=fs_kwargs.get("profile"),
            key=getattr(fs, "key", None),
            secret=getattr(fs, "secret", None),
            token=getattr(fs, "token", None),
            anon=bool(getattr(fs, "anon", False)),
            endpoint_url=getattr(fs, "endpoint_url", None) or client_kwargs.get("endpoint_url"),
            region=client_kwargs.get("region_name"),
            requester_pays=bool(getattr(fs, "req_kw", {}).get("RequestPayer")),
        )


@functools.lru_cache(maxsize=64)
def _s3_store(bucket: str, settings: _S3Settings) -> Any:  # noqa: ANN401
    """Create a native S3 store, once for each bucket and settings."""
    import botocore.session
    from vortex.store import from_url

    session = botocore.session.Session(profile=settings.profile)

    config: dict[str, Any] = {}
    if settings.endpoint_url:
        config["endpoint"] = settings.endpoint_url
        config["virtual_hosted_style_request"] = False

        # Local S3 servers, such as MinIO, often use plain HTTP.
        if settings.endpoint_url.startswith("http://"):
            config["client_options"] = {"allow_http": True}

    if settings.requester_pays:
        config["request_payer"] = True

    region = settings.region or _bucket_region(session, bucket, settings.endpoint_url)
    if region:
        config["region"] = region

    url = f"s3://{bucket}"

    if settings.anon:
        return from_url(url, skip_signature=True, **config)

    if settings.key and settings.secret:
        config["access_key_id"] = settings.key
        config["secret_access_key"] = settings.secret

        # The native store does not accept a None token.
        if settings.token:
            config["session_token"] = settings.token

        return from_url(url, **config)

    credentials = session.get_credentials()
    if credentials is None:
        msg = "botocore found no AWS credentials"
        raise RuntimeError(msg)

    return from_url(url, credential_provider=_BotocoreCredentials(credentials), **config)


def _bucket_region(session: Any, bucket: str, endpoint_url: str | None) -> str | None:  # noqa: ANN401
    """Return the region of ``bucket``."""
    if endpoint_url:
        return session.get_config_variable("region")

    client = session.create_client("s3", region_name="us-east-1")
    try:
        response = client.head_bucket(Bucket=bucket)
        headers = response["ResponseMetadata"]["HTTPHeaders"]
    except client.exceptions.ClientError as exc:
        # Error responses also have the region header.
        headers = exc.response.get("ResponseMetadata", {}).get("HTTPHeaders", {})

    return headers.get("x-amz-bucket-region") or session.get_config_variable("region")


@dataclass(frozen=True)
class _BotocoreCredentials:
    """Give the native store botocore credentials."""

    credentials: Any

    def __call__(self) -> dict[str, Any]:
        frozen = self.credentials.get_frozen_credentials()

        # Ask again in five minutes, to get refreshed credentials.
        return {
            "access_key_id": frozen.access_key,
            "secret_access_key": frozen.secret_key,
            "token": frozen.token,
            "expires_at": datetime.now(UTC) + timedelta(minutes=5),
        }


def _gcs_store_for(bucket: str, fs: AbstractFileSystem) -> Any:  # noqa: ANN401
    """Return the native GCS store for ``bucket``."""
    gcs_credentials = fs.credentials

    if gcs_credentials.method == "anon":
        return _gcs_store(bucket, None)

    return _gcs_store(bucket, gcs_credentials.credentials)


@functools.lru_cache(maxsize=64)
def _gcs_store(bucket: str, credentials: Any | None) -> Any:  # noqa: ANN401
    """Create a native GCS store. ``None`` credentials make anonymous requests."""
    from vortex.store import from_url

    url = f"gs://{bucket}"

    if credentials is None:
        return from_url(url, skip_signature=True)

    return from_url(url, credential_provider=_GoogleCredentials(credentials))


@dataclass(frozen=True)
class _GoogleCredentials:
    """Give the native store a Google access token."""

    credentials: Any

    def __call__(self) -> dict[str, Any]:
        import google.auth.transport.requests

        if not self.credentials.valid:
            self.credentials.refresh(google.auth.transport.requests.Request())

        expiry = self.credentials.expiry
        if expiry is not None and expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=UTC)

        return {"token": self.credentials.token, "expires_at": expiry}


# =============================================================================
# fsspec fallback
# =============================================================================


@dataclass(slots=True)
class _FsspecReader:
    """Adapt an fsspec filesystem to Vortex's ``ReadBytesAt`` protocol."""

    fs: AbstractFileSystem
    path: str
    file_size: int
    error: Exception | None = field(default=None, init=False)

    def size(self) -> int:
        """Return the file size."""
        return self.file_size

    def read_at(self, offset: int, length: int) -> bytes:
        """Read ``length`` bytes that start at ``offset``."""
        # Some object stores reject empty range requests.
        if length == 0:
            return b""

        try:
            return self.fs.cat_file(self.path, start=offset, end=offset + length)
        except Exception as exc:
            self.error = exc
            raise
