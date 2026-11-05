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

import os
from collections.abc import Iterator
from pathlib import Path

import fsspec
import pyarrow as pa
import pytest
from fsspec.implementations.memory import MemoryFileSystem

from nemo_curator.utils import vortex as vortex_utils
from nemo_curator.utils.vortex import open_vortex_scan, read_vortex_table, write_vortex_table

vx = pytest.importorskip("vortex")
ve = pytest.importorskip("vortex.expr")

# Vortex splits a file every 65536 rows. Use more rows to get several splits.
MANY_ROWS = 150_000


@pytest.fixture(autouse=True)
def _clear_caches() -> Iterator[None]:
    vortex_utils._footer_cache.clear()
    yield
    vortex_utils._footer_cache.clear()
    MemoryFileSystem.store.clear()


def _write(path: Path, table: pa.Table) -> str:
    vx.io.write(table, str(path))
    return str(path)


def _ids(scan: vortex_utils.VortexScan) -> list[int]:
    return [i for batch in scan for i in batch.column("id").to_pylist()]


def _id_table(n: int) -> pa.Table:
    return pa.table({"id": list(range(n)), "text": ["x" * (i % 5) for i in range(n)]})


def test_projection_reads_only_requested_columns(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", pa.table({"a": [1, 2], "b": ["x", "y"], "c": [0.5, 1.5]}))

    table = open_vortex_scan(path, columns=["c", "a"]).to_table()

    assert table.column_names == ["c", "a"]
    assert table.to_pylist() == [{"c": 0.5, "a": 1}, {"c": 1.5, "a": 2}]


def test_missing_column_raises_key_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", pa.table({"a": [1]}))

    with pytest.raises(KeyError, match="missing"):
        open_vortex_scan(path, columns=["a", "missing"])


def test_default_types_are_plain_arrow_types(tmp_path: Path) -> None:
    table = pa.table(
        {
            "text": ["a", None],
            "blob": [b"x", b"yy"],
            "messages": [[{"role": "user", "content": "q"}], []],
        }
    )
    path = _write(tmp_path / "data.vortex", table)

    schema = open_vortex_scan(path).to_table().schema

    assert schema.field("text").type == pa.large_string()
    assert schema.field("blob").type == pa.large_binary()
    assert schema.field("messages").type == pa.large_list(
        pa.struct([("role", pa.large_string()), ("content", pa.large_string())])
    )


def test_view_types_keep_vortex_arrow_types(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", pa.table({"text": ["a", "b"]}))

    table = open_vortex_scan(path, view_types=True).to_table()

    assert table.schema.field("text").type == pa.string_view()


@pytest.mark.parametrize("concurrency", [1, 3, 16])
def test_split_scan_keeps_file_order(tmp_path: Path, concurrency: int) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(MANY_ROWS))

    scan = open_vortex_scan(path, columns=["id"], concurrency=concurrency)

    assert _ids(scan) == list(range(MANY_ROWS))
    assert scan.num_rows == MANY_ROWS


@pytest.mark.parametrize(("start", "stop"), [(0, 10), (65530, 65540), (70000, MANY_ROWS), (5, 5), (100, 2_000_000)])
def test_row_range_selects_rows_across_splits(tmp_path: Path, start: int, stop: int) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(MANY_ROWS))

    scan = open_vortex_scan(path, columns=["id"], row_range=(start, stop))

    expected = list(range(start, min(stop, MANY_ROWS)))
    assert _ids(scan) == expected
    assert scan.num_rows == len(expected)


@pytest.mark.parametrize("modulus", [1, 3, 7])
def test_row_partition_is_disjoint_and_complete(tmp_path: Path, modulus: int) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(MANY_ROWS))

    shards = [
        _ids(open_vortex_scan(path, columns=["id"], row_modulus=modulus, row_remainder=r)) for r in range(modulus)
    ]

    for remainder, shard in enumerate(shards):
        assert all(i % modulus == remainder for i in shard)
    assert sorted(i for shard in shards for i in shard) == list(range(MANY_ROWS))


def test_row_partition_needs_both_arguments(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(3))

    with pytest.raises(ValueError, match="together"):
        open_vortex_scan(path, row_modulus=2)

    with pytest.raises(ValueError, match="row_remainder"):
        open_vortex_scan(path, row_modulus=2, row_remainder=2)


@pytest.mark.parametrize("limit", [0, 1, 65535, 65536, 65537, MANY_ROWS, MANY_ROWS + 1])
def test_limit_across_splits(tmp_path: Path, limit: int) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(MANY_ROWS))

    assert _ids(open_vortex_scan(path, columns=["id"], limit=limit)) == list(range(min(limit, MANY_ROWS)))


def test_predicate_and_min_byte_lengths_combine(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(MANY_ROWS))

    scan = open_vortex_scan(
        path,
        columns=["id"],
        predicate=ve.column("id") >= 100_000,
        min_byte_lengths={"text": 3},
        row_modulus=3,
        row_remainder=2,
        limit=5_000,
    )

    expected = [i for i in range(100_000, MANY_ROWS) if i % 3 == 2 and i % 5 >= 3][:5_000]
    assert _ids(scan) == expected


def test_min_byte_lengths_drop_null_values(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", pa.table({"a": ["xx", "xxxx", None, "xxxxx"]}))

    rows = open_vortex_scan(path, min_byte_lengths={"a": 3}).to_table().to_pylist()

    assert rows == [{"a": "xxxx"}, {"a": "xxxxx"}]


def test_concurrency_must_be_positive(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(3))

    with pytest.raises(ValueError, match="concurrency"):
        open_vortex_scan(path, concurrency=0)


def test_stopping_early_releases_the_scan(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(MANY_ROWS))

    batches = iter(open_vortex_scan(path, concurrency=2))
    first = next(batches)
    batches.close()

    assert first.column("id")[0].as_py() == 0


def test_read_vortex_table_concatenates_files_in_order(tmp_path: Path) -> None:
    first = _write(tmp_path / "a.vortex", pa.table({"id": [0, 1], "text": ["a", "b"]}))
    second = _write(tmp_path / "b.vortex", pa.table({"id": [2], "text": ["c"]}))

    table = read_vortex_table([second, first], columns=["id"])

    assert table.column("id").to_pylist() == [2, 0, 1]


def test_read_vortex_table_needs_a_path() -> None:
    with pytest.raises(ValueError, match="at least one path"):
        read_vortex_table([])


def test_remote_filesystem_reads_through_fsspec(tmp_path: Path) -> None:
    local = _write(tmp_path / "data.vortex", _id_table(MANY_ROWS))
    fsspec.filesystem("memory").pipe_file("/remote/data.vortex", Path(local).read_bytes())

    scan = open_vortex_scan("memory://remote/data.vortex", columns=["id"], row_range=(10, 20))

    assert _ids(scan) == list(range(10, 20))
    assert scan._concurrency == vortex_utils.REMOTE_SCAN_CONCURRENCY


def test_remote_io_error_is_raised_to_caller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Random text does not compress, so the data is larger than the first read of the file.
    table = pa.table({"text": [os.urandom(32).hex() for _ in range(MANY_ROWS)]})
    local = _write(tmp_path / "data.vortex", table)
    memory = fsspec.filesystem("memory")
    memory.pipe_file("/remote/data.vortex", Path(local).read_bytes())

    scan = open_vortex_scan("memory://remote/data.vortex")

    def fail(*_args: object, **_kwargs: object) -> bytes:
        msg = "bucket gone"
        raise PermissionError(msg)

    monkeypatch.setattr(MemoryFileSystem, "cat_file", fail)
    vortex_utils._footer_cache.clear()

    with pytest.raises(PermissionError, match="bucket gone"):
        scan.to_table()


def test_local_files_use_local_concurrency(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(3))

    assert open_vortex_scan(path)._concurrency == vortex_utils.LOCAL_SCAN_CONCURRENCY


def test_second_open_reuses_the_footer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(3))
    footers = []

    real_open = vx.open

    def spy_open(*args: object, **kwargs: object) -> object:
        footers.append(kwargs.get("footer"))
        return real_open(*args, **kwargs)

    monkeypatch.setattr(vx, "open", spy_open)

    open_vortex_scan(path)
    open_vortex_scan(path)

    assert footers[0] is None
    assert footers[1] is not None
    assert len(vortex_utils._footer_cache) == 1


def test_stale_footer_is_dropped_when_the_file_changes(tmp_path: Path) -> None:
    path = _write(tmp_path / "data.vortex", _id_table(3))
    assert open_vortex_scan(path).num_rows == 3

    _write(tmp_path / "data.vortex", pa.table({"other": ["a", "b", "c", "d", "e", "f", "g"] * 1000}))
    vortex_utils._footer_cache[next(iter(vortex_utils._footer_cache))] = object()

    assert open_vortex_scan(path).num_rows == 7000


@pytest.mark.parametrize("compact", [False, True])
def test_write_round_trips_local_files(tmp_path: Path, compact: bool) -> None:
    table = pa.table({"id": [1, 2, 3], "text": ["a", None, "c"], "score": [0.1, 0.2, 0.3]})
    path = str(tmp_path / "nested" / "dir" / "out.vortex")

    write_vortex_table(table, path, compact=compact)

    assert read_vortex_table([path]).to_pylist() == table.to_pylist()


def test_write_round_trips_through_fsspec() -> None:
    table = pa.table({"id": list(range(1000)), "text": [f"doc-{i}" for i in range(1000)]})

    write_vortex_table(table, "memory://bucket/out.vortex")

    assert read_vortex_table(["memory://bucket/out.vortex"]).to_pylist() == table.to_pylist()


def test_s3_settings_come_from_fsspec_filesystem() -> None:
    s3fs = pytest.importorskip("s3fs")

    fs = s3fs.S3FileSystem(
        profile="research",
        endpoint_url="http://localhost:9000",
        client_kwargs={"region_name": "eu-west-1"},
        requester_pays=True,
        skip_instance_cache=True,
    )

    settings = vortex_utils._S3Settings.from_fs(fs)

    assert settings.profile == "research"
    assert settings.endpoint_url == "http://localhost:9000"
    assert settings.region == "eu-west-1"
    assert settings.requester_pays
    assert not settings.anon


def test_native_store_failure_falls_back_to_fsspec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s3fs = pytest.importorskip("s3fs")

    local = _write(tmp_path / "data.vortex", _id_table(10))
    memory = fsspec.filesystem("memory")
    memory.pipe_file("/bucket/data.vortex", Path(local).read_bytes())

    def no_store(*_args: object) -> object:
        msg = "no credentials"
        raise RuntimeError(msg)

    # Read an S3 path with the bytes of the memory filesystem.
    fs = s3fs.S3FileSystem(anon=True, skip_instance_cache=True)
    monkeypatch.setattr(vortex_utils, "_s3_store", no_store)
    monkeypatch.setattr(fs, "size", lambda path: memory.size("/" + path))
    monkeypatch.setattr(fs, "cat_file", lambda path, start, end: memory.cat_file("/" + path, start=start, end=end))

    file, reader = vortex_utils._open(vx, "bucket/data.vortex", fs)

    assert reader is not None
    assert len(file) == 10


def test_anonymous_gcs_filesystem_gets_unsigned_store() -> None:
    gcsfs = pytest.importorskip("gcsfs")

    fs = gcsfs.GCSFileSystem(token="anon", skip_instance_cache=True)  # noqa: S106

    assert vortex_utils._gcs_store_for("public-bucket", fs) is vortex_utils._gcs_store("public-bucket", None)


def test_native_s3_store_reads_and_writes() -> None:
    pytest.importorskip("s3fs")
    moto_server = pytest.importorskip("moto.server")
    boto3 = pytest.importorskip("boto3")

    server = moto_server.ThreadedMotoServer(port=0)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        credentials = {"key": "testing", "secret": "testing"}
        client_kwargs = {"endpoint_url": endpoint, "region_name": "us-east-1"}
        storage_options = {**credentials, "client_kwargs": client_kwargs, "skip_instance_cache": True}

        boto3.client(
            "s3",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",  # noqa: S106
            **client_kwargs,
        ).create_bucket(Bucket="data")

        table = _id_table(MANY_ROWS)
        write_vortex_table(table, "s3://data/train/part-0.vortex", storage_options=storage_options)

        scan = open_vortex_scan("s3://data/train/part-0.vortex", storage_options=storage_options, row_range=(5, 9))

        # The native store reads the file, so there is no fsspec reader.
        assert scan._reader is None
        assert _ids(scan) == [5, 6, 7, 8]

    finally:
        server.stop()
