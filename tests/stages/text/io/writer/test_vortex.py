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

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from nemo_curator.stages.text.io.reader.vortex import VortexReaderStage
from nemo_curator.stages.text.io.writer import VortexWriter
from nemo_curator.tasks import DocumentBatch, FileGroupTask
from nemo_curator.utils.vortex import read_vortex_table

pytest.importorskip("vortex")


@pytest.mark.parametrize("document_batch", ["pandas", "pyarrow"], indirect=True)
def test_writes_one_vortex_file_per_batch(document_batch: DocumentBatch, tmp_path: Path) -> None:
    document_batch._metadata["source_files"] = ["/in/a.jsonl"]
    writer = VortexWriter(path=str(tmp_path / "out"))

    result = writer.process(document_batch)

    assert isinstance(result, FileGroupTask)
    assert len(result.data) == 1
    assert result.data[0].endswith(".vortex")
    assert result._metadata["format"] == "vortex"
    assert result._metadata["dummy_key"] == "dummy_value"

    written = read_vortex_table(result.data).to_pandas()
    expected = document_batch.to_pandas()
    assert written.to_dict("records") == expected.to_dict("records")


@pytest.mark.parametrize("document_batch", ["pandas", "pyarrow"], indirect=True)
def test_file_name_is_deterministic(document_batch: DocumentBatch, tmp_path: Path) -> None:
    document_batch._metadata["source_files"] = ["/in/a.jsonl", "/in/b.jsonl"]
    writer = VortexWriter(path=str(tmp_path))

    first = writer.process(document_batch).data
    second = writer.process(document_batch).data

    assert first == second


@pytest.mark.parametrize("document_batch", ["pyarrow"], indirect=True)
def test_writes_only_requested_fields(document_batch: DocumentBatch, tmp_path: Path) -> None:
    writer = VortexWriter(path=str(tmp_path), fields=["id", "text"])

    result = writer.process(document_batch)

    assert read_vortex_table(result.data).column_names == ["id", "text"]


def test_compact_files_read_back_the_same(tmp_path: Path) -> None:
    table = pa.table({"text": [f"document number {i % 50}" for i in range(50_000)], "id": list(range(50_000))})
    batch = DocumentBatch(dataset_name="ds", data=table, _metadata={"source_files": ["/in/a"]})

    default = VortexWriter(path=str(tmp_path / "default")).process(batch).data
    compact = VortexWriter(path=str(tmp_path / "compact"), write_kwargs={"compact": True}).process(batch).data

    assert read_vortex_table(compact).to_pylist() == read_vortex_table(default).to_pylist()


def test_all_null_column_is_written(tmp_path: Path) -> None:
    df = pd.DataFrame({"text": ["a", "b"], "empty": [None, None]})
    batch = DocumentBatch(dataset_name="ds", data=df, _metadata={"source_files": ["/in/a"]})

    result = VortexWriter(path=str(tmp_path)).process(batch)

    assert read_vortex_table(result.data).to_pylist() == [{"text": "a", "empty": None}, {"text": "b", "empty": None}]


def test_written_files_feed_the_reader(tmp_path: Path) -> None:
    table = pa.table({"text": ["x", "y", "z"], "score": [1.0, 2.0, 3.0]})
    batch = DocumentBatch(dataset_name="ds", data=table, _metadata={"source_files": ["/in/a"]})

    written = VortexWriter(path=str(tmp_path)).process(batch)
    read_back = VortexReaderStage(fields=["text"]).process(written)

    assert read_back.to_pyarrow().column("text").to_pylist() == ["x", "y", "z"]


def test_rejects_unknown_write_kwargs(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="compression"):
        VortexWriter(path=str(tmp_path), write_kwargs={"compression": "zstd"})


def test_write_uses_at_least_four_vortex_threads(
    pyarrow_document_batch: DocumentBatch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vortex as vx

    from nemo_curator.stages.resources import Resources

    monkeypatch.delenv("VORTEX_MAX_THREADS", raising=False)
    before = vx.worker_threads()

    try:
        VortexWriter(path=str(tmp_path)).write_data(pyarrow_document_batch, str(tmp_path / "a.vortex"))
        assert vx.worker_threads() == 4

        writer = VortexWriter(path=str(tmp_path)).with_(resources=Resources(cpus=8.0))
        writer.write_data(pyarrow_document_batch, str(tmp_path / "b.vortex"))
        assert vx.worker_threads() == 8

        writer = VortexWriter(path=str(tmp_path)).with_(resources=Resources(cpus=0.5))
        writer.write_data(pyarrow_document_batch, str(tmp_path / "c.vortex"))
        assert vx.worker_threads() == 4

    finally:
        vx.set_worker_threads(before)


def test_writer_can_fuse_with_the_reader(tmp_path: Path) -> None:
    from nemo_curator.backends.ray_data.utils import is_actor_stage

    writer = VortexWriter(path=str(tmp_path))

    assert not is_actor_stage(writer)
    assert writer.resources.cpus == VortexReaderStage().resources.cpus


def test_vortex_max_threads_has_priority(
    pyarrow_document_batch: DocumentBatch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vortex as vx

    monkeypatch.setenv("VORTEX_MAX_THREADS", "3")
    before = vx.worker_threads()

    VortexWriter(path=str(tmp_path)).write_data(pyarrow_document_batch, str(tmp_path / "a.vortex"))

    assert vx.worker_threads() == before
