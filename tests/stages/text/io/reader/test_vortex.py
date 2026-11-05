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

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.stages.text.io.reader import VortexReader
from nemo_curator.stages.text.io.reader.vortex import VortexReaderStage
from nemo_curator.tasks import EmptyTask, FileGroupTask

vx = pytest.importorskip("vortex")
ve = pytest.importorskip("vortex.expr")


def _records(start: int, n: int) -> list[dict]:
    return [
        {"text": f"doc_{start + i}", "category": f"cat_{(start + i) % 3}", "score": float(start + i)} for i in range(n)
    ]


@pytest.fixture
def sample_vortex_files(tmp_path: Path) -> list[str]:
    files = []
    for i in range(3):
        path = tmp_path / f"part_{i}.vortex"
        vx.io.write(pa.Table.from_pylist(_records(start=i * 2, n=2)), str(path))
        files.append(str(path))
    return files


def _task(files: list[str]) -> FileGroupTask:
    return FileGroupTask(dataset_name="ds", data=files, _metadata={"source_files": files})


def test_reader_stage_reads_and_concatenates_files(sample_vortex_files: list[str]) -> None:
    batch = VortexReaderStage().process(_task(sample_vortex_files[:2]))

    assert isinstance(batch.data, pa.Table)
    assert batch.to_pyarrow().to_pylist() == _records(start=0, n=4)
    assert batch.dataset_name == "ds"
    assert batch._metadata == {"source_files": sample_vortex_files[:2]}


def test_reader_stage_reads_only_requested_fields(sample_vortex_files: list[str]) -> None:
    batch = VortexReaderStage(fields=["score", "text"]).process(_task(sample_vortex_files[:1]))

    assert batch.to_pyarrow().column_names == ["score", "text"]


def test_reader_stage_output_converts_to_pandas(sample_vortex_files: list[str]) -> None:
    df = VortexReaderStage().process(_task(sample_vortex_files)).to_pandas()

    assert df["text"].tolist() == [f"doc_{i}" for i in range(6)]


def test_reader_stage_applies_filter(sample_vortex_files: list[str]) -> None:
    stage = VortexReaderStage(read_kwargs={"filter": ve.column("score") >= 3.0})

    batch = stage.process(_task(sample_vortex_files))

    assert batch.to_pyarrow().column("text").to_pylist() == ["doc_3", "doc_4", "doc_5"]


def test_reader_stage_rejects_empty_result(sample_vortex_files: list[str]) -> None:
    stage = VortexReaderStage(read_kwargs={"filter": ve.column("score") > 100.0})

    with pytest.raises(ValueError, match="No data read"):
        stage.process(_task(sample_vortex_files))


def test_reader_stage_rejects_unknown_read_kwargs(sample_vortex_files: list[str]) -> None:
    stage = VortexReaderStage(read_kwargs={"engine": "pyarrow"})

    with pytest.raises(TypeError, match="engine"):
        stage.process(_task(sample_vortex_files))


def test_reader_stage_matches_parquet_contents(tmp_path: Path) -> None:
    table = pa.table(
        {
            "text": [f"document {i} " * (i % 7) for i in range(10_000)],
            "id": list(range(10_000)),
            "tags": [[f"t{i % 3}"] for i in range(10_000)],
        }
    )
    pq.write_table(table, tmp_path / "data.parquet")
    vx.io.write(table, str(tmp_path / "data.vortex"))

    actual = VortexReaderStage().process(_task([str(tmp_path / "data.vortex")])).to_pandas()
    expected = pq.read_table(tmp_path / "data.parquet").to_pandas()

    assert actual.to_dict("records") == expected.to_dict("records")


def test_composite_decomposes_into_partitioning_and_reading(sample_vortex_files: list[str]) -> None:
    reader = VortexReader(
        file_paths=sample_vortex_files,
        files_per_partition=2,
        fields=["text"],
        read_kwargs={"storage_options": {"anon": True}, "concurrency": 4},
    )

    partitioning, reading = reader.decompose()

    assert isinstance(partitioning, FilePartitioningStage)
    assert partitioning.file_extensions == [".vortex"]
    assert partitioning.files_per_partition == 2
    assert partitioning.storage_options == {"anon": True}

    assert isinstance(reading, VortexReaderStage)
    assert reading.fields == ["text"]
    assert reading.read_kwargs["concurrency"] == 4


def test_composite_finds_vortex_files_in_a_directory(tmp_path: Path, sample_vortex_files: list[str]) -> None:
    (tmp_path / "notes.txt").write_text("not data")

    partitioning, reading = VortexReader(file_paths=str(tmp_path), files_per_partition=10).decompose()
    tasks = partitioning.process(EmptyTask)

    assert [sorted(task.data) for task in tasks] == [sorted(sample_vortex_files)]
    assert reading.process(tasks[0]).num_items == 6


def test_composite_rejects_non_document_task_type() -> None:
    with pytest.raises(NotImplementedError):
        VortexReader(file_paths="/data", task_type="image").decompose()


def test_description_lists_options() -> None:
    reader = VortexReader(file_paths="/data", blocksize="1GB", fields=["text"])

    assert (
        reader.get_description()
        == "Read Vortex files from /data, with target blocksize 1GB, reading columns: ['text']"
    )
