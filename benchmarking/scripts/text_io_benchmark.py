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

"""Text IO benchmarking script.

This script measures how fast the Curator text readers and writers move one
dataset through a pipeline. Each run uses one file format, so runs with the
same data in different formats can be compared directly.

The pipeline is: reader -> optional writer -> a stage that counts documents
and characters. The count stage reads every value of the text column, so
lazily decoded data is also fully read. It returns only the counts, so the
driver does not collect the documents.
"""

import argparse
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from loguru import logger
from utils import setup_executor, write_benchmark_results

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch, FileGroupTask
from nemo_curator.utils.file_utils import get_all_file_paths_and_size_under

FILETYPES = ("parquet", "jsonl", "vortex", "lance")

_EXTENSIONS = {"parquet": "parquet", "jsonl": "jsonl", "vortex": "vortex"}


@dataclass
class CountDocumentsStage(ProcessingStage[DocumentBatch | FileGroupTask, DocumentBatch]):
    """Count the documents and the characters of the text field of each task."""

    text_field: str = "text"
    name: str = "count_documents"

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def process(self, task: DocumentBatch | FileGroupTask) -> DocumentBatch:
        num_documents = 0
        num_characters = 0

        if isinstance(task, DocumentBatch):
            table = task.to_pyarrow()
            num_documents = table.num_rows
            if self.text_field in table.column_names:
                num_characters = pc.sum(pc.utf8_length(table.column(self.text_field))).as_py() or 0

        return DocumentBatch(
            dataset_name=task.dataset_name,
            data=pa.table({"num_documents": [num_documents], "num_characters": [num_characters]}),
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )


def create_reader(filetype: str, input_path: Path, fields: list[str] | None, files_per_partition: int) -> Any:  # noqa: ANN401
    """Return the stock Curator reader for ``filetype``."""
    if filetype == "lance":
        from nemo_curator.stages.text.io.reader import LanceReader

        return LanceReader(path=str(input_path), fields=fields, include_lance_metadata=False)

    if filetype == "parquet":
        from nemo_curator.stages.text.io.reader import ParquetReader as Reader
    elif filetype == "jsonl":
        from nemo_curator.stages.text.io.reader import JsonlReader as Reader
    else:
        from nemo_curator.stages.text.io.reader import VortexReader as Reader

    return Reader(file_paths=str(input_path), files_per_partition=files_per_partition, fields=fields)


def create_writer(filetype: str, output_path: Path) -> Any:  # noqa: ANN401
    """Return the stock Curator writer for ``filetype``."""
    if filetype == "lance":
        from nemo_curator.stages.text.io.writer import LanceWriter

        return LanceWriter(path=str(output_path / "dataset.lance"), commit_path=str(output_path / "checkpoint"))

    if filetype == "parquet":
        from nemo_curator.stages.text.io.writer import ParquetWriter as Writer
    elif filetype == "jsonl":
        from nemo_curator.stages.text.io.writer import JsonlWriter as Writer
    else:
        from nemo_curator.stages.text.io.writer import VortexWriter as Writer

    return Writer(path=str(output_path / "data"), mode="overwrite")


def directory_size(path: Path, filetype: str) -> int:
    """Return the size in bytes of the data files of ``filetype`` under ``path``."""
    if not path.exists():
        return 0

    if filetype == "lance":
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    files = get_all_file_paths_and_size_under(
        str(path), recurse_subdirectories=True, keep_extensions=_EXTENSIONS[filetype]
    )
    return sum(size for _, size in files)


def run_text_io_benchmark(  # noqa: PLR0913
    *,
    input_path: Path,
    input_filetype: str,
    output_path: Path,
    output_filetype: str | None,
    executor_name: str,
    fields: list[str] | None,
    files_per_partition: int,
    text_field: str,
) -> dict[str, Any]:
    """Run the text IO benchmark and collect metrics."""
    executor = setup_executor(executor_name)

    input_path = input_path.absolute()
    output_path = output_path.absolute()
    output_path.mkdir(parents=True, exist_ok=True)

    pipeline = Pipeline(name=f"text_io_{input_filetype}_to_{output_filetype or 'none'}")
    pipeline.add_stage(create_reader(input_filetype, input_path, fields, files_per_partition))

    if output_filetype is not None:
        pipeline.add_stage(create_writer(output_filetype, output_path))

    pipeline.add_stage(CountDocumentsStage(text_field=text_field))

    input_size_bytes = directory_size(input_path, input_filetype)
    logger.info(f"Input: {input_path} ({input_filetype}, {input_size_bytes / 1024**2:.1f} MiB)")

    run_start_time = time.perf_counter()

    try:
        output_tasks = pipeline.run(executor) or []

        if output_filetype == "lance":
            from nemo_curator.stages.text.io.writer import commit_lance_checkpoint

            commit_lance_checkpoint(str(output_path / "dataset.lance"), str(output_path / "checkpoint"))

        time_taken_s = time.perf_counter() - run_start_time

        counts = pa.concat_tables([task.to_pyarrow() for task in output_tasks]) if output_tasks else None
        num_documents = pc.sum(counts.column("num_documents")).as_py() if counts else 0
        num_characters = pc.sum(counts.column("num_characters")).as_py() if counts else 0

        # The partitioning stage does not record its time, so _stage_perf[0] is the reader stage
        # and _stage_perf[1] is the writer stage.
        read_stage_time_s = sum(task._stage_perf[0].process_time for task in output_tasks)
        write_stage_time_s = 0.0
        if output_filetype is not None:
            write_stage_time_s = sum(task._stage_perf[1].process_time for task in output_tasks)

            # A writer passes on file names, so count the documents that the writer received.
            num_documents = sum(task._stage_perf[1].num_items_processed for task in output_tasks)

        success = num_documents > 0
        logger.success(f"Read {num_documents} documents in {time_taken_s:.2f}s")

    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        logger.debug(traceback.format_exc())
        output_tasks = []
        time_taken_s = time.perf_counter() - run_start_time
        num_documents = 0
        num_characters = 0
        read_stage_time_s = 0.0
        write_stage_time_s = 0.0
        success = False

    output_size_bytes = directory_size(output_path, output_filetype) if output_filetype else 0

    return {
        "params": {
            "executor": executor_name,
            "input_path": str(input_path),
            "input_filetype": input_filetype,
            "output_path": str(output_path),
            "output_filetype": output_filetype,
            "fields": fields,
            "files_per_partition": files_per_partition,
        },
        "metrics": {
            "is_success": success,
            "time_taken_s": time_taken_s,
            # The sum over all tasks of the time in the reader or writer stage.
            "read_stage_time_s": read_stage_time_s,
            "write_stage_time_s": write_stage_time_s,
            "num_documents_processed": num_documents,
            "num_characters_processed": num_characters,
            "num_output_tasks": len(output_tasks),
            "input_size_bytes": input_size_bytes,
            "output_size_bytes": output_size_bytes,
            "throughput_docs_per_sec": num_documents / time_taken_s if time_taken_s > 0 else 0,
            "throughput_input_mb_per_sec": input_size_bytes / 1024**2 / time_taken_s if time_taken_s > 0 else 0,
        },
        "tasks": output_tasks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Text IO benchmark")
    parser.add_argument("--benchmark-results-path", type=Path, required=True, help="Path to benchmark results")
    parser.add_argument("--input-path", required=True, type=Path, help="Path to input data")
    parser.add_argument("--input-filetype", required=True, choices=FILETYPES, help="Format of the input data")
    parser.add_argument("--output-path", default=Path("./text_io_output"), type=Path, help="Output directory")
    parser.add_argument(
        "--output-filetype",
        default=None,
        choices=FILETYPES,
        help="Write the documents in this format. Omit to only read.",
    )
    parser.add_argument("--executor", default="ray_data", choices=["xenna", "ray_data"], help="Executor to use")
    parser.add_argument("--fields", default=None, help="Comma-separated columns to read. Omit to read all columns.")
    parser.add_argument("--files-per-partition", type=int, default=1, help="Files in each read task")
    parser.add_argument("--text-field", default="text", help="Column whose characters are counted")
    parser.add_argument(
        "--save-tasks", action=argparse.BooleanOptionalAction, default=False, help="Save completed tasks in tasks.pkl"
    )
    args = parser.parse_args()
    save_tasks = vars(args).pop("save_tasks")

    logger.info("=== Text IO Benchmark Starting ===")
    logger.info(f"Arguments: {vars(args)}")

    results = {"params": vars(args), "metrics": {"is_success": False}, "tasks": []}
    try:
        results = run_text_io_benchmark(
            input_path=args.input_path,
            input_filetype=args.input_filetype,
            output_path=args.output_path,
            output_filetype=args.output_filetype,
            executor_name=args.executor,
            fields=args.fields.split(",") if args.fields else None,
            files_per_partition=args.files_per_partition,
            text_field=args.text_field,
        )
    finally:
        write_benchmark_results(results, args.benchmark_results_path, save_tasks=save_tasks)

    return 0 if results["metrics"]["is_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
