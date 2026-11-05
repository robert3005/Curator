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

from dataclasses import dataclass, field
from typing import Any, Literal

import pyarrow as pa

from nemo_curator.stages.base import CompositeStage
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.tasks import DocumentBatch, EmptyTask
from nemo_curator.utils.file_utils import FILETYPE_TO_DEFAULT_EXTENSIONS
from nemo_curator.utils.vortex import read_vortex_table

from .base import BaseFileReader

_SUPPORTED_READ_KWARGS = frozenset({"storage_options", "filter", "concurrency", "view_types"})


@dataclass
class VortexReaderStage(BaseFileReader):
    """Read a group of Vortex files into a DocumentBatch backed by a PyArrow table.

    This stage accepts FileGroupTasks created by FilePartitioningStage.

    Args:
        fields (list[str], optional): If specified, only read these columns. Defaults to None.
        read_kwargs (dict[str, Any], optional): Options for the Vortex scan. Defaults to {}.

            - ``storage_options``: Options for the fsspec filesystem.
            - ``filter``: A ``vortex.expr`` expression. Only the rows where it is true are read.
            - ``concurrency``: The number of file splits in flight.
            - ``view_types``: Return Arrow string and binary view types. Defaults to False.
    """

    name: str = "vortex_reader"

    def read_data(
        self,
        paths: list[str],
        read_kwargs: dict[str, Any] | None = None,
        fields: list[str] | None = None,
    ) -> pa.Table:
        """Read Vortex files with the Vortex scan API. Raises an exception if reading fails."""
        read_kwargs = dict(read_kwargs or {})

        unsupported = set(read_kwargs) - _SUPPORTED_READ_KWARGS
        if unsupported:
            msg = f"Unsupported read_kwargs for VortexReader: {', '.join(sorted(unsupported))}"
            raise TypeError(msg)

        return read_vortex_table(
            paths,
            storage_options=read_kwargs.get("storage_options"),
            columns=fields,
            predicate=read_kwargs.get("filter"),
            concurrency=read_kwargs.get("concurrency"),
            view_types=read_kwargs.get("view_types", False),
        )


@dataclass
class VortexReader(CompositeStage[EmptyTask, DocumentBatch]):
    """Composite stage for reading Vortex files.

    This high-level stage decomposes into:
    1. FilePartitioningStage - partitions files into groups
    2. VortexReaderStage - reads file groups into DocumentBatches

    Install the optional dependency with ``pip install "nemo-curator[vortex]"``.
    """

    file_paths: str | list[str]
    files_per_partition: int | None = None
    blocksize: int | str | None = None
    fields: list[str] | None = None  # If specified, only read these columns
    read_kwargs: dict[str, Any] | None = None
    file_extensions: list[str] = field(default_factory=lambda: FILETYPE_TO_DEFAULT_EXTENSIONS["vortex"])
    task_type: Literal["document", "image", "video", "audio"] = "document"
    _generate_ids: bool = False
    _assign_ids: bool = False
    name: str = "vortex_reader"

    def __post_init__(self) -> None:
        """Initialize parent class after dataclass initialization."""
        super().__init__()

    def decompose(self) -> list[FilePartitioningStage | VortexReaderStage]:
        """Decompose into file partitioning and processing stages."""
        if self.task_type != "document":
            msg = f"Converting DocumentBatch to {self.task_type} is not supported yet."
            raise NotImplementedError(msg)

        read_kwargs = self.read_kwargs or {}

        return [
            FilePartitioningStage(
                file_paths=self.file_paths,
                files_per_partition=self.files_per_partition,
                blocksize=self.blocksize,
                file_extensions=self.file_extensions,
                storage_options=read_kwargs.get("storage_options"),
            ),
            VortexReaderStage(
                fields=self.fields,
                read_kwargs=read_kwargs,
                _generate_ids=self._generate_ids,
                _assign_ids=self._assign_ids,
            ),
        ]

    def get_description(self) -> str:
        """Get a description of this composite stage."""
        parts = [f"Read Vortex files from {self.file_paths}"]

        if self.files_per_partition:
            parts.append(f"with {self.files_per_partition} files per partition")
        elif self.blocksize:
            parts.append(f"with target blocksize {self.blocksize}")

        if self.fields:
            parts.append(f"reading columns: {self.fields}")

        return ", ".join(parts)
