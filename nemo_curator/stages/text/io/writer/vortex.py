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
from typing import Any

import pyarrow as pa

from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import DocumentBatch
from nemo_curator.utils.vortex import set_vortex_worker_threads, write_vortex_table

from .base import BaseWriter

_SUPPORTED_WRITE_KWARGS = frozenset({"storage_options", "compact"})

#: The smallest Vortex worker pool that a writer uses.
_MIN_WRITE_THREADS = 4


@dataclass
class VortexWriter(BaseWriter):
    """Writer that writes a DocumentBatch to a Vortex file.

    Install the optional dependency with ``pip install "nemo-curator[vortex]"``.

    Args:
        write_kwargs (dict[str, Any], optional): Options for the write. Defaults to {}.

            - ``storage_options``: Options for the fsspec filesystem.
            - ``compact``: Use stronger compression. Files are smaller and writes are slower.
    """

    write_kwargs: dict[str, Any] = field(default_factory=dict)
    file_extension: str = "vortex"
    name: str = "vortex_writer"

    # The writer reserves the same CPUs as the readers, so that Ray Data can fuse
    # the read and the write of a batch into one task. Then the batch does not
    # go through the object store.
    resources = Resources(cpus=1.0)

    def __post_init__(self) -> None:
        unsupported = set(self.write_kwargs or {}) - _SUPPORTED_WRITE_KWARGS
        if unsupported:
            msg = f"Unsupported write_kwargs for VortexWriter: {', '.join(sorted(unsupported))}"
            raise TypeError(msg)

        super().__post_init__()

    def write_data(self, task: DocumentBatch, file_path: str) -> None:
        """Write the batch as one Vortex file."""
        # Vortex starts a thread for each core in every process, and parallel
        # writers then oversubscribe the cores. Use the threads of the reserved
        # CPUs, but at least 4, because compression is most of the write time.
        #
        # Do this here and not in setup(). A stage with setup() runs as an actor
        # pool, and Ray Data cannot fuse an actor stage with the reader.
        set_vortex_worker_threads(max(_MIN_WRITE_THREADS, int(self.resources.cpus)))

        table = task.to_pyarrow()

        if self.fields is not None:
            table = table.select(self.fields)

        # Pandas metadata describes a DataFrame index that Vortex does not keep.
        table = table.replace_schema_metadata(None)

        write_vortex_table(
            _without_null_type(table),
            file_path,
            storage_options=self.storage_options,
            compact=bool(self.write_kwargs.get("compact", False)),
        )


def _without_null_type(table: pa.Table) -> pa.Table:
    """Store all-null columns as nullable strings, because Vortex needs a value type."""
    for index, column_field in enumerate(table.schema):
        if pa.types.is_null(column_field.type):
            table = table.set_column(
                index, column_field.with_type(pa.large_string()), table.column(index).cast(pa.large_string())
            )

    return table
