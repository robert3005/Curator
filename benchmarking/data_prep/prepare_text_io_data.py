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

"""Convert a directory of Parquet files into the other text IO benchmark formats.

Each Parquet file becomes one Vortex file and one JSONL file with the same
rows in the same order. All files together become one Lance dataset. The text
IO benchmark then reads the same documents in each format.
"""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from loguru import logger

FORMATS = ("vortex", "jsonl", "lance")


def convert(input_path: Path, output_path: Path, formats: list[str]) -> None:
    parquet_files = sorted(input_path.rglob("*.parquet"))
    if not parquet_files:
        msg = f"No Parquet files under {input_path}"
        raise FileNotFoundError(msg)

    lance_path = output_path / "lance_data"
    lance_mode = "create"

    for parquet_file in parquet_files:
        table = pq.read_table(parquet_file)
        stem = parquet_file.relative_to(input_path).with_suffix("")

        if "vortex" in formats:
            import vortex as vx

            target = output_path / "vortex_data" / stem.with_suffix(".vortex")
            target.parent.mkdir(parents=True, exist_ok=True)
            vx.io.write(table, str(target))

        if "jsonl" in formats:
            target = output_path / "jsonl_data" / stem.with_suffix(".jsonl")
            target.parent.mkdir(parents=True, exist_ok=True)
            table.to_pandas().to_json(target, orient="records", lines=True, force_ascii=False)

        if "lance" in formats:
            import lance

            lance.write_dataset(table, str(lance_path), mode=lance_mode)
            lance_mode = "append"

        logger.info(f"Converted {parquet_file} ({table.num_rows} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Parquet files for the text IO benchmark")
    parser.add_argument("--input-path", type=Path, required=True, help="Directory of Parquet files")
    parser.add_argument("--output-path", type=Path, required=True, help="Directory for the converted formats")
    parser.add_argument("--formats", default=",".join(FORMATS), help=f"Comma-separated subset of {FORMATS}")
    args = parser.parse_args()

    formats = args.formats.split(",")
    unknown = set(formats) - set(FORMATS)
    if unknown:
        parser.error(f"Unknown formats: {sorted(unknown)}")

    convert(args.input_path, args.output_path, formats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
