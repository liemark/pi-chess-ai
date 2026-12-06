"""On-disk format for a complete self-play wave."""

from io import BytesIO, TextIOWrapper
import json
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZIP_LZMA, ZipFile

import numpy as np


def wave_files(generation, *, newest_first=False):
    paths = (path for path in generation.glob("wave-*.zip") if path.stem[5:].isdigit() and path.is_file())
    return sorted(paths, key=lambda path: int(path.stem[5:]), reverse=newest_first)


def read_wave_stats(path):
    with ZipFile(path) as archive, archive.open("stats.json") as stats:
        return json.load(stats)


def write_wave_archive(path, records, arrays, stats):
    # Compress in memory, then write the finished archive once.
    with BytesIO() as data:
        with ZipFile(data, "w", compression=ZIP_LZMA) as archive:
            with TextIOWrapper(archive.open("games.jsonl", "w"), encoding="utf-8", newline="\n") as games:
                for record in records:
                    games.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            for key, array in arrays.items():
                with archive.open(f"{key}.npy", "w") as stream:
                    np.lib.format.write_array(stream, np.asarray(array), allow_pickle=False)
            archive.writestr("stats.json", json.dumps(stats, separators=(",", ":")), compress_type=ZIP_DEFLATED)
        temporary = path.with_suffix(".zip.tmp")
        try:
            temporary.write_bytes(data.getbuffer())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def reuse_wave_archive(source, destination):
    # Archives are immutable and both stages usually live on the same volume.
    try:
        destination.hardlink_to(source)
    except OSError:
        temporary = destination.with_suffix(".zip.tmp")
        try:
            copyfile(source, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
