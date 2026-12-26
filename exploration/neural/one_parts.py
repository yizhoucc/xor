"""Read only the four documented byte ranges of Figshare ONE v3 file 30626811."""

import os
import stat
import struct
import zlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


SESSION = "Cori_2016-12-14"
PREFIX = "9974357/nicklab/Subjects/Cori/2016-12-14/001/alf/"
# ZIP central directory: local header offset, basename, compressed bytes,
# uncompressed bytes, CRC32. Range endpoints are inclusive.
PARTS = {
    (32411615, 32412247): (
        (32411615, "passiveVisual.contrastLeft.npy", 206, 1280, 0xF48FEF0A),
        (32411930, "passiveVisual.contrastRight.npy", 208, 1280, 0x4898325B),
    ),
    (204883715, 204883901): (
        (204883715, "trials.included.npy", 89, 294, 0xFECB6FE5),
    ),
    (204887335, 204887937): (
        (204887335, "trials.repNum.npy", 180, 1792, 0x03D1406B),
        (204887611, "trials.response_choice.npy", 222, 1792, 0x25681DB0),
    ),
    (204889768, 204890467): (
        (204889768, "trials.visualStim_contrastLeft.npy", 233, 1792, 0xC693ADD5),
        (204890114, "trials.visualStim_contrastRight.npy", 240, 1792, 0xC19388B0),
    ),
}
# Ignore only the DOS timestamp. These entries have no extra fields or descriptors.
HEADER = struct.Struct("<4sHHH4xIIIHH")


def _read_part(path, size):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"{path.name}: expected a regular file of {size} bytes")
        data = stream.read(size + 1)
        if len(data) != size:
            raise ValueError(f"{path.name}: incomplete or changed range")
        return data


@contextmanager
def one_session(source):
    """Expose verified ALF files in a private directory for the existing reader."""
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("--one-parts requires a Slurm compute node")
    with TemporaryDirectory(prefix="one-30626811-") as tmp:
        folder = Path(tmp) / SESSION
        folder.mkdir()
        for (first, last), entries in PARTS.items():
            part = _read_part(source / f"{first}-{last}.part", last - first + 1)
            pos = 0
            for offset, name, packed, size, crc in entries:
                expected = (PREFIX + name).encode("ascii")
                header = HEADER.unpack_from(part, pos)
                if first + pos != offset or header != (
                    b"PK\x03\x04", 20, 0, 8, crc, packed, size, len(expected), 0
                ):
                    raise ValueError(f"{name}: unexpected ZIP header at {first + pos}")
                pos += HEADER.size
                if part[pos:pos + len(expected)] != expected:
                    raise ValueError(f"{name}: unexpected ZIP member name")
                pos += len(expected)
                decoder = zlib.decompressobj(-zlib.MAX_WBITS)
                raw = decoder.decompress(part[pos:pos + packed], size + 1)
                pos += packed
                if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail
                        or len(raw) != size or zlib.crc32(raw) != crc
                        or not raw.startswith(b"\x93NUMPY")):
                    raise ValueError(f"{name}: invalid DEFLATE stream, CRC32 or NPY file")
                # Only use a basename from PARTS, never a path from the archive.
                with (folder / name).open("xb") as output:
                    output.write(raw)
            if pos != len(part):
                raise ValueError(f"Unexpected range boundary at {first + pos}")
        yield folder
