# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Verify and unpack the noisy state preparation manuscript's saved experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

BUNDLE = Path(__file__).resolve().parents[1] / "experiments" / "noisy-state-preparation"


@dataclass(frozen=True)
class Archive:
    """Identity and size of one archived experiment or its shared runtime."""

    name: str
    archive: str
    sha256: str
    files: int
    bytes: int


def archives(bundle: Path) -> list[Archive]:
    """Read the archive catalog in extraction order.

    Returns:
        The records describing the bundled archives.
    """
    return [Archive(**record) for record in json.loads((bundle / "archives.json").read_text(encoding="utf-8"))]


def extract_member(archive: tarfile.TarFile, member: tarfile.TarInfo, output: Path) -> None:
    """Write a validated regular member to its new workspace path.

    Raises:
        ValueError: If the member has no payload.
    """
    source = archive.extractfile(member)
    if source is None:
        msg = f"Missing payload for {member.name!r}"
        raise ValueError(msg)
    output.parent.mkdir(parents=True, exist_ok=True)
    with source, output.open("xb") as target:
        shutil.copyfileobj(source, target)
    output.chmod(0o755 if member.mode & 0o100 else 0o644)


def unpack(bundle: Path, destination: Path | None = None) -> int:
    """Verify the archive identities and members and optionally unpack into a fresh directory.

    Args:
        bundle: Directory containing the archive catalog and archives.
        destination: Fresh staging directory for extraction, or None to verify only.

    Returns:
        The number of verified files.

    Raises:
        ValueError: If an archive fails its digest, count or path checks.
    """
    paths: set[PurePosixPath] = set()
    for record in archives(bundle):
        path = bundle / record.archive
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != record.bytes or digest != record.sha256:
            msg = f"Archive integrity check failed for {path.name}"
            raise ValueError(msg)
        count = 0
        with tarfile.open(path, mode="r:gz") as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or not relative.parts
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or "\\" in member.name
                    or relative in paths
                ):
                    msg = f"Invalid or repeated member {member.name!r} in {path.name}"
                    raise ValueError(msg)
                if destination is not None:
                    extract_member(archive, member, destination.joinpath(*relative.parts))
                paths.add(relative)
                count += 1
        if count != record.files:
            msg = f"Expected {record.files} files in {path.name}, found {count}"
            raise ValueError(msg)
    return len(paths)


def prepare(bundle: Path, destination: Path) -> int:
    """Create a portable workspace containing the original data, inputs and runners.

    Returns:
        The number of extracted archive members.

    Raises:
        FileExistsError: If the requested destination is already present.
    """
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        msg = f"Choose a new workspace path. {destination} already exists."
        raise FileExistsError(msg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="yaqs-reproduction-", dir=destination.parent) as temp:
        staging = Path(temp) / "workspace"
        staging.mkdir()
        count = unpack(bundle, staging)
        shutil.copytree(bundle / "data", staging / "paper-data")
        staging.rename(destination)
    return count


def describe(command: str, destination: Path | None = None) -> str:
    """Perform the requested operation and describe its result.

    Returns:
        The summary for the command-line caller.
    """
    if command == "list":
        return "\n".join(
            f"{item.name:20} {item.files:5d} files  {item.bytes / 1024**2:7.2f} MiB" for item in archives(BUNDLE)
        )
    if destination is None:
        return f"Verified {unpack(BUNDLE)} archived files."
    return f"Extracted {prepare(BUNDLE, destination)} archived files to {destination}."


def main() -> None:
    """Run the selected archive operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the bundled studies and their sizes")
    commands.add_parser("verify", help="check the archive digests and member lists")
    extract = commands.add_parser("prepare", help="unpack a disposable workspace for review or reruns")
    extract.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        summary = describe(args.command, getattr(args, "destination", None))
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")
    else:
        sys.stdout.write(f"{summary}\n")


if __name__ == "__main__":
    main()
