# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the reviewer archive without launching simulations."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from typing import TYPE_CHECKING

import pytest

from scripts.reproduce_noisy_state_preparation import prepare, unpack

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """Create a small stand-in for the reviewer bundle.

    Returns:
        The archive bundle directory.
    """
    directory = tmp_path / "bundle"
    directory.mkdir()
    (directory / "data").mkdir()
    (directory / "data" / "reported.csv").write_text("score\n0.26\n", encoding="utf-8")
    return directory


def make_archive(bundle: Path, names: list[str]) -> Path:
    """Seal the test archive with the same catalog used by the CLI.

    Returns:
        The path to the archive.
    """
    path = bundle / "evidence.tar.gz"
    data = b"frozen\n"
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    payload = path.read_bytes()
    catalog = [
        {
            "name": "fixture",
            "archive": path.name,
            "files": len(names),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]
    (bundle / "archives.json").write_text(json.dumps(catalog), encoding="utf-8")
    return path


def test_prepare_and_existing_directory(bundle: Path, tmp_path: Path) -> None:
    """Unpack the data and keep the first workspace intact on a repeated prepare."""
    make_archive(bundle, ["results/case.json"])
    assert unpack(bundle) == 1
    destination = tmp_path / "review"
    assert prepare(bundle, destination) == 1
    assert (destination / "results" / "case.json").read_bytes() == b"frozen\n"
    assert (destination / "paper-data" / "reported.csv").is_file()
    with pytest.raises(FileExistsError, match="already exists"):
        prepare(bundle, destination)


@pytest.mark.parametrize("names", [["../escape"], ["/absolute"], ["case.json", "case.json"]])
def test_reject_unsafe_members(bundle: Path, tmp_path: Path, names: list[str]) -> None:
    """Reject unsafe or ambiguous paths without publishing a partial workspace."""
    make_archive(bundle, names)
    destination = tmp_path / "review"
    with pytest.raises(ValueError, match="Invalid or repeated member"):
        prepare(bundle, destination)
    assert not destination.exists()
    assert not (tmp_path / "escape").exists()


def test_reject_changed_archive(bundle: Path) -> None:
    """Check the digest before interpreting archive contents."""
    path = make_archive(bundle, ["case.json"])
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="integrity check failed"):
        unpack(bundle)
