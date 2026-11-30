"""``check_parity``: a compiled artifact against the package it was compiled from, on the caller's records.

The compile checks parity on its few sample records. What is analysed (the package) and what is deployed (the
artifact) are compared again later, on any records, by this one call — the link between the two.
"""

from pathlib import Path
from typing import Any, List

import pytest
import torch
from matrainer.model_package import PACKAGE_FILE
from recordstream import Record
from toy_graph import sample_record

from torpaido.compile import CompilePackage
from torpaido.compiled import check_parity
from torpaido.manifest import COMPILED_FILE


def _compile(package: Path, samples: List[Record], **settings: Any) -> Path:
    return Path(CompilePackage(package=str(package), name="ts", samples=samples, **settings).run())


def _records() -> List[Record]:
    """Three records the compile never saw: other sizes and other pixels."""
    return [sample_record(7, 2, fill=10), sample_record(3, 9, fill=90), sample_record(6, 6, fill=250)]


def test_the_artifact_agrees_with_its_package_on_records_the_compile_never_saw(
    package: Path, samples: List[Record]
) -> None:
    out = _compile(package, samples, envelope={"image.data": "varies"})
    report = check_parity(str(out), _records())
    assert report["status"] == "passed"
    assert report["package"] == str(package) and report["compiled"] == str(out)
    assert report["entries"] == ["scores", "label"]
    assert report["tolerances"] == {"atol": 1e-5, "rtol": 1e-4}, "the tolerances the compile was checked with"
    assert [row["record"] for row in report["records"]] == [1, 2, 3]
    assert all(row["differences"] == [] for row in report["records"])


def test_weights_changed_in_the_package_since_the_compile_are_found_record_by_record(
    package: Path, samples: List[Record]
) -> None:
    out = _compile(package, samples, envelope={"image.data": "varies"})
    weights = package / "weights" / "best.pt"
    state = torch.load(weights)
    state["bias"] = state["bias"] + torch.tensor([0.0, 1.0])  # the second class's score moves by 1
    torch.save(state, weights)

    report = check_parity(str(out), _records())
    assert report["status"] == "failed"
    assert [row["record"] for row in report["records"] if row["differences"]] == [1, 2, 3]
    first = report["records"][0]["differences"][0]
    assert (first["entry"], first["part"]) == ("scores", "data")


def test_tolerances_may_be_given(package: Path, samples: List[Record]) -> None:
    out = _compile(package, samples, envelope={"image.data": "varies"})
    report = check_parity(str(out), _records()[:1], tolerances={"scores": {"atol": 0.5}})
    assert report["tolerances"] == {"atol": 1e-5, "rtol": 1e-4, "scores": {"atol": 0.5}}


def test_a_package_rewritten_since_the_compile_is_refused(package: Path, samples: List[Record]) -> None:
    out = _compile(package, samples)
    (package / PACKAGE_FILE).write_text((package / PACKAGE_FILE).read_text() + "\n# written again\n")
    with pytest.raises(ValueError, match="was written again since"):
        check_parity(str(out), _records())


def test_a_package_that_is_gone_is_refused_naming_it_and_how_to_name_another(
    package: Path, samples: List[Record], tmp_path: Path
) -> None:
    out = _compile(package, samples, output_dir=str(tmp_path / "deployed"))
    moved = tmp_path / "moved"
    package.rename(moved)
    with pytest.raises(ValueError, match=f"{package}.*package="):
        check_parity(str(out), _records())
    assert check_parity(str(out), [sample_record()], package=str(moved))["status"] == "passed"


def test_no_records_is_refused(package: Path, samples: List[Record]) -> None:
    out = _compile(package, samples)
    assert (out / COMPILED_FILE).is_file()
    with pytest.raises(ValueError, match="no record"):
        check_parity(str(out), [])
