import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run(
        [sys.executable, ROOT / "experiments" / script, *args],
        capture_output=True,
        check=True,
        text=True,
    ).stdout


def test_paired_reversal():
    result = run("figure1.py")
    for row in (
        "+4.38  [+3.13, +5.64]",
        "-8.04  [-9.52, -6.61]",
        "+5.74  [+4.34, +7.12]",
        "-2.91  [-4.38, -1.45]",
    ):
        assert row in result


def test_reject_incomplete_panel(tmp_path):
    path = tmp_path / "partial.csv"
    path.write_text("question_id\n1\n")
    with pytest.raises(subprocess.CalledProcessError) as error:
        run("figure1.py", path)
    assert "1,280 questions" in error.value.stderr


def test_role_matrix():
    result = run("reader_writer.py")
    expected = [
        ["native", "1.872", "2.379"],
        ["V1", "4.155", "3.234"],
        ["V3", "2.015", "2.061"],
    ]
    assert [line.split() for line in result.splitlines()[2:5]] == expected
    assert "V1 to V3 475\nV3 to V1 0" in result
    assert "V1 to V3 6\nV3 to V1 26" in result
    assert "V1 to V3 10\nV3 to V1 42" in result
