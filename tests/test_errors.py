"""Input failures stop clearly without changing inputs or producing results."""

import subprocess
import sys
from pathlib import Path

import pytest

from mate.cli import get_args, run
from mate.errors import MATEInputError, require_input_file
from mate.io import load_clusters, read_feature_table, read_metadata
from mate.pipeline import main


@pytest.mark.parametrize("flag", [
    "--transcriptomics_table", "--metabolomics_table", "--transcriptomics_db",
    "--metabolomics_db", "--metadata",
])
def test_preflight_checks_every_input_before_creating_output(flag, input_factory, tmp_path):
    args = input_factory("reference")
    args.remove("--granger")
    missing = tmp_path / "missing.csv"
    args[args.index(flag) + 1] = str(missing)
    output = tmp_path / "new-results"
    args += ["--output_dir", str(output)]
    with pytest.raises(MATEInputError) as error:
        main(get_args(args))
    assert flag in str(error.value)
    assert str(missing) in str(error.value)
    assert not output.exists()
    assert not missing.exists()


@pytest.mark.parametrize("command", [["-m", "mate"], ["MATE_v0_1.py"]])
def test_cli_duplicate_extension_suggests_correction_without_traceback(
    command, input_factory, tmp_path,
):
    args = input_factory("reference")
    args.remove("--granger")
    index = args.index("--transcriptomics_table") + 1
    correct = args[index]
    args[index] += ".csv"
    output = tmp_path / "new-results"
    args += ["--output_dir", str(output)]
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, *command, *args], cwd=root,
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "MATE error:" in result.stderr
    assert "--transcriptomics_table" in result.stderr
    assert f"Did you mean: '{correct}'" in result.stderr
    assert "Traceback" not in result.stderr
    assert "--debug" in result.stderr
    assert "Loaded metadata" not in result.stdout
    assert not output.exists()


def test_reports_multiple_missing_inputs_together(input_factory, tmp_path):
    args = input_factory("reference")
    args.remove("--granger")
    for flag in ["--metadata", "--metabolomics_db"]:
        args[args.index(flag) + 1] = str(tmp_path / f"missing{flag}.txt")
    with pytest.raises(MATEInputError) as error:
        main(get_args(args))
    assert "--metadata: file not found" in str(error.value)
    assert "--metabolomics_db: file not found" in str(error.value)


def test_relative_path_errors_explain_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "expression.csv").write_text("feature,a\ngene,1\n")
    with pytest.raises(MATEInputError) as error:
        require_input_file("expression.csv.csv", "--transcriptomics_table")
    assert f"Relative paths are resolved from: {tmp_path}" in str(error.value)
    assert "Did you mean: 'expression.csv'" in str(error.value)


def test_nearby_filename_is_suggested_but_not_automatically_used(tmp_path):
    correct = tmp_path / "transcripts.csv"
    correct.write_text("feature,a\ngene,1\n")
    with pytest.raises(MATEInputError) as error:
        read_feature_table(tmp_path / "transcript.csv")
    assert str(correct) in str(error.value)
    assert correct.read_text() == "feature,a\ngene,1\n"


@pytest.mark.parametrize("reader", [read_feature_table, read_metadata])
@pytest.mark.parametrize("contents, message", [
    ("", "input file is empty"),
    ("feature,sample\n", "contains no data rows"),
    ('feature,a\ngene,"unterminated', "Cannot parse"),
])
def test_empty_header_only_and_malformed_tables_have_context(reader, contents, message, tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(contents)
    with pytest.raises(MATEInputError) as error:
        reader(path)
    assert message in str(error.value)
    assert str(path) in str(error.value)


def test_non_utf8_table_has_encoding_guidance(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_bytes(b"feature,a\n\xff,1\n")
    with pytest.raises(MATEInputError, match="UTF-8"):
        read_feature_table(path)


def test_directory_is_not_accepted_as_an_input(tmp_path):
    with pytest.raises(MATEInputError, match="expected a file"):
        read_feature_table(tmp_path)


def test_unreadable_file_has_permission_guidance(tmp_path, monkeypatch):
    path = tmp_path / "private.csv"
    path.write_text("feature,a\ngene,1\n")
    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(MATEInputError, match="file read permissions"):
        require_input_file(path)


def test_missing_sqlite_input_never_creates_an_empty_database(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises(MATEInputError, match="file not found"):
        load_clusters(path, 25)
    assert not path.exists()


def test_invalid_sqlite_file_has_context(tmp_path):
    path = tmp_path / "not-a-database.sqlite"
    path.write_text("not a SQLite database")
    with pytest.raises(MATEInputError) as error:
        load_clusters(path, 25)
    assert "Cannot read SQLite module database" in str(error.value)
    assert str(path) in str(error.value)
    assert path.read_text() == "not a SQLite database"


@pytest.mark.parametrize("debug", [False, True])
def test_debug_controls_expected_error_traceback(debug, input_factory, monkeypatch, capsys):
    args = input_factory("reference")
    if debug:
        args.append("--debug")
    monkeypatch.setattr(sys, "argv", ["mate", *args])
    def fail(options):
        raise PermissionError(13, "Permission denied", "results/out.csv")
    monkeypatch.setattr("mate.pipeline.main", fail)
    if debug:
        with pytest.raises(PermissionError):
            run()
    else:
        with pytest.raises(SystemExit) as error:
            run()
        assert error.value.code == 2
        assert "Permission denied" in capsys.readouterr().err


def test_unexpected_programming_errors_are_not_silenced(input_factory, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mate", *input_factory("reference")])
    def fail(options):
        raise RuntimeError("unexpected internal failure")
    monkeypatch.setattr("mate.pipeline.main", fail)
    with pytest.raises(RuntimeError, match="unexpected internal failure"):
        run()
