"""Actionable errors for invalid analysis inputs."""

from difflib import get_close_matches
from pathlib import Path


class MATEInputError(ValueError):
    """An input must be corrected before the analysis can proceed."""


def _filename_suggestions(path: Path):
    try:
        files = {p.name: p for p in path.parent.iterdir() if p.is_file()}
    except OSError:
        return []
    names = []
    # Prioritize duplicated extensions, e.g. expression.csv.csv.
    once = path.with_suffix("")
    if path.suffix and once.suffix == path.suffix and once.name in files:
        names.append(once.name)
    names.extend(name for name in get_close_matches(path.name, sorted(files), n=3, cutoff=.65)
                 if name not in names)
    return [files[name] for name in names[:3]]


def require_input_file(filename, label="input") -> Path:
    """Check a local input without changing its name or selecting a replacement."""
    path = Path(filename).expanduser()
    try:
        if not path.exists():
            message = f"{label}: file not found: '{path}'."
            suggestions = _filename_suggestions(path)
            if suggestions:
                message += "\n    Did you mean: " + ", ".join(f"'{p}'" for p in suggestions) + "?"
            if not path.is_absolute():
                message += f"\n    Relative paths are resolved from: {Path.cwd()}"
            raise MATEInputError(message)
        if not path.is_file():
            raise MATEInputError(f"{label}: expected a file, but '{path}' is not a regular file.")
        with path.open("rb") as handle:
            if not handle.read(1):
                raise MATEInputError(f"{label}: input file is empty: '{path}'.")
    except OSError as exc:
        raise MATEInputError(
            f"{label}: cannot read '{path}': {exc.strerror or str(exc)}. "
            "Check the path and file read permissions."
        ) from exc
    return path


def validate_input_files(options) -> None:
    """Report all bad input paths before creating outputs or starting analysis."""
    issues = []
    for argument in ["transcriptomics_table", "metabolomics_table",
                     "transcriptomics_db", "metabolomics_db", "metadata"]:
        try:
            require_input_file(getattr(options, argument), f"--{argument}")
        except MATEInputError as exc:
            issues.append(str(exc))
    if issues:
        raise MATEInputError("Input file validation failed:\n  " + "\n  ".join(issues)
                             + "\nCorrect the input paths/files and rerun MATE.")
