"""Create a submission ZIP after the measured experiment has been generated."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

ROOT = Path(__file__).resolve().parent


def main():
    """Include source code, notes, and measured outputs; exclude generated index."""
    result = ROOT / "experiment_results.json"
    if not result.is_file():
        raise SystemExit("Run python evaluate.py before packaging your submission.")
    data = json.loads(result.read_text(encoding="utf-8"))
    runs = data.get("runs", [])
    if len(runs) < 2 or len({r["size"] for r in runs}) < 2 or any(
        len(r.get("queries", [])) < 5 for r in runs
    ):
        raise SystemExit("The experiment report must include at least two sizes and five queries.")
    files = [
        "app.py", "ingest.py", "search.py", "evaluate.py", "package_submission.py",
        "requirements.txt", "README.md", "PRESENTATION.md", "test_core.py", ".gitignore",
        ".streamlit/config.toml", "experiment_results.md", "experiment_results.json",
    ]
    files.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT / "docs").iterdir())
                 if p.is_file() and p.suffix.lower() in {".md", ".txt"})
    target = ROOT.parent / "CourseAtlas_Submission.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
    print(f"Submission ZIP: {target}")


if __name__ == "__main__":
    main()
