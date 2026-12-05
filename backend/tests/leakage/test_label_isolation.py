from pathlib import Path


def test_non_eval_modules_do_not_reference_labels_path():
    src_root = Path(__file__).resolve().parents[2] / "src" / "treatgraph"
    for py_file in src_root.rglob("*.py"):
        if "eval" in py_file.parts:
            continue
        text = py_file.read_text(encoding="utf-8")
        assert "data/labels" not in text, f"Label path leaked into {py_file}"
