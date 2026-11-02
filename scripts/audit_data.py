"""Audit generated task isolation and refresh condition exports from canonical steps."""
import json
from pathlib import Path
from plancraft_vlm.data import StepDataset, assert_disjoint, format_example


def main():
    paths = [Path("data") / split / "steps.jsonl" for split in ("train", "val")]
    assert_disjoint(paths)
    for path in paths:
        dataset = StepDataset(path)
        for condition in "ABC":
            output = path.parent / f"sft_{condition}.jsonl"
            output.write_text("".join(json.dumps(format_example(r, condition)) + "\n" for r in dataset.rows), encoding="utf-8")
        for row in dataset.rows:
            assert (path.parent / row["image"]).is_file(), row["image"]
            assert len(row["history"]) <= 3
        manifest_path = path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["condition"] = "ABC"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{path.parent.name}: {len(dataset)} examples; images and split isolation verified")


if __name__ == "__main__":
    main()
