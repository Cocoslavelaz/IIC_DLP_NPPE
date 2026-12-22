"""Import the teammate's CSV split without changing image membership or labels."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path, PurePosixPath

from experiments.e1.training import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MANIFESTS = PROJECT_ROOT / "data/manifests"
SPLITS = {"train": "train", "val": "val", "test": "heldout"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write_csv(path, rows, fields):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare(source_dir):
    original = {row["relative_path"]: row for row in read_rows(MANIFESTS / "split_v1.csv")}
    classes = json.loads((MANIFESTS / "class_to_idx.json").read_text(encoding="utf-8"))
    rows = []
    membership = {}
    class_counts = {}
    source_metadata = {}
    group_splits = defaultdict(set)

    for source_split, split in SPLITS.items():
        source = source_dir / f"{source_split}.csv"
        split_rows = read_rows(source)
        counts = Counter()
        flags = Counter()
        for row in split_rows:
            source_path = PurePosixPath(row["path"].replace("\\", "/"))
            if len(source_path.parts) < 3 or source_path.parts[-3] != "train":
                raise ValueError(f"Unexpected image path: {source_path}")
            relative = PurePosixPath(*source_path.parts[-3:]).as_posix()
            if relative not in original or not (PROJECT_ROOT / relative).is_file():
                raise ValueError(f"Image is missing from the local original dataset: {source_path}")
            if relative in membership:
                raise ValueError(f"Repeated image in teammate split: {relative}")
            local = original[relative]
            label = row["label"]
            if label != source_path.parent.name or classes.get(label) != int(local["class_idx"]):
                raise ValueError(f"Class label disagrees with local dataset: {source_path}")
            flag = row["overlaps_original_test"]
            if flag not in {"0", "1"}:
                raise ValueError(f"Invalid overlap flag for {source_path}")
            rows.append({"relative_path": relative, "class_idx": classes[label],
                         "group_id": local["group_id"], "split": split,
                         "overlaps_original_test": flag})
            membership[relative] = split
            group_splits[local["group_id"]].add(split)
            counts[label] += 1
            flags[flag] += 1
        if set(counts) != set(classes):
            raise ValueError(f"Not all local classes are represented in {source.name}")
        class_counts[split] = dict(counts)
        source_metadata[split] = {"source_file": source.name, "sha256": digest(source),
                                  "rows": len(split_rows), "matched_images": len(split_rows),
                                  "overlaps_original_test": flags["1"]}

    audit = defaultdict(set)
    for row in read_rows(PROJECT_ROOT / "data/audit/image_groups.csv"):
        if row["relative_path"] in membership:
            audit[row["method"], row["evidence_key"]].add(membership[row["relative_path"]])
    crossing_keys = Counter(method for (method, _), splits in audit.items() if len(splits) > 1)
    crossing_groups = {group: sorted(splits) for group, splits in group_splits.items() if len(splits) > 1}
    omitted = sorted(original.keys() - membership.keys())
    manifest = MANIFESTS / "split_v2.csv"
    write_csv(manifest, rows, ("relative_path", "class_idx", "group_id", "split", "overlaps_original_test"))
    summary = {
        "split_manifest": manifest.relative_to(PROJECT_ROOT).as_posix(),
        "manifest_sha256": digest(manifest),
        "source_split_names": SPLITS,
        "original_samples": len(original), "selected_samples": len(rows),
        "missing_images": 0, "label_mismatches": 0, "duplicate_paths": 0,
        "source_csvs": source_metadata, "class_counts": class_counts,
        "omitted_samples": len(omitted), "omitted_paths": omitted,
        "v1_groups_crossing_v2_subsets": len(crossing_groups),
        "crossing_groups": crossing_groups,
        "known_duplicate_keys_crossing_v2_subsets": {
            method: crossing_keys[method] for method in ("sha256_file", "sha256_rgb", "filename_candidate")
        },
    }
    write_json(PROJECT_ROOT / "data/audit/split_v2_audit.json", summary)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("class_counts", "omitted_paths", "crossing_groups")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory containing train.csv, val.csv and test.csv")
    args = parser.parse_args()
    prepare(args.source_dir.resolve())


if __name__ == "__main__":
    main()
