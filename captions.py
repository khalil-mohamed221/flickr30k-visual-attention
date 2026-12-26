"""Parse explicit Flickr30k schemas and split by image. Python 3.9+, no data bundled."""
import csv
import random
import re
from collections import Counter
from pathlib import Path


def parse_rows(stream, schema="auto"):
    """Read headered CSV/pipe or headerless image.jpg#0<TAB>text files.

    Override a misleading header only after checking raw rows. An indexed
    file must have a distinct integer index on each caption for an image.
    """
    if schema not in ("auto", "pair", "indexed", "token"):
        raise ValueError("schema must be auto, pair, indexed or token")
    first = stream.readline()
    if not first:
        raise ValueError("Empty file")
    first = first.lstrip("\ufeff")
    if schema == "token" or (schema == "auto" and "\t" in first and
                             re.search(r"#\d+\t", first)):
        from itertools import chain
        rows = csv.reader(chain([first], stream), delimiter="\t", quoting=csv.QUOTE_NONE)
        sep = "\t"
        schema = "token"
    else:
        sep = "|" if "|" in first else ","
        header = [h.lower().strip() for h in next(csv.reader([first], delimiter=sep))]
        if not header or header[0].endswith((".jpg", ".png", ".jpeg")):
            raise ValueError("Expected a header for CSV or pipe data")
        if schema == "auto":
            if len(header) not in (2, 3):
                raise ValueError(f"Inspect the header before parsing: {header}")
            schema = "indexed" if len(header) == 3 else "pair"
        rows = csv.reader(stream, delimiter=sep, skipinitialspace=True, strict=True)
    result, seen = {}, set()
    for line, row in enumerate(rows, start=1 if schema == "token" else 2):
        if not row or not any(x.strip() for x in row):
            continue
        start = 2 if schema == "indexed" else 1
        if len(row) <= start:
            raise ValueError(f"Missing field at row {line}")
        key = row[0].strip()
        idx = None
        if schema == "token":
            key, _, idx = key.rpartition("#")
        elif schema == "indexed":
            idx = row[1].strip()
        if not key or "/" in key or "\\" in key or not key.lower().endswith((".jpg",".jpeg",".png")):
            raise ValueError(f"Invalid image filename at row {line}")
        if idx is not None:
            if not idx.isdecimal() or (key, int(idx)) in seen:
                raise ValueError(f"Invalid or repeated index at row {line}")
            seen.add((key, int(idx)))
        text = " ".join((sep + " ").join(row[start:]).lower().split())
        if not text:
            raise ValueError(f"Empty caption at row {line}")
        # Flag ambiguity rather than deleting numbers from genuine captions.
        if schema == "pair" and re.match(r"^\d+\s*[,|]", text):
            raise ValueError(f"Possible index in caption at row {line}. Inspect the schema.")
        result.setdefault(key, []).append(text)
    if not result:
        raise ValueError("No caption rows")
    return result


def image_splits(captions, sizes=(29000, 1014, 1000), seed=42):
    """Use a local RNG and retain an explicit record of any excluded IDs."""
    if len(sizes) != 3 or any(type(x) is not int or x < 1 for x in sizes):
        raise ValueError("Three positive split sizes required")
    keys = sorted(captions)
    if len(keys) < sum(sizes):
        raise ValueError("Insufficient images")
    random.Random(seed).shuffle(keys)
    a, b, c = sizes
    return dict(train=keys[:a], val=keys[a:a+b], test=keys[a+b:a+b+c],
                unused=keys[a+b+c:])


def train_counts(captions, split):
    return Counter(token for key in split["train"] for text in captions[key]
                   for token in text.split())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--schema", default="auto")
    args = parser.parse_args()
    with args.path.open(encoding="utf-8-sig", newline="") as f:
        records = parse_rows(f, args.schema)
    parts = image_splits(records)
    print("Images per split", {k: len(v) for k, v in parts.items()})
    print("Training words with frequency >= 5", sum(v >= 5 for v in train_counts(records, parts).values()))
