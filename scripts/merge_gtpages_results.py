#!/usr/bin/env python3
import argparse
import ast
import json


def normalize_pages(pages):
    if isinstance(pages, str):
        try:
            pages = ast.literal_eval(pages)
        except Exception:
            pages = []
    if not isinstance(pages, list):
        return tuple()
    out = []
    for p in pages:
        try:
            out.append(int(p))
        except Exception:
            continue
    return tuple(out)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def key_of(row):
    return (
        row.get("doc_id"),
        row.get("question"),
        normalize_pages(row.get("evidence_pages", [])),
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Merge GT-pages JSONL outputs without losing duplicate doc_id+question")
    parser.add_argument("--base_file", type=str, required=True, help="Existing JSONL results (e.g., 852 answerable)")
    parser.add_argument("--extra_file", type=str, required=True, help="Extra JSONL results (e.g., 221 not-answerable)")
    parser.add_argument("--output_file", type=str, required=True, help="Merged JSONL output file")
    return parser.parse_args()


def main():
    args = parse_args()
    base_rows = read_jsonl(args.base_file)
    extra_rows = read_jsonl(args.extra_file)

    merged = {}
    for row in base_rows:
        merged[key_of(row)] = row

    replaced = 0
    added = 0
    for row in extra_rows:
        k = key_of(row)
        if k in merged:
            replaced += 1
        else:
            added += 1
        merged[k] = row

    out_rows = list(merged.values())
    with open(args.output_file, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Base rows: {len(base_rows)}")
    print(f"Extra rows: {len(extra_rows)}")
    print(f"Added: {added}, Replaced: {replaced}")
    print(f"Merged rows: {len(out_rows)}")
    print(f"Saved to: {args.output_file}")


if __name__ == "__main__":
    main()

