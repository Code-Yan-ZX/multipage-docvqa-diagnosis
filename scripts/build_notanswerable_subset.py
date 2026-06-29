#!/usr/bin/env python3
import argparse
import json


def parse_args():
    parser = argparse.ArgumentParser(description="Build a Not-answerable subset from samples.json")
    parser.add_argument("--input_file", type=str, required=True, help="Path to full samples.json")
    parser.add_argument("--output_file", type=str, required=True, help="Path to output subset JSON")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    subset = [s for s in samples if s.get("answer") == "Not answerable"]

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(subset)} samples to {args.output_file}")


if __name__ == "__main__":
    main()

