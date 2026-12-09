"""Show a bounded notebook outline or the source of one cell without saved outputs."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--cell", help="Cell ID or zero-based index")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=40, help="Maximum cells or source lines")
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 1:
        parser.error("Use a nonnegative offset and positive limit.")
    cells = json.loads(args.notebook.read_text(encoding="utf-8"))["cells"]
    for index, cell in enumerate(cells):
        cell_id = cell.get("id") or str(index)
        if args.cell is not None and args.cell not in {cell_id, str(index)}:
            continue
        if args.cell is None and not args.offset <= index < args.offset + args.limit:
            continue
        source = "".join(cell.get("source", [])).splitlines()
        if args.cell is not None:
            print("\n".join(source[args.offset : args.offset + args.limit]))
            return
        heading = next((line.strip() for line in source if line.strip()), "")
        print(f"{index:>3} {cell_id} [{cell['cell_type']}, {len(source)} lines] {heading[:100]}")
    if args.cell is not None:
        parser.error(f"Unknown cell {args.cell!r}.")
    if len(cells) > args.offset + args.limit:
        print(f"More cells available from --offset {args.offset + args.limit}.")


if __name__ == "__main__":
    main()
