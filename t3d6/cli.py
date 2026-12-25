"""CLI for Track 3 Day 6 product proofs."""

from __future__ import annotations

import argparse
import json

from . import berthkeep, rigsense, yachtkeep


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="t3d6.cli")
    sub = parser.add_subparsers(dest="product", required=True)

    p1 = sub.add_parser("rigsense")
    p1.add_argument("--data", required=True)
    p1.add_argument("--record", required=True)
    p1.add_argument("--rank", action="store_true", help="treat --record as a JSON list of fleet snapshots")

    p2 = sub.add_parser("berthkeep")
    p2.add_argument("--data", required=True)
    p2.add_argument("--berth", required=True)

    p3 = sub.add_parser("yachtkeep")
    p3.add_argument("--data", required=True)
    p3.add_argument("--client", required=True)

    args = parser.parse_args(argv)
    try:
        if args.product == "rigsense":
            model = rigsense.RigSenseModel.from_csv(args.data)
            payload = json.loads(args.record)
            result = model.rank_fleet(payload) if args.rank else model.predict(payload)
        elif args.product == "berthkeep":
            model = berthkeep.BerthKeepModel.from_csv(args.data)
            result = model.predict(json.loads(args.berth))
        else:
            model = yachtkeep.YachtKeepModel.from_csv(args.data)
            result = model.predict(json.loads(args.client))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
