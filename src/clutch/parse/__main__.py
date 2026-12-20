import argparse
import logging

from clutch.parse.pipeline import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m clutch.parse")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(limit=args.limit, workers=args.workers)
