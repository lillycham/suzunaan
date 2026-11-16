"""python -m suzunaan MODULE:FUNCTION [--root DIR] [--device auto] [--port 8000]

FUNCTION returns a Catalog. With --root, it is called as FUNCTION(root=DIR).
"""
import argparse
import importlib

from . import choose_device, serve


def main():
    parser = argparse.ArgumentParser(prog="python -m suzunaan", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("catalog", help="module:function that returns a Catalog")
    parser.add_argument("--root", help="passed to the function as root=")
    parser.add_argument("--device", default="auto", help="auto (default), cpu, mps or cuda")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--keep", type=int, default=2, help="models kept loaded (default 2)")
    args = parser.parse_args()
    module, _, name = args.catalog.partition(":")
    make = getattr(importlib.import_module(module), name or "catalog")
    catalog = make(root=args.root) if args.root else make()
    serve(catalog, choose_device(args.device), args.port, args.keep)


if __name__ == "__main__":
    main()
