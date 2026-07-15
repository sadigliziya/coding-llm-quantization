"""Entry point: `python -m inference_server --model-id ...`.

Parses CLI arguments into a fixed ModelConfig, builds the app, and serves it
with uvicorn.
"""

from __future__ import annotations

import logging
from pathlib import Path

import uvicorn

from .app import create_app
from .config import build_arg_parser, config_from_args
from .dump import RunDumper


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = build_arg_parser().parse_args()
    config = config_from_args(args)

    # Dumping is on unless --no-dump; --dump-dir overrides the default location.
    dumper = None
    if not args.no_dump:
        dump_dir = Path(args.dump_dir) if args.dump_dir else None
        dumper = RunDumper.create(config, dump_dir=dump_dir)

    app = create_app(config, dumper=dumper)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
