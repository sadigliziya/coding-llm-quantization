"""Entry point: `python -m inference_server --model-id ...`.

Parses CLI arguments into a fixed ModelConfig, builds the app, and serves it
with uvicorn.
"""

from __future__ import annotations

import logging

import uvicorn

from .app import create_app
from .config import build_arg_parser, config_from_args


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = build_arg_parser().parse_args()
    config = config_from_args(args)
    app = create_app(config)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
