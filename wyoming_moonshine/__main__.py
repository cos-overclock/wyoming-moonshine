"""CLI entry point for the Wyoming Moonshine server."""

from __future__ import annotations

import argparse
import asyncio
import logging
from functools import partial
from typing import Optional, Sequence

from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from wyoming_moonshine import __version__
from wyoming_moonshine.dispatch_handler import DispatchEventHandler
from wyoming_moonshine.models import ModelLoader

_LOGGER = logging.getLogger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Wyoming protocol server for Moonshine speech recognition.",
    )
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10300",
        help="Wyoming server URI, e.g. tcp://0.0.0.0:10300 or unix:///tmp/wyoming.sock",
    )
    parser.add_argument(
        "--model",
        default="moonshine/base",
        help="Moonshine model identifier to load",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Default language code reported to Wyoming clients",
    )
    parser.add_argument(
        "--backend",
        choices=["moonshine-onnx"],
        default="moonshine-onnx",
        help="Moonshine backend implementation to use",
    )
    parser.add_argument(
        "--data-dir",
        help="Optional cache directory for Moonshine downloads",
    )
    parser.add_argument(
        "--models-dir",
        help="Optional local Moonshine model directory or parent directory containing ONNX weights",
    )
    parser.add_argument(
        "--model-precision",
        default="float",
        help="Moonshine model precision to request, e.g. float",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable Hugging Face network access and use cached/local model files only",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Load the model and run a short silent warmup at startup",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--log-format",
        default="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        help="Logging format",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=__version__,
    )
    return parser


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return create_parser().parse_args(argv)


def build_info(model_name: str, language: Optional[str], backend_name: str) -> Info:
    """Build Wyoming info metadata for Home Assistant discovery."""
    languages = [language] if language else []
    return Info(
        asr=[
            AsrProgram(
                name=backend_name,
                description="Moonshine speech-to-text",
                attribution=Attribution(
                    name="Moonshine AI",
                    url="https://github.com/moonshine-ai/moonshine",
                ),
                installed=True,
                version=__version__,
                models=[
                    AsrModel(
                        name=model_name,
                        description=model_name,
                        attribution=Attribution(
                            name="Moonshine AI",
                            url="https://github.com/moonshine-ai/moonshine",
                        ),
                        installed=True,
                        languages=languages,
                        version=model_name,
                    )
                ],
            )
        ]
    )


async def async_main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the Wyoming Moonshine server."""
    args = _parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format=args.log_format,
    )

    loader = ModelLoader(
        backend_name=args.backend,
        model_name=args.model,
        preferred_language=args.language,
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        model_precision=args.model_precision,
        offline=args.offline,
    )
    wyoming_info = build_info(args.model, args.language, args.backend)

    if args.warmup:
        _LOGGER.info("Running Moonshine warmup")
        await loader.warmup(args.language)

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info(
        "Starting Wyoming Moonshine server on %s with model=%s language=%s backend=%s precision=%s offline=%s",
        args.uri,
        args.model,
        args.language,
        args.backend,
        args.model_precision,
        args.offline,
    )
    await server.run(partial(DispatchEventHandler, wyoming_info, loader))


def run() -> None:
    """Synchronous entry point used by the console script."""
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":  # pragma: no cover
    run()
