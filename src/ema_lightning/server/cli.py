"""`ema-server`: run the OpenAI-compatible speech server with Uvicorn (one worker, one EMA)."""
import argparse
import importlib.util
import logging
import sys

from .config import LOG_LEVELS, SAMPLE_RATES, ServerConfig, parse_origins

HINT = 'ema-server needs the server extra: python -m pip install "ema-lightning[server]"'


def parser():
    p = argparse.ArgumentParser(prog="ema-server", description="OpenAI-compatible speech server for EMA Lightning. "
                                "Every flag can also be set as an environment variable: --max-streams is "
                                "EMA_MAX_STREAMS. Flags win.")
    p.add_argument("--host", help="address to listen on (default 127.0.0.1)")
    p.add_argument("--port", type=int, help="port (default 8000)")
    p.add_argument("--device", help="auto, cpu, cuda, cuda:1, ... (default auto)")
    p.add_argument("--lightning", action=argparse.BooleanOptionalAction, default=None,
                   help="the CUDA fast path (default on with CUDA)")
    p.add_argument("--batch-size", type=int, help="batch size for --lightning (default measured)")
    p.add_argument("--sample-rate", type=int, choices=SAMPLE_RATES, help="default sample rate (default 24000)")
    p.add_argument("--max-input-chars", type=int, help="longest accepted input (default 4096)")
    p.add_argument("--max-streams", type=int, help="streams at once before 429 (default 64 on CUDA, 8 on a CPU)")
    p.add_argument("--api-key", help="require 'Authorization: Bearer <key>' for speech (default off)")
    p.add_argument("--cors-origins", type=parse_origins, help="comma-separated origins for CORS, or * (default off)")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=None,
                   help="speak a few sentences before /ready (default on)")
    p.add_argument("--strict-formats", action=argparse.BooleanOptionalAction, default=None,
                   help="answer 400 instead of WAV when a format needs PyAV (default off)")
    p.add_argument("--log-level", choices=LOG_LEVELS, help="default info")
    return p


def main(argv=None):
    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("uvicorn") is None:
        print(HINT, file=sys.stderr)
        return 1
    args = vars(parser().parse_args(argv))
    try:
        config = ServerConfig.from_env(**args)
    except ValueError as error:
        print(f"ema-server: {error}", file=sys.stderr)
        return 2

    import uvicorn

    from . import create_app

    logging.basicConfig(level=config.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(config=config), host=config.host, port=config.port, workers=1,
                log_level=config.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
