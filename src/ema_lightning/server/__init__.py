"""An OpenAI-compatible speech server for EMA Lightning: `POST /v1/audio/speech` and friends.

Needs the `server` extra (`python -m pip install "ema-lightning[server]"`); run it with `ema-server`.
"""


def create_app(tts=None, config=None):
    """The FastAPI app. `tts` is any object with EMA's `stream()`; without it, startup loads `EMA(config.device)`."""
    from .app import create_app

    return create_app(tts, config)


__all__ = ["create_app"]
