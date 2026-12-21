"""The OpenAI speech request and OpenAI-shaped errors."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import SAMPLE_RATES


class Voice(BaseModel):
    id: str


class SpeechRequest(BaseModel):
    """`POST /v1/audio/speech`. `model`, `voice` and `instructions` are accepted and ignored: EMA has one voice."""

    model_config = ConfigDict(extra="ignore")

    input: str
    model: str = "ema-lightning"
    voice: str | Voice = "ema"
    instructions: str | None = None
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    stream_format: Literal["audio", "sse"] = "audio"
    sample_rate: Literal[SAMPLE_RATES] | None = None  # extension; None is 24000 for pcm, else the server's setting
    seed: int | None = Field(None, ge=0)  # extension; None is random


class OpenAIError(Exception):
    """An error answered as `{"error": {"message", "type", "param", "code"}}` with `status`."""

    def __init__(self, status, message, type="invalid_request_error", param=None, code=None):
        super().__init__(message)
        self.status, self.message, self.type, self.param, self.code = status, message, type, param, code

    def body(self):
        return {"error": {"message": self.message, "type": self.type, "param": self.param, "code": self.code}}


def invalid(message, param=None, code="invalid_value"):
    return OpenAIError(400, message, "invalid_request_error", param, code)


def unauthorized():
    return OpenAIError(401, "Incorrect or missing API key. Send it as 'Authorization: Bearer <key>'.",
                       "invalid_request_error", None, "invalid_api_key")


def busy(limit):
    return OpenAIError(429, f"The server is already making {limit} streams; try again shortly.",
                       "rate_limit_error", None, "rate_limit_exceeded")


def too_large(limit):
    return OpenAIError(413, f"The request body is larger than {limit} bytes.", "invalid_request_error", None,
                       "request_too_large")


def not_ready():
    return OpenAIError(503, "The model is still warming up; try again shortly.", "server_error", None,
                       "server_not_ready")


def from_validation(errors):
    """A 400 from pydantic's errors (FastAPI would answer 422)."""
    error = errors[0] if errors else {}
    loc = [str(p) for p in error.get("loc", ())]
    param = loc[1] if len(loc) > 1 and loc[0] == "body" else (loc[-1] if loc else None)
    message = error.get("msg", "Invalid request")
    if param and not param.isdigit():
        message = f"{param}: {message}"
    else:
        param = None
    return invalid(message, param, error.get("type"))
