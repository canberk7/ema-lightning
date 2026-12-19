"""Server settings: environment variables, overridden by command-line flags of the same name."""
import os
from dataclasses import dataclass, fields
from types import UnionType
from typing import Union, get_args, get_origin

SAMPLE_RATES = (48000, 24000, 16000, 8000)  # EMA's sample rates
LOG_LEVELS = ("critical", "error", "warning", "info", "debug")


@dataclass(frozen=True)
class ServerConfig:
    """Every setting has an environment variable: `port` is `EMA_PORT`, `max_streams` is `EMA_MAX_STREAMS`."""

    host: str = "127.0.0.1"
    port: int = 8000
    device: str = "auto"
    lightning: bool | None = None  # None: on with CUDA
    batch_size: int | None = None  # None: measured by EMA
    sample_rate: int = 24000
    max_input_chars: int = 4096
    max_streams: int | None = None  # None: 64 on CUDA, 8 on a CPU
    api_key: str | None = None
    cors_origins: tuple[str, ...] = ()
    warmup: bool = True
    strict_formats: bool = False
    log_level: str = "info"

    def __post_init__(self):
        if not 0 < self.port < 65536:
            raise ValueError("port must be from 1 to 65535")
        if self.sample_rate not in SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {SAMPLE_RATES}")
        for name in ("batch_size", "max_streams", "max_input_chars"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.log_level not in LOG_LEVELS:
            raise ValueError(f"log_level must be one of {LOG_LEVELS}")
        if self.api_key == "":
            object.__setattr__(self, "api_key", None)
        object.__setattr__(self, "cors_origins", tuple(self.cors_origins))

    @classmethod
    def from_env(cls, env=None, **overrides):
        """Settings from `EMA_*` variables; keyword arguments that are not None win."""
        env = os.environ if env is None else env
        values = {}
        for f in fields(cls):
            raw = env.get(f"EMA_{f.name.upper()}")
            if raw is not None and raw.strip() != "":
                values[f.name] = _parse(f, raw.strip())
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def streams_for(self, device_type):
        """How many streams may run at once on this device."""
        return self.max_streams or (64 if device_type == "cuda" else 8)


def _parse(field, raw):
    """An environment value read as its field's type (`int | None` as int, and so on)."""
    name = f"EMA_{field.name.upper()}"
    kind = next(t for t in (get_args(field.type) if get_origin(field.type) in (Union, UnionType) else (field.type,))
                if t is not type(None))
    if kind is bool:
        return parse_bool(raw, name)
    if kind is int:
        try:
            return int(raw)
        except ValueError:
            raise ValueError(f"{name} must be an integer, not {raw!r}") from None
    if get_origin(kind) is tuple:
        return parse_origins(raw)
    return raw.lower() if field.name == "log_level" else raw


def parse_bool(raw, name="value"):
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be on or off (1/0, true/false, yes/no), not {raw!r}")


def parse_origins(raw):
    return tuple(o.strip() for o in raw.split(",") if o.strip())

