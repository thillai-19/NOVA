from .config import Settings, settings
from .logger import setup_logging

__all__ = [
    "Settings",
    "settings",
    "setup_logging",
    "VoicePipeline",
    "PipelineState",
    "PipelineTiming",
    "InteractionResult",
]


def __getattr__(name: str):
    if name in ("VoicePipeline", "PipelineState", "PipelineTiming", "InteractionResult"):
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
