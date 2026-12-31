"""Ducking's audio engine: cleans up a two-microphone conversation.

Most callers need only `clean_pair`. `DuckingCore` adds edit plans, theme music,
and stable error codes for the Backstory podcast app.
"""

from .contracts import (
    CORE_API_VERSION,
    NATURAL_CLEANUP,
    PODCAST_READY,
    AudioCore,
    AudioMetadata,
    CoreErrorCode,
    CoreProcessingError,
    CoreWarning,
    EditInterval,
    OutputAsset,
    OutputKind,
    OutputTargets,
    ProcessingSettings,
    QualityMeasurements,
    RenderRequest,
    RenderResult,
    SourceAsset,
    SourceRole,
    ThemeAssets,
    TrimSuggestion,
    WarningCode,
    contract_to_dict,
)
from .pipeline import CleanedPair, QualityError, clean_pair
from .service import ENGINE_VERSION, DuckingCore

__version__ = ENGINE_VERSION

__all__ = [
    "CORE_API_VERSION",
    "ENGINE_VERSION",
    "NATURAL_CLEANUP",
    "PODCAST_READY",
    "AudioCore",
    "AudioMetadata",
    "CleanedPair",
    "CoreErrorCode",
    "CoreProcessingError",
    "CoreWarning",
    "DuckingCore",
    "EditInterval",
    "OutputAsset",
    "OutputKind",
    "OutputTargets",
    "ProcessingSettings",
    "QualityError",
    "QualityMeasurements",
    "RenderRequest",
    "RenderResult",
    "SourceAsset",
    "SourceRole",
    "ThemeAssets",
    "TrimSuggestion",
    "WarningCode",
    "clean_pair",
    "contract_to_dict",
]
