"""
Shared ASR pipeline stage functions.

Extracts the 3-stage WhisperX pipeline (transcribe -> align -> diarize) into
reusable functions consumed by both the legacy FastAPI endpoints and the
Ray Serve deployments.
"""

import os
import gc
import copy
import json
import math
import time
import logging
import threading
import warnings
from contextlib import contextmanager
from typing import Optional, Dict, Any, Tuple, List
from app.egyptian_model import MODEL_ID as EGYPTIAN_MODEL_ID, prepare_egyptian_model

# Suppress pyannote's torchcodec warning -- we decode audio via whisperx.load_audio (ffmpeg),
# not pyannote's built-in decoder, so the missing torchcodec is irrelevant.
warnings.filterwarnings("ignore", message=".*torchcodec.*")

import numpy as np
import torch
import whisperx
from whisperx.audio import SAMPLE_RATE
from whisperx.diarize import DiarizationPipeline
from whisperx.vads import Vad, Pyannote

from app import cancellation, fast_alignment
from app.shared_embeddings import share_embedding_passes
from app.speakers import SpeakerTurns, assign_speakers

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (read once at import time, same as before)
# ---------------------------------------------------------------------------
def _env_or_none(name: str) -> Optional[str]:
    """Read an env var, treating unset OR empty/whitespace as None.

    Compose forwards optional vars as `${VAR:-}`, which sets them to an empty
    string rather than leaving them unset, so a plain os.getenv() would return
    "" and downstream float() would crash. Normalize that to None here.
    """
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return value.strip()


def _env_int(name: str, default: int) -> int:
    """Integer env var; unset, empty or unparseable values give the default."""
    value = _env_or_none(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning(f"{name}={value!r} is not an integer; using {default}")
        return default


DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16" if DEVICE == "cuda" else "int8")
BATCH_SIZE = _env_int("BATCH_SIZE", 16 if DEVICE == "cuda" else 2)
# Device for the Wav2Vec2 alignment stage. Defaults to DEVICE; set
# ALIGN_DEVICE=cpu to keep alignment off the GPU and reduce VRAM at the cost
# of slower word timestamps (issue #32).
ALIGN_DEVICE = os.getenv("ALIGN_DEVICE", "").strip().lower() or DEVICE
# Drop the alignment model right after each alignment step instead of keeping
# it cached. With ALIGN_DEVICE=cuda it otherwise holds its VRAM (about 1.2 GB
# for the Arabic XLSR model) through diarization, which raises the job's peak.
# Each job then loads it again (seconds, from the local cache).
ALIGN_UNLOAD_AFTER_USE = os.getenv("ALIGN_UNLOAD_AFTER_USE", "false").strip().lower() in (
    "1", "true", "yes", "on"
)
HF_TOKEN = os.getenv("HF_TOKEN", None)
CACHE_DIR = os.getenv("CACHE_DIR", "/.cache")


# Model selection.
#   PRELOAD_MODEL: Whisper model loaded at startup. Unset or empty means no
#       preload.
#   DEFAULT_MODEL: model used when a request names none. Falls back to
#       PRELOAD_MODEL, then to large-v3, so an empty PRELOAD_MODEL disables
#       preloading without leaving requests without a model (issue: Speakr
#       #409). Both are read through _env_or_none because compose forwards
#       unset variables as empty strings.
#   ALLOWED_MODELS: optional comma-separated list; when set, requests may only
#       name these models (the default model is always allowed).
#   MAX_LOADED_MODELS: optional cap on Whisper models kept in memory at once;
#       the least recently used idle model is unloaded to make room. 0 = no cap.
BUILTIN_DEFAULT_MODEL = "large-v3"
PRELOAD_MODEL = _env_or_none("PRELOAD_MODEL")
_CONFIGURED_DEFAULT_MODEL = _env_or_none("DEFAULT_MODEL") or PRELOAD_MODEL or BUILTIN_DEFAULT_MODEL
DEFAULT_MODEL = _CONFIGURED_DEFAULT_MODEL  # resolved to a canonical name below
MAX_LOADED_MODELS = max(0, _env_int("MAX_LOADED_MODELS", 0))

# Select the process-wide Whisper decoder before any model is loaded.
WHISPER_DECODE_MODE = os.getenv("WHISPER_DECODE_MODE", "batched").strip().lower()
if WHISPER_DECODE_MODE not in ("batched", "native"):
    raise ValueError("WHISPER_DECODE_MODE must be either 'batched' or 'native'.")


def _read_positive_int(name: str, default: int) -> int:
    """Read an optional positive decoder integer; blanks use the default."""
    # Validate before any cached model can be constructed.
    try:
        value = int(_env_or_none(name) or str(default))
    except ValueError:
        raise ValueError(f"{name} must be a positive integer.") from None

    # Reject zero and negative candidate counts.
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _read_native_temperatures() -> Tuple[float, ...]:
    """Read a finite temperature sequence; unset or blank uses the default."""
    # Preserve CSV order and reject empty tokens instead of dropping them.
    value = _env_or_none("WHISPER_NATIVE_TEMPERATURES") or "0.0,0.2,0.4,0.6,0.8,1.0"
    try:
        temperatures = tuple(float(token.strip()) for token in value.split(","))
    except ValueError:
        raise ValueError("WHISPER_NATIVE_TEMPERATURES must contain floats between 0 and 1.") from None

    # Reject non-finite numbers before constructing decoder options.
    if any(not math.isfinite(item) or not 0 <= item <= 1 for item in temperatures):
        raise ValueError("WHISPER_NATIVE_TEMPERATURES must contain finite floats between 0 and 1.")
    return temperatures


def _read_native_condition_on_previous_text() -> bool:
    """Read a strict optional boolean for context within one native call."""
    # Normalize the established boolean spellings and default blank values.
    value = (_env_or_none("WHISPER_NATIVE_CONDITION_ON_PREVIOUS_TEXT") or "false").lower()
    if value in ("true", "1", "yes", "on"):
        return True
    if value in ("false", "0", "no", "off"):
        return False
    raise ValueError("WHISPER_NATIVE_CONDITION_ON_PREVIOUS_TEXT must be a boolean.")


# Read decoder controls once; native context never crosses outer VAD chunks.
WHISPER_BEAM_SIZE = _read_positive_int("WHISPER_BEAM_SIZE", 5)
WHISPER_NATIVE_BEST_OF = _read_positive_int("WHISPER_NATIVE_BEST_OF", 5)
WHISPER_NATIVE_TEMPERATURES = _read_native_temperatures()
WHISPER_NATIVE_CONDITION_ON_PREVIOUS_TEXT = _read_native_condition_on_previous_text()
WHISPER_NATIVE_PROMPT_SCOPE = (_env_or_none("WHISPER_NATIVE_PROMPT_SCOPE") or "first").lower()

# Validate prompt scope before any request can reach a decoder.
if WHISPER_NATIVE_PROMPT_SCOPE not in ("first", "all"):
    raise ValueError("WHISPER_NATIVE_PROMPT_SCOPE must be either 'first' or 'all'.")


def _read_vad_chunk_size() -> int:
    """Read and validate the process-wide ASR VAD chunk size."""
    value = os.getenv("VAD_CHUNK_SIZE", "30")

    # Reject malformed startup configuration before models can be constructed.
    try:
        chunk_size = int(value)
    except ValueError as error:
        raise ValueError("VAD_CHUNK_SIZE must be an integer.") from error

    # Keep chunks in the supported range so deployments fail clearly at startup.
    if not 5 <= chunk_size <= 60:
        raise ValueError("VAD_CHUNK_SIZE must be between 5 and 60.")
    return chunk_size


def _read_finite_float(name: str, default: str) -> float:
    """Read one finite float used by process-wide ASR configuration."""
    value = os.getenv(name, default)

    # Reject malformed startup configuration before models can be constructed.
    try:
        threshold = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a float.") from error

    # Reject non-finite values before domain-specific bounds are checked.
    if not math.isfinite(threshold):
        raise ValueError(f"{name} must be a finite float.")
    return threshold


# Read these once so every cached Whisper model in this process shares VAD settings.
VAD_METHOD = (_env_or_none("VAD_METHOD") or "pyannote").lower()

# Reject unsupported backends before WhisperX can construct a model.
if VAD_METHOD not in ("pyannote", "silero"):
    raise ValueError("VAD_METHOD must be either 'pyannote' or 'silero'.")

# Preserve the fork's chunk and threshold defaults for either VAD backend.
VAD_CHUNK_SIZE = _read_vad_chunk_size()
VAD_ONSET = _read_finite_float("VAD_ONSET", ".500")
VAD_OFFSET = _read_finite_float("VAD_OFFSET", ".363")

# Keep offset below onset and respect WhisperX's strict onset bounds.
if not (0 < VAD_ONSET < 1 and 0 <= VAD_OFFSET <= VAD_ONSET):
    raise ValueError("VAD thresholds must satisfy 0 <= VAD_OFFSET <= VAD_ONSET < 1 and 0 < VAD_ONSET.")

# Read these once so native decodes and constructed batched options share settings.
NO_SPEECH_THRESHOLD = _read_finite_float("NO_SPEECH_THRESHOLD", "0.6")
COMPRESSION_RATIO_THRESHOLD = _read_finite_float(
    "COMPRESSION_RATIO_THRESHOLD", "2.4"
)
LOG_PROB_THRESHOLD = _read_finite_float("LOG_PROB_THRESHOLD", "-1.0")

# Apply service-level safety bounds before decoder options are constructed.
if not 0 <= NO_SPEECH_THRESHOLD <= 1:
    raise ValueError("NO_SPEECH_THRESHOLD must be between 0 and 1.")
if COMPRESSION_RATIO_THRESHOLD <= 0:
    raise ValueError("COMPRESSION_RATIO_THRESHOLD must be greater than 0.")
if LOG_PROB_THRESHOLD > 0:
    raise ValueError("LOG_PROB_THRESHOLD must be less than or equal to 0.")

# Idle model eviction. Set MODEL_KEEP_ALIVE_SECONDS > 0 to unload Whisper,
# alignment and diarization models that have not been used in that many
# seconds. Floor of 30s on the sweep interval to avoid pegging a thread on
# tight loops.
MODEL_KEEP_ALIVE_SECONDS = _env_int("MODEL_KEEP_ALIVE_SECONDS", 0)
MODEL_EVICTION_INTERVAL_SECONDS = max(
    30, _env_int("MODEL_EVICTION_INTERVAL_SECONDS", 60)
)

# Diarization hyperparameter tuning (pyannote community-1).
# All unset by default -> the pipeline runs with the model's published defaults,
# so behaviour is unchanged unless you opt in.
#
#   DIARIZE_CLUSTERING_THRESHOLD: the main lever for merged/missed speakers.
#       community-1 default is 0.6. Lower it (e.g. 0.5) to split voices more
#       aggressively when distinct speakers share one label; raise it to merge
#       more (fewer phantom speakers). Useful range ~0.4-0.8.
#   DIARIZE_MIN_DURATION_OFF: non-speech gaps shorter than this (seconds) are
#       filled, MERGING the turns on either side. community-1 default is 0.0.
#       RAISE it (e.g. 0.1-0.5) to suppress over-segmentation; lowering below
#       0.0 is not possible, so it does not help recover rapid turns -- use the
#       clustering threshold for that.
#   DIARIZE_PARAM_OVERRIDES: escape hatch -- a JSON object deep-merged into the
#       pipeline's instantiated parameters, for any key the two vars above don't
#       cover. The exact schema is logged at pipeline load (see logs).
DIARIZE_CLUSTERING_THRESHOLD = _env_or_none("DIARIZE_CLUSTERING_THRESHOLD")
DIARIZE_MIN_DURATION_OFF = _env_or_none("DIARIZE_MIN_DURATION_OFF")
DIARIZE_PARAM_OVERRIDES = _env_or_none("DIARIZE_PARAM_OVERRIDES")

# When True, words/segments that fall outside every diarization turn are assigned
# the *nearest* speaker instead of being left unlabeled. Fixes "orphan" segments
# (e.g. a closing line with no speaker tag) at the cost of occasionally labeling
# a long silence. Default False preserves the prior behaviour.
DIARIZE_FILL_NEAREST = os.getenv("DIARIZE_FILL_NEAREST", "false").strip().lower() in (
    "1", "true", "yes", "on",
)

# ASR backend selection. "whisper" (default) is the faster-whisper/CTranslate2
# path. "qwen3" transcribes with Qwen3-ASR and aligns with the Qwen3 forced
# aligner (language-agnostic, useful for code-switched audio); it ignores the
# requested Whisper model name and does not support task=translate.
ASR_BACKEND = (_env_or_none("ASR_BACKEND") or "whisper").lower()

# When True, segments are rebuilt at speaker-change boundaries after
# diarization, so rapid turns are not merged into one speaker's segment.
# Always applied on the qwen3 backend (its pre-diarization segments come from
# silence gaps alone); opt-in for the whisper backend because it changes the
# segment shape existing users are accustomed to.
RESEGMENT_BY_SPEAKER = (
    os.getenv("RESEGMENT_BY_SPEAKER", "false").strip().lower()
    in ("1", "true", "yes", "on")
)

# What a failed diarization does to the response. "flag" (default) returns
# the transcript without speakers and marks it with a "diarization" status;
# "fail" makes the request fail with an error.
DIARIZE_ON_ERROR = (_env_or_none("DIARIZE_ON_ERROR") or "flag").lower()
if DIARIZE_ON_ERROR not in ("flag", "fail"):
    logger.warning(f"DIARIZE_ON_ERROR={DIARIZE_ON_ERROR!r} is not flag or fail; using flag")
    DIARIZE_ON_ERROR = "flag"


class DiarizationError(RuntimeError):
    """Diarization failed and DIARIZE_ON_ERROR=fail."""


def _is_out_of_memory(exc: BaseException) -> bool:
    # pyannote reports a full GPU as MemoryError("batch_size (32) is probably
    # too large ...").
    if isinstance(exc, MemoryError):
        return True
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(exc, oom_type):
        return True
    return "out of memory" in str(exc).lower()


def get_canonical_models() -> list:
    """
    Canonical model names accepted by the underlying faster-whisper engine.

    Sourced from faster_whisper.available_models() so this list stays in sync
    with whatever version of faster-whisper is installed, instead of being
    hardcoded here.
    """
    try:
        from faster_whisper import available_models
        return list(available_models())
    except Exception:
        # Defensive fallback if the import surface ever changes upstream.
        return [
            "tiny.en", "tiny", "base.en", "base", "small.en", "small",
            "medium.en", "medium", "large-v1", "large-v2", "large-v3", "large",
            "distil-large-v2", "distil-medium.en", "distil-small.en",
            "distil-large-v3", "distil-large-v3.5", "large-v3-turbo", "turbo",
        ]


class InvalidModelError(ValueError):
    """A requested model name the service cannot or may not load (HTTP 400)."""


# OpenAI-style aliases → canonical faster-whisper names. These are kept for
# backwards compatibility on the request path; new clients should use the
# canonical names returned by /v1/models. `whisper-1` is filled in below,
# once the default model is known.
_STATIC_ALIASES = {
    "whisper-large-v3": "large-v3",
    "whisper-large-v2": "large-v2",
    "whisper-medium": "medium",
    "whisper-small": "small",
    "whisper-base": "base",
    "whisper-tiny": "tiny",
}
_HF_REPO_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")


def _is_hf_repo_id(name: str) -> bool:
    """`org/repo` Hugging Face ids, which faster-whisper downloads."""
    parts = name.split("/")
    return (
        len(parts) == 2
        and all(parts)
        and all(set(part) <= _HF_REPO_CHARS for part in parts)
    )


def _map_alias(name: str) -> str:
    """Apply aliases and the `whisper-<canonical>` prefix; no validation."""
    if name == "whisper-1":
        return _MODEL_ALIASES["whisper-1"]
    if name in _STATIC_ALIASES:
        return _STATIC_ALIASES[name]
    if name.startswith("whisper-"):
        stripped = name[len("whisper-"):]
        if stripped in set(get_canonical_models()):
            return stripped
    return name


def is_loadable_model(name: str) -> bool:
    """True for names faster-whisper can load: canonical sizes, `org/repo`
    Hugging Face ids and existing local model directories."""
    if not name:
        return False
    return (
        name in set(get_canonical_models())
        or _is_hf_repo_id(name)
        or os.path.isdir(name)
    )


def _resolve_default(raw: str) -> str:
    """Canonical form of a configured default; an unusable value falls back
    to the built-in default with a warning, so a typo cannot fail every
    request that names no model."""
    name = raw.strip()
    if name == "whisper-1":
        name = _OPENAI_WHISPER1_MODEL or BUILTIN_DEFAULT_MODEL
    name = _STATIC_ALIASES.get(name, name)
    if name.startswith("whisper-") and name[len("whisper-"):] in set(get_canonical_models()):
        name = name[len("whisper-"):]
    if not is_loadable_model(name):
        logger.warning(
            f"Default model {raw!r} is not a model this service can load; "
            f"using {BUILTIN_DEFAULT_MODEL}. Accepted: "
            f"{', '.join(get_canonical_models())}, a Hugging Face id (org/repo) "
            "or a local model directory."
        )
        return BUILTIN_DEFAULT_MODEL
    return name


_OPENAI_WHISPER1_MODEL = _env_or_none("OPENAI_WHISPER1_MODEL")
DEFAULT_MODEL = _resolve_default(_CONFIGURED_DEFAULT_MODEL)
_MODEL_ALIASES = dict(_STATIC_ALIASES)
# whisper-1 maps to OPENAI_WHISPER1_MODEL, else the default. A value that is
# itself "whisper-1" would point the alias at itself, so it is resolved as a
# default (which never returns "whisper-1").
_MODEL_ALIASES["whisper-1"] = (
    _resolve_default(_OPENAI_WHISPER1_MODEL) if _OPENAI_WHISPER1_MODEL else DEFAULT_MODEL
)

ALLOWED_MODELS: List[str] = []
for _entry in (_env_or_none("ALLOWED_MODELS") or "").split(","):
    _entry = _entry.strip()
    if _entry:
        _mapped = _map_alias(_entry)
        if _mapped not in ALLOWED_MODELS:
            ALLOWED_MODELS.append(_mapped)


def resolve_model_name(model: Optional[str]) -> str:
    """
    Resolve a user-supplied model identifier to the name the engine loads.

    Empty or whitespace falls back to DEFAULT_MODEL. Canonical names
    (tiny, large-v3, distil-medium.en, ...) pass through; OpenAI-style aliases
    (whisper-1, whisper-large-v3, ...) map to canonical names. Hugging Face
    ids (org/repo) and local model directories are accepted. Anything else,
    or a model outside ALLOWED_MODELS, raises InvalidModelError, which the
    endpoints return as HTTP 400.
    """
    name = (model or "").strip()
    if not name:
        return DEFAULT_MODEL
    resolved = _map_alias(name)
    if not is_loadable_model(resolved):
        raise InvalidModelError(
            f"Unknown model {name!r}. Accepted: {', '.join(list_available_models())}, "
            "a Hugging Face id (org/repo) or a local model directory."
        )
    if ALLOWED_MODELS and resolved not in ALLOWED_MODELS and resolved != DEFAULT_MODEL:
        raise InvalidModelError(
            f"Model {name!r} is not allowed on this server. Allowed: "
            f"{', '.join(list_available_models())}."
        )
    return resolved


def list_available_models() -> List[str]:
    """Canonical model names clients may request (ALLOWED_MODELS applied)."""
    if ALLOWED_MODELS:
        names = list(ALLOWED_MODELS)
        if DEFAULT_MODEL not in names:
            names.insert(0, DEFAULT_MODEL)
        return names
    return get_canonical_models()


def describe_model_settings() -> str:
    """One line for the startup log."""
    parts = [
        f"default model: {DEFAULT_MODEL}",
        f"preload: {PRELOAD_MODEL or 'none'}",
    ]
    if ALLOWED_MODELS:
        parts.append(f"allowed models: {', '.join(ALLOWED_MODELS)}")
    if MAX_LOADED_MODELS:
        parts.append(f"max loaded models: {MAX_LOADED_MODELS}")
    return ", ".join(parts)


if _CONFIGURED_DEFAULT_MODEL != DEFAULT_MODEL:
    logger.info(f"Default model {_CONFIGURED_DEFAULT_MODEL!r} resolves to {DEFAULT_MODEL!r}")
for _entry in ALLOWED_MODELS:
    if not is_loadable_model(_entry):
        logger.warning(f"ALLOWED_MODELS entry {_entry!r} is not a model this service can load")


_model_load_lock = threading.Lock()
_transcription_lock = threading.Lock()
_decoder_configuration_log_lock = threading.Lock()
_decoder_configuration_logged = False


def log_decoder_configuration_once() -> None:
    """Log resolved decoder settings once after the process logger is ready."""
    global _decoder_configuration_logged

    # Serialize the guard so concurrent model loads cannot duplicate this summary.
    with _decoder_configuration_log_lock:
        if _decoder_configuration_logged:
            return
        logger.info(
            "Whisper decoder configuration: mode=%s no_speech=%s "
            "compression_ratio=%s log_prob=%s beam_size=%s read_once=true "
            "native_only_temperatures=%s native_only_best_of=%s "
            "native_only_condition_on_previous_text=%s native_only_prompt_scope=%s",
            WHISPER_DECODE_MODE,
            NO_SPEECH_THRESHOLD,
            COMPRESSION_RATIO_THRESHOLD,
            LOG_PROB_THRESHOLD,
            WHISPER_BEAM_SIZE,
            WHISPER_NATIVE_TEMPERATURES,
            WHISPER_NATIVE_BEST_OF,
            WHISPER_NATIVE_CONDITION_ON_PREVIOUS_TEXT,
            WHISPER_NATIVE_PROMPT_SCOPE,
        )
        _decoder_configuration_logged = True

# Short-held lock for the Whisper model cache, its last-used times and in-use
# counts. Loading a model takes _model_load_lock (which serialises the slow
# loads); requests for a model that is already loaded only take this one, so
# they never wait behind another model's load.
_whisper_state_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Model caches
# ---------------------------------------------------------------------------
_whisper_models: Dict[str, Any] = {}
_whisper_models_last_used: Dict[str, float] = {}
# Requests currently using each Whisper model; such a model is never unloaded
# by the MAX_LOADED_MODELS cap or the idle sweep.
_whisper_models_in_use: Dict[str, int] = {}
_align_models: Dict[str, Tuple[Any, Any]] = {}
_align_models_last_used: Dict[str, float] = {}
_diarize_pipeline: Optional[DiarizationPipeline] = None
_diarize_last_used: Optional[float] = None

_eviction_thread_lock = threading.Lock()
_eviction_thread_started = False


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------
def clear_gpu_memory():
    """Clear GPU memory cache to prevent VRAM buildup."""
    if DEVICE == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        logger.debug("GPU memory cache cleared")


# ---------------------------------------------------------------------------
# Stage 0 -- model loading
# ---------------------------------------------------------------------------
def _count_eviction(model_name: str) -> None:
    try:
        from app import metrics as prom_metrics
        prom_metrics.MODEL_EVICTIONS_TOTAL.labels(model=model_name).inc()
    except Exception:
        pass


def _make_room_for(model_name: str) -> bool:
    """With MAX_LOADED_MODELS set, unload least recently used idle Whisper
    models until one more fits. Caller holds _whisper_state_lock. Returns True
    if anything was unloaded."""
    if MAX_LOADED_MODELS <= 0:
        return False
    evicted = False
    while len(_whisper_models) >= MAX_LOADED_MODELS:
        idle = [
            name for name in _whisper_models
            if name != model_name and not _whisper_models_in_use.get(name)
        ]
        if not idle:
            logger.warning(
                f"MAX_LOADED_MODELS={MAX_LOADED_MODELS} reached and every loaded "
                f"model is in use; loading {model_name} above the cap"
            )
            break
        victim = min(idle, key=lambda name: _whisper_models_last_used.get(name, 0.0))
        logger.info(f"Unloading model {victim} to stay within MAX_LOADED_MODELS={MAX_LOADED_MODELS}")
        del _whisper_models[victim]
        _whisper_models_last_used.pop(victim, None)
        _count_eviction(victim)
        evicted = True
    return evicted


def _take_cached(model_name: str, acquire: bool):
    """The cached model (marked used, and in use if acquire), or None.
    Caller holds _whisper_state_lock."""
    model = _whisper_models.get(model_name)
    if model is None:
        return None
    _whisper_models_last_used[model_name] = time.time()
    if acquire:
        _whisper_models_in_use[model_name] = _whisper_models_in_use.get(model_name, 0) + 1
    return model


def load_whisper_model(model_name: str, _acquire: bool = False):
    """Load WhisperX model with caching (thread-safe).

    With _acquire=True the model is also marked in use (see use_whisper_model)
    in the same step, so it cannot be unloaded between loading and use.
    """
    with _whisper_state_lock:
        model = _take_cached(model_name, _acquire)
    if model is None:
        with _model_load_lock:
            # Recheck the cache and reserve space without holding it during loading.
            with _whisper_state_lock:
                model = _take_cached(model_name, _acquire)
                freed = False if model is not None else _make_room_for(model_name)
            if model is None:
                if freed:
                    clear_gpu_memory()
                # Cover lazy and programmatic use that bypasses application startup.
                log_decoder_configuration_once()

                # Record immutable ASR VAD settings only when this cache entry is built.
                logger.info("Loading WhisperX model: %s", model_name)
                logger.info(
                    "ASR VAD configuration: method=%s chunk_size=%d onset=%.3f offset=%.3f",
                    VAD_METHOD,
                    VAD_CHUNK_SIZE,
                    VAD_ONSET,
                    VAD_OFFSET,
                )
                # Configure batched TranscriptionOptions during model construction.
                asr_options = {
                    "beam_size": WHISPER_BEAM_SIZE,
                    "no_speech_threshold": NO_SPEECH_THRESHOLD,
                    "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD,
                    "log_prob_threshold": LOG_PROB_THRESHOLD,
                }

                # Prepare only the pinned Egyptian model through the existing load path.
                model_path = prepare_egyptian_model(CACHE_DIR) if model_name == EGYPTIAN_MODEL_ID else model_name

                # Load the checked artifact with the same backend and decoding settings.
                loaded = whisperx.load_model(
                    model_path,
                    device=DEVICE,
                    compute_type=COMPUTE_TYPE,
                    download_root=CACHE_DIR,
                    vad_method=VAD_METHOD,
                    vad_options={
                        "chunk_size": VAD_CHUNK_SIZE,
                        "vad_onset": VAD_ONSET,
                        "vad_offset": VAD_OFFSET,
                    },
                    asr_options=asr_options,
                )
                logger.info(f"Model {model_name} loaded successfully")
                # Pre-register the eviction counter time series for this model
                # so the row appears in /metrics with value 0 from the moment
                # the model is loaded, instead of only after the first eviction.
                try:
                    from app import metrics as prom_metrics
                    prom_metrics.MODEL_EVICTIONS_TOTAL.labels(model=model_name)
                except Exception:
                    pass
                with _whisper_state_lock:
                    _whisper_models[model_name] = loaded
                    model = _take_cached(model_name, _acquire)
    _ensure_eviction_thread()
    return model


@contextmanager
def use_whisper_model(model_name: str):
    """Load (or reuse) a Whisper model and keep it loaded while in use."""
    model = load_whisper_model(model_name, _acquire=True)
    try:
        yield model
    finally:
        with _whisper_state_lock:
            remaining = _whisper_models_in_use.get(model_name, 0) - 1
            if remaining > 0:
                _whisper_models_in_use[model_name] = remaining
            else:
                _whisper_models_in_use.pop(model_name, None)
            _whisper_models_last_used[model_name] = time.time()


def preload_whisper_model(where: str = "startup") -> Optional[str]:
    """Preload PRELOAD_MODEL, if set. Never raises: a failed preload is logged
    and the model loads on the first request that needs it.

    Skipped on the qwen3 and external backends, whose transcription does not
    use a Whisper model (only task=translate does, loaded on demand).
    """
    if not PRELOAD_MODEL:
        logger.info(f"{where}: no PRELOAD_MODEL set; models load on first use (default: {DEFAULT_MODEL})")
        return None
    if ASR_BACKEND in ("qwen3", "external"):
        logger.info(
            f"{where}: ASR_BACKEND={ASR_BACKEND} does not transcribe with a Whisper model; "
            f"skipping the preload of {PRELOAD_MODEL}"
        )
        return None
    try:
        name = _resolve_default(PRELOAD_MODEL)
        logger.info(f"{where}: preloading model {name}")
        load_whisper_model(name)
        logger.info(f"{where}: preloaded model {name}")
        return name
    except Exception as e:
        logger.error(f"{where}: failed to preload model {PRELOAD_MODEL!r}: {e}")
        return None


def _ensure_eviction_thread():
    """Lazily start the idle-model eviction daemon (no-op if disabled)."""
    global _eviction_thread_started
    if MODEL_KEEP_ALIVE_SECONDS <= 0 or _eviction_thread_started:
        return
    with _eviction_thread_lock:
        if _eviction_thread_started:
            return
        t = threading.Thread(
            target=_eviction_loop, daemon=True, name="model-evictor"
        )
        t.start()
        _eviction_thread_started = True
        logger.info(
            f"Idle model eviction enabled: unload after "
            f"{MODEL_KEEP_ALIVE_SECONDS}s idle, sweep every "
            f"{MODEL_EVICTION_INTERVAL_SECONDS}s"
        )


def _evict_from_cache(
    cache: dict,
    last_used: dict,
    label: str,
    now: float,
    with_metrics: bool = False,
    in_use: Optional[dict] = None,
    lock: Optional[threading.Lock] = None,
) -> bool:
    """Evict entries idle longer than MODEL_KEEP_ALIVE_SECONDS from a model cache.

    Snapshots last_used under the lock, then re-checks inside the lock before
    deleting to avoid racing against concurrent loaders.
    Returns True if at least one entry was evicted.
    """
    lock = lock or _model_load_lock
    with lock:
        snapshot = list(last_used.items())
    candidates = [k for k, last in snapshot
                  if now - last > MODEL_KEEP_ALIVE_SECONDS and k in cache]
    evicted_any = False
    for key in candidates:
        with lock:
            last = last_used.get(key, 0)
            if in_use and in_use.get(key):
                continue
            if key in cache and now - last > MODEL_KEEP_ALIVE_SECONDS:
                logger.info(f"Evicting idle {label} {key}")
                del cache[key]
                last_used.pop(key, None)
                evicted_any = True
                if with_metrics:
                    try:
                        from app import metrics as prom_metrics
                        prom_metrics.MODEL_EVICTIONS_TOTAL.labels(model=key).inc()
                    except Exception:
                        pass
    return evicted_any


def _eviction_loop():
    global _diarize_pipeline, _diarize_last_used
    while True:
        time.sleep(MODEL_EVICTION_INTERVAL_SECONDS)
        if MODEL_KEEP_ALIVE_SECONDS <= 0:
            continue
        now = time.time()
        # Keep active and waiting leases alive without blocking transcription.
        evicted_any = _evict_from_cache(
            _whisper_models, _whisper_models_last_used, "model", now, with_metrics=True,
            in_use=_whisper_models_in_use, lock=_whisper_state_lock,
        )
        evicted_any |= _evict_from_cache(
            _align_models, _align_models_last_used, "alignment model for language", now
        )

        # Sweep idle diarization pipeline (singleton).
        if (
            _diarize_last_used is not None
            and now - _diarize_last_used > MODEL_KEEP_ALIVE_SECONDS
        ):
            with _model_load_lock:
                if (
                    _diarize_last_used is not None
                    and now - _diarize_last_used > MODEL_KEEP_ALIVE_SECONDS
                    and _diarize_pipeline is not None
                ):
                    logger.info("Evicting idle diarization pipeline")
                    _diarize_pipeline = None
                    _diarize_last_used = None
                    evicted_any = True

        if evicted_any:
            clear_gpu_memory()
            # The evicted models' host memory stays in the process until the
            # malloc heap is trimmed.
            from app.memory import release_host_memory
            release_host_memory("model eviction")


fast_alignment.install()


def load_align_model(language_code: str):
    """Load alignment model with per-language caching (thread-safe)."""
    if language_code not in _align_models:
        with _model_load_lock:
            if language_code not in _align_models:
                logger.info(
                    f"Loading alignment model for language: {language_code} "
                    f"on {ALIGN_DEVICE}"
                )
                model_a, metadata = whisperx.load_align_model(
                    language_code=language_code,
                    device=ALIGN_DEVICE,
                    model_dir=CACHE_DIR,
                )
                _align_models[language_code] = (model_a, metadata)
                logger.info(f"Alignment model for {language_code} loaded")
    with _model_load_lock:
        _align_models_last_used[language_code] = time.time()
    _ensure_eviction_thread()
    return _align_models[language_code]


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Recursively merge `overrides` into `base` in place."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _set_scoped(params: dict, section: str, key: str, value: float) -> bool:
    """Set params[section][key]=value only if that exact path already exists."""
    sec = params.get(section)
    if isinstance(sec, dict) and key in sec:
        sec[key] = value
        return True
    return False


def _apply_diarize_tuning(pipeline_wrapper: DiarizationPipeline) -> None:
    """
    Apply env-configured hyperparameter overrides to the underlying pyannote
    pipeline. No-op unless at least one DIARIZE_* tuning var is set.

    Reads the pipeline's *actual* instantiated parameters and merges overrides
    into them, so this stays correct regardless of community-1's internal
    parameter schema. Any failure is logged and swallowed -- diarization then
    runs with published defaults rather than breaking.
    """
    if not any([DIARIZE_CLUSTERING_THRESHOLD, DIARIZE_MIN_DURATION_OFF, DIARIZE_PARAM_OVERRIDES]):
        return

    pyannote_pipeline = getattr(pipeline_wrapper, "model", None)
    if pyannote_pipeline is None:
        logger.warning("Diarization tuning requested but underlying pyannote pipeline not accessible; using defaults")
        return

    try:
        current = pyannote_pipeline.parameters(instantiated=True)
        params = copy.deepcopy(dict(current))
    except Exception as e:
        logger.warning(f"Could not read diarization pipeline parameters for tuning ({e}); using defaults")
        return

    logger.info(f"Diarization default hyperparameters: {params}")

    applied = []
    if DIARIZE_CLUSTERING_THRESHOLD is not None:
        try:
            val = float(DIARIZE_CLUSTERING_THRESHOLD)
        except ValueError:
            logger.warning(f"DIARIZE_CLUSTERING_THRESHOLD={DIARIZE_CLUSTERING_THRESHOLD!r} is not a number; ignoring")
        else:
            if _set_scoped(params, "clustering", "threshold", val):
                applied.append(f"clustering.threshold={val}")
            else:
                logger.warning(
                    "DIARIZE_CLUSTERING_THRESHOLD set but no clustering.threshold in pipeline "
                    "params (see logged schema above); ignoring"
                )
    if DIARIZE_MIN_DURATION_OFF is not None:
        try:
            val = float(DIARIZE_MIN_DURATION_OFF)
        except ValueError:
            logger.warning(f"DIARIZE_MIN_DURATION_OFF={DIARIZE_MIN_DURATION_OFF!r} is not a number; ignoring")
        else:
            if _set_scoped(params, "segmentation", "min_duration_off", val):
                applied.append(f"segmentation.min_duration_off={val}")
            else:
                logger.warning(
                    "DIARIZE_MIN_DURATION_OFF set but no segmentation.min_duration_off in pipeline "
                    "params (see logged schema above); ignoring"
                )
    if DIARIZE_PARAM_OVERRIDES:
        try:
            overrides = json.loads(DIARIZE_PARAM_OVERRIDES)
            if not isinstance(overrides, dict):
                raise ValueError("DIARIZE_PARAM_OVERRIDES must be a JSON object")
            _deep_merge(params, overrides)
            applied.append(f"json_overrides={overrides}")
        except Exception as e:
            logger.warning(f"DIARIZE_PARAM_OVERRIDES could not be applied ({e}); ignoring")

    if not applied:
        return

    try:
        pyannote_pipeline.instantiate(params)
        logger.info(f"Applied diarization hyperparameter overrides: {', '.join(applied)}")
    except Exception as e:
        logger.warning(f"Failed to apply diarization hyperparameter overrides ({e}); using defaults")


def load_diarize_pipeline() -> DiarizationPipeline:
    """Load diarization pipeline (singleton, thread-safe)."""
    global _diarize_pipeline, _diarize_last_used
    if _diarize_pipeline is None:
        with _model_load_lock:
            if _diarize_pipeline is None:
                logger.info("Loading diarization pipeline: pyannote/speaker-diarization-community-1")
                pipeline = DiarizationPipeline(
                    model_name="pyannote/speaker-diarization-community-1",
                    use_auth_token=HF_TOKEN,
                    device=torch.device(DEVICE),
                )
                _apply_diarize_tuning(pipeline)
                share_embedding_passes(getattr(pipeline, "model", None))
                _diarize_pipeline = pipeline
                logger.info("Diarization pipeline loaded")
    with _model_load_lock:
        _diarize_last_used = time.time()
    _ensure_eviction_thread()
    return _diarize_pipeline


@contextmanager
def _timed(stage: str, audio: np.ndarray):
    """Log how long a stage took for how much audio."""
    started = time.time()
    try:
        yield
    finally:
        logger.info(f"Timing: {stage} took {time.time() - started:.1f}s "
                    f"for {len(audio) / 16000:.0f}s of audio")


def _transcribe_in_batches(whisper_model, audio, options: Dict[str, Any]) -> dict:
    """Transcribe, with smaller batches when the GPU runs out of memory."""
    size = options["batch_size"]
    while True:
        try:
            return whisper_model.transcribe(audio, **{**options, "batch_size": size})
        except Exception as e:
            # The tokenizer is set for the language of a file and reset at the
            # end. After a failure it would be used for the next file as well.
            if getattr(whisper_model, "preset_language", None) is None:
                whisper_model.tokenizer = None
            if not _is_out_of_memory(e) or size <= 2:
                raise
            size = max(2, size // 2)
            clear_gpu_memory()
            logger.warning(f"Transcription ran out of memory; retrying with batch size {size}: {e}")


# ---------------------------------------------------------------------------
# Stage 1 -- Transcription
# ---------------------------------------------------------------------------
class NativeDecodeError(RuntimeError):
    """Expose native chunk failures without dependency-provided text."""


def _native_effective_language(
    whisper_model: Any, audio: np.ndarray, language: Optional[str]
) -> str:
    """Resolve one language for all native VAD chunks in a recording."""
    if language is not None:
        return language

    # Prefer the wrapper's configured language so token handling stays stable.
    preset_language = getattr(whisper_model, "preset_language", None)
    if preset_language:
        return preset_language

    # Reuse the tokenizer language selected when the wrapper was created.
    tokenizer_language = getattr(
        getattr(whisper_model, "tokenizer", None), "language_code", None
    )
    if tokenizer_language:
        return tokenizer_language

    # Detect once on the full recording so every chunk uses the same language.
    return whisper_model.detect_language(audio)


def _native_vad_chunks(whisper_model: Any, audio: np.ndarray) -> list:
    """Build native decode chunks with WhisperX's existing VAD flow."""
    vad_model = whisper_model.vad_model

    # Keep the installed wrapper's Silero and Pyannote preprocessing paths intact.
    if issubclass(type(vad_model), Vad):
        waveform = vad_model.preprocess_audio(audio)
        vad_output = vad_model({"waveform": waveform, "sample_rate": SAMPLE_RATE})
        return vad_model.merge_chunks(
            vad_output, VAD_CHUNK_SIZE, onset=VAD_ONSET, offset=VAD_OFFSET
        )

    # Use the wrapper's existing Pyannote preprocessing and merge path.
    waveform = Pyannote.preprocess_audio(audio)
    vad_output = vad_model({"waveform": waveform, "sample_rate": SAMPLE_RATE})
    return Pyannote.merge_chunks(
        vad_output, VAD_CHUNK_SIZE, onset=VAD_ONSET, offset=VAD_OFFSET
    )


def _native_chunk_bounds(chunk: dict, sample_count: int) -> Tuple[int, int]:
    """Validate a VAD span and convert it to a safe half-open sample range."""
    # Parse the VAD values before they are used as sample positions.
    try:
        start = float(chunk["start"])
        end = float(chunk["end"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Native VAD chunk must contain numeric start and end values."
        ) from error

    # Reject invalid VAD output before it can silently hide speech.
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise ValueError("Native VAD chunk has a non-finite or reversed span.")

    # Clamp the outer span to the recording and reject empty slices.
    start_index = min(max(math.floor(start * SAMPLE_RATE), 0), sample_count)
    end_index = min(max(math.ceil(end * SAMPLE_RATE), 0), sample_count)
    if end_index <= start_index:
        raise ValueError("Native VAD chunk collapses after sample clamping.")
    return start_index, end_index


def _native_transcribe(
    whisper_model: Any,
    audio: np.ndarray,
    language: Optional[str],
    task: str,
    initial_prompt: Optional[str],
    hotwords: Optional[str],
) -> dict:
    """Decode each merged WhisperX VAD chunk through the cached native model."""
    from app import metrics as prom_metrics

    # Resolve VAD and language while the shared wrapper cannot be used elsewhere.
    effective_language = _native_effective_language(whisper_model, audio, language)
    chunks = _native_vad_chunks(whisper_model, audio)

    # Track recording-wide timestamps while each chunk is decoded.
    sample_count = len(audio)
    segments = []
    previous_end = 0.0

    # Decode each outer VAD span serially and preserve its internal silence.
    for chunk_index, chunk in enumerate(chunks):
        # Track only controlled diagnostic fields, never raw dependency values.
        diag = {"stage": "chunk_validation", "reason": "invalid_chunk", "segment_index": -1}

        # Count every merged chunk before validating or invoking the decoder.
        prom_metrics.WHISPERX_DECODE_CHUNKS_TOTAL.labels(mode="native").inc()
        try:
            # Slice the full outer VAD span without removing internal silence.
            start_index, end_index = _native_chunk_bounds(chunk, sample_count)
            chunk_start = start_index / SAMPLE_RATE
            chunk_end = end_index / SAMPLE_RATE
            chunk_audio = audio[start_index:end_index]

            # Build fresh options without carrying text between outer chunks.
            # Beam size controls zero temperature; best_of controls sampling candidates.
            decode_options = {
                "language": effective_language,
                "task": task,
                "hotwords": hotwords,
                "initial_prompt": (
                    initial_prompt
                    if chunk_index == 0 or WHISPER_NATIVE_PROMPT_SCOPE == "all"
                    else None
                ),
                "condition_on_previous_text": WHISPER_NATIVE_CONDITION_ON_PREVIOUS_TEXT,
                "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD,
                "log_prob_threshold": LOG_PROB_THRESHOLD,
                "no_speech_threshold": NO_SPEECH_THRESHOLD,
                "temperature": list(WHISPER_NATIVE_TEMPERATURES),
                "beam_size": WHISPER_BEAM_SIZE,
                "best_of": WHISPER_NATIVE_BEST_OF,
                "vad_filter": False,
                "word_timestamps": False,
            }

            # Decode with the configured temperatures first.
            try:
                chunk_segments = _native_decode_chunk(
                    whisper_model, chunk_audio, decode_options,
                    chunk_start, chunk_end, previous_end, diag,
                )
            except ValueError:
                # A sampled fallback (temperature above 0) can emit timestamps
                # that collapse or run backwards, and the same audio passes on
                # another run. Beam search at temperature 0 does not sample, so
                # the chunk is decoded once more that way before the file fails.
                # Nothing from the failed attempt was kept.
                if diag["stage"] not in _NATIVE_RETRY_STAGES or decode_options["temperature"] == [0.0]:
                    raise
                logger.warning(
                    "Native Whisper chunk decoded again at temperature 0 stage=%s chunk_index=%d segment_index=%d reason=%s",
                    diag["stage"], chunk_index, diag["segment_index"], diag["reason"],
                )
                prom_metrics.WHISPERX_DECODE_RETRIES_TOTAL.labels(mode="native").inc()
                decode_options["temperature"] = [0.0]
                chunk_segments = _native_decode_chunk(
                    whisper_model, chunk_audio, decode_options,
                    chunk_start, chunk_end, previous_end, diag,
                )

            # Keep the chunk's segments only once the whole chunk decoded cleanly.
            segments.extend(chunk_segments)
            if chunk_segments:
                previous_end = chunk_segments[-1]["end"]
        except Exception as error:
            # Emit and surface only safe fields when native processing fails.
            prom_metrics.WHISPERX_DECODE_FAILURES_TOTAL.labels(mode="native").inc()
            exception_name = (
                type(error).__name__
                if type(error) in (ValueError, TypeError, RuntimeError, KeyError, AttributeError)
                else "Exception"
            )
            logger.error(
                "Native Whisper decode failed stage=%s chunk_index=%d segment_index=%d reason=%s exception=%s",
                diag["stage"], chunk_index, diag["segment_index"], diag["reason"], exception_name,
            )
            raise NativeDecodeError(
                f"Native decode failed stage={diag['stage']} chunk_index={chunk_index} "
                f"segment_index={diag['segment_index']} reason={diag['reason']} exception={exception_name}"
            ) from None

    return {"segments": segments, "language": effective_language}


# Failure stages caused by the decoded text's timestamps, which a
# deterministic decode of the same chunk can avoid.
_NATIVE_RETRY_STAGES = frozenset({"timestamp_validation", "timestamp_clamping"})


def _native_decode_chunk(
    whisper_model: Any,
    chunk_audio: np.ndarray,
    decode_options: dict,
    chunk_start: float,
    chunk_end: float,
    previous_end: float,
    diag: dict,
) -> List[dict]:
    """Decode one VAD chunk into recording-time segments.

    Raises on the first bad segment and returns nothing partial. `diag` is
    updated with the current stage, reason and segment index, so the caller
    can report where a failure happened without exposing dependency values.
    """
    # Identify immediate decoder failures separately from lazy execution.
    diag.update(stage="decoder_creation", reason="decoder_error", segment_index=-1)
    native_segments, _ = whisper_model.model.transcribe(chunk_audio, **decode_options)

    # Exhaust the lazy generator before another shared-model decode begins.
    diag.update(stage="lazy_iteration", reason="iteration_error", segment_index=0)
    decoded_segments = []
    for native_segment in native_segments:
        decoded_segments.append(native_segment)
        diag["segment_index"] += 1

    # Convert chunk-relative native segments into safe recording timestamps.
    chunk_segments = []
    for segment_index, native_segment in enumerate(decoded_segments):
        diag.update(stage="timestamp_validation", reason="malformed_segment", segment_index=segment_index)
        text = native_segment.text
        if not text or not text.strip():
            continue

        # Parse timestamps without exposing malformed dependency values.
        try:
            diag["reason"] = "malformed_timestamp"
            local_start = float(native_segment.start)
            local_end = float(native_segment.end)
        except (TypeError, ValueError) as error:
            raise ValueError("Native Whisper segment has invalid timestamps.") from error

        # Distinguish non-finite values from reversed spans without logging values.
        diag["reason"] = "nonfinite_timestamp"
        if not math.isfinite(local_start) or not math.isfinite(local_end):
            raise ValueError("Native Whisper segment has non-finite timestamps.")
        diag["reason"] = "reversed_timestamp"
        if local_end < local_start:
            raise ValueError("Native Whisper segment has a non-finite or reversed span.")

        # Clamp local timestamps to this outer chunk and prior output.
        diag.update(stage="timestamp_clamping", reason="collapsed_timestamp")
        absolute_start = min(max(chunk_start + local_start, chunk_start), chunk_end)
        absolute_end = min(max(chunk_start + local_end, chunk_start), chunk_end)
        absolute_start = max(absolute_start, previous_end)
        if absolute_end <= absolute_start:
            raise ValueError(
                "Native Whisper speech segment collapses after timestamp clamping."
            )
        chunk_segments.append({"start": absolute_start, "end": absolute_end, "text": text})
        previous_end = absolute_end
    return chunk_segments


def transcribe(
    audio: np.ndarray,
    model_name: Optional[str] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
    initial_prompt: Optional[str] = None,
    hotwords: Optional[str] = None,
) -> dict:
    """Run WhisperX transcription and return raw result dict."""
    if ASR_BACKEND in ("qwen3", "external"):
        if task == "transcribe":
            if ASR_BACKEND == "qwen3":
                from app import qwen3_backend as backend_mod
            else:
                from app import external_backend as backend_mod

            context = " ".join(p for p in (initial_prompt, hotwords) if p) or None
            logger.info(f"Starting transcription ({ASR_BACKEND} backend)...")
            result = backend_mod.transcribe(audio, language=language, context=context)
            logger.info(
                f"Transcription complete. Detected language: {result.get('language')}"
            )
            clear_gpu_memory()
            return result
        logger.warning(
            f"ASR_BACKEND={ASR_BACKEND} does not support task=translate; "
            "using whisper backend for this request"
        )

    # Stop before taking a decoder when the job was cancelled while queued.
    model_name = resolve_model_name(model_name)
    cancellation.check()

    # Acquire a lease before waiting for the shared decoder.
    with use_whisper_model(model_name) as whisper_model:
        with _transcription_lock:
            if WHISPER_DECODE_MODE == "native":
                logger.info("Starting native transcription...")
                with _timed("transcription", audio):
                    result = _native_transcribe(
                        whisper_model, audio, language, task, initial_prompt, hotwords
                    )
            else:
                # Preserve option values that may have been configured when the wrapper loaded.
                original_hotwords = whisper_model.options.hotwords
                original_initial_prompt = whisper_model.options.initial_prompt
                if hotwords is not None:
                    whisper_model.options.hotwords = hotwords
                if initial_prompt is not None:
                    whisper_model.options.initial_prompt = initial_prompt

                transcribe_options: Dict[str, Any] = {
                    "batch_size": BATCH_SIZE,
                    "language": language,
                    "task": task,
                }

                # Halve the batch on out-of-memory errors; the native path decodes
                # one chunk at a time and keeps its own timestamp retry.
                logger.info("Starting transcription...")
                try:
                    with _timed("transcription", audio):
                        result = _transcribe_in_batches(whisper_model, audio, transcribe_options)
                finally:
                    whisper_model.options.hotwords = original_hotwords
                    whisper_model.options.initial_prompt = original_initial_prompt

    detected_language = result.get("language", language or "en")
    logger.info(f"Transcription complete. Detected language: {detected_language}")

    clear_gpu_memory()
    return result


# ---------------------------------------------------------------------------
# Stage 2 -- Alignment
# ---------------------------------------------------------------------------
def align(audio: np.ndarray, result: dict) -> dict:
    """Run alignment to get word-level timestamps (Wav2Vec2, or the Qwen3
    forced aligner for qwen3-backend results and external results without
    provider timestamps).

    A failure leaves the transcript without word timestamps. The result says
    so in "_alignment": {"status": "ok" | "failed" | "unavailable", ...}; the
    endpoints turn it into the response's "alignment" field. An out-of-memory
    error is retried once after freeing the cache.
    """
    with _timed("alignment", audio):
        for attempt in (1, 2):
            cancellation.check()
            try:
                aligned = _align_once(audio, result)
                aligned["_alignment"] = {"status": "ok"}
                clear_gpu_memory()
                return aligned
            except cancellation.JobCancelled:
                raise
            except Exception as e:
                clear_gpu_memory()
                if attempt == 1 and _is_out_of_memory(e):
                    logger.warning(f"Timestamp alignment ran out of memory; retrying once: {e}")
                    continue
                logger.warning(
                    f"Timestamp alignment failed: {e}, continuing without word-level timestamps")
                missing = "No default align-model" in str(e)
                result["_alignment"] = {"status": "unavailable" if missing else "failed",
                                        "error": str(e)}
                return result


def _align_once(audio: np.ndarray, result: dict) -> dict:
    if result.get("_asr_backend") == "qwen3" or result.get("_qwen_align"):
        from app import qwen3_backend

        logger.info("Aligning timestamps (qwen3 forced aligner)...")
        result = qwen3_backend.align(audio, result)
        logger.info("Timestamp alignment complete")
        return result

    detected_language = result.get("language", "en")
    logger.info("Aligning timestamps...")
    model_a, metadata = load_align_model(detected_language)
    try:
        aligned = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            ALIGN_DEVICE,
            return_char_alignments=False,
        )
        with _model_load_lock:
            _align_models_last_used[detected_language] = time.time()
        logger.info("Timestamp alignment complete")
    finally:
        # Release the alignment model before diarization when configured,
        # so its VRAM does not stack under the diarization peak. This also
        # runs after a failure, so an out-of-memory retry loads a fresh model
        # instead of the cached one. A request still running alignment keeps
        # its own reference until it returns.
        if ALIGN_UNLOAD_AFTER_USE:
            model_a = metadata = None
            with _model_load_lock:
                _align_models.pop(detected_language, None)
                _align_models_last_used.pop(detected_language, None)
            logger.info(f"Alignment model for {detected_language} unloaded after use")

    # whisperx returns only the segments; the detected language is kept.
    return {**aligned, "language": detected_language}


# ---------------------------------------------------------------------------
# Stage 3 -- Diarization
# ---------------------------------------------------------------------------
def diarize(
    audio: np.ndarray,
    result: dict,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    return_speaker_embeddings: bool = False,
) -> Tuple[dict, Optional[dict]]:
    """
    Run pyannote speaker diarization and assign speakers to segments.

    Returns (result_with_speakers, speaker_embeddings_or_None). The result
    carries "_diarization": {"status": "ok" | "failed" | "unavailable", ...};
    the endpoints turn it into the response's "diarization" field. A CUDA
    out-of-memory error is retried with smaller batches.
    """
    global _diarize_last_used

    if not HF_TOKEN:
        logger.warning("Speaker diarization requested but HF_TOKEN not set")
        result["_diarization"] = {"status": "unavailable", "error": "HF_TOKEN is not set"}
        return result, None

    logger.info("Starting speaker diarization...")
    diarize_params: Dict[str, Any] = {}
    if num_speakers is not None:
        diarize_params["num_speakers"] = num_speakers
        logger.info(f"Diarization with exact speaker count: {num_speakers}")
    else:
        if min_speakers is not None:
            diarize_params["min_speakers"] = min_speakers
        if max_speakers is not None:
            diarize_params["max_speakers"] = max_speakers
        logger.info(f"Diarization with speaker range: {min_speakers}-{max_speakers}")
    if return_speaker_embeddings:
        diarize_params["return_embeddings"] = True
        logger.info("Speaker embeddings will be returned")

    last_error: Optional[BaseException] = None
    for shrink in (1, 4, 16):
        cancellation.check()
        try:
            with _timed("diarization", audio):
                result, speaker_embeddings = _diarize_once(
                    audio, result, diarize_params, return_speaker_embeddings, shrink)
            with _model_load_lock:
                _diarize_last_used = time.time()
            logger.info("Speaker diarization complete")
            clear_gpu_memory()
            result["_diarization"] = {"status": "ok"}
            return result, speaker_embeddings
        except cancellation.JobCancelled:
            clear_gpu_memory()
            raise
        except Exception as e:
            last_error = e
            clear_gpu_memory()
            if _is_out_of_memory(e) and shrink < 16:
                logger.warning(f"Speaker diarization ran out of memory; retrying with smaller batches: {e}")
                continue
            break

    logger.error(f"Speaker diarization failed: {last_error}")
    if DIARIZE_ON_ERROR == "fail":
        raise DiarizationError(f"Speaker diarization failed: {last_error}") from last_error
    result["_diarization"] = {"status": "failed", "error": str(last_error)}
    return result, None


@contextmanager
def _smaller_batches(model, shrink: int):
    """Run a pyannote pipeline with its batch sizes divided by `shrink`."""
    names = [n for n in ("segmentation_batch_size", "embedding_batch_size") if hasattr(model, n)]
    sizes = {name: getattr(model, name) for name in names}
    try:
        for name, size in sizes.items():
            setattr(model, name, max(1, size // shrink))
        yield
    finally:
        for name, size in sizes.items():
            setattr(model, name, size)


def _diarize_once(audio, result, diarize_params, return_speaker_embeddings, shrink=1):
    speaker_embeddings = None
    diarize_model = load_diarize_pipeline()
    model = getattr(diarize_model, "model", None)

    if model is not None:
        # The pyannote pipeline is called directly: the whisperx wrapper
        # returns only the turns that may overlap. Where two people talk at
        # once, a word then belongs to both turns equally. The exclusive turns
        # name one speaker at any time.
        counts = {k: v for k, v in diarize_params.items() if k != "return_embeddings"}
        with _smaller_batches(model, shrink):
            output = model({"waveform": torch.from_numpy(audio[None, :]), "sample_rate": 16000},
                           hook=cancellation.check, **counts)
        turns = SpeakerTurns((turn.start, turn.end, speaker) for turn, _, speaker
                             in output.exclusive_speaker_diarization.itertracks(yield_label=True))
        if return_speaker_embeddings and output.speaker_embeddings is not None:
            speaker_embeddings = {
                speaker: output.speaker_embeddings[i].tolist()
                for i, speaker in enumerate(output.speaker_diarization.labels())
            }
        result = assign_speakers(turns, result, DIARIZE_FILL_NEAREST)
    else:
        diarize_segments = diarize_model(audio, **diarize_params)
        if return_speaker_embeddings and isinstance(diarize_segments, tuple):
            diarize_segments, speaker_embeddings = diarize_segments
        # assign_word_speakers modifies the transcript in place; work on a copy
        # so a failed attempt leaves the original intact for the retry.
        result = whisperx.assign_word_speakers(
            diarize_segments, copy.deepcopy(result), fill_nearest=DIARIZE_FILL_NEAREST
        )
    if speaker_embeddings:
        logger.info(f"Received speaker embeddings for {len(speaker_embeddings)} speakers")
    # qwen3 and text-only external segments are built from silence gaps
    # or chunk spans alone, so a segment can span several speakers'
    # turns. Now that words carry speaker labels, rebuild the segments
    # so each one holds a single speaker's turn. Opt-in for the whisper
    # backend via RESEGMENT_BY_SPEAKER.
    if (
        result.get("_asr_backend") == "qwen3"
        or result.get("_qwen_align")
        or RESEGMENT_BY_SPEAKER
    ):
        from app import qwen3_backend

        result = qwen3_backend.resegment_by_speaker(result)
    return result, speaker_embeddings


# ---------------------------------------------------------------------------
# Output formatting helpers
# ---------------------------------------------------------------------------
def sanitize_float_values(obj):
    """Recursively sanitize float values for JSON compliance (NaN/Inf -> None)."""
    if isinstance(obj, dict):
        return {key: sanitize_float_values(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_float_values(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return sanitize_float_values(obj.tolist())
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, (np.floating, np.integer)):
        value = float(obj)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return obj


def format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


# ---------------------------------------------------------------------------
# Convenience: full pipeline in one call
# ---------------------------------------------------------------------------
def run_pipeline(
    audio: np.ndarray,
    model_name: Optional[str] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
    initial_prompt: Optional[str] = None,
    hotwords: Optional[str] = None,
    word_timestamps: bool = True,
    should_diarize: bool = True,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    return_speaker_embeddings: bool = False,
) -> Tuple[dict, Optional[dict]]:
    """
    Run the full 3-stage pipeline: transcribe -> align -> diarize.

    Returns (result, speaker_embeddings_or_None).
    """
    result = transcribe(
        audio,
        model_name=model_name,
        language=language,
        task=task,
        initial_prompt=initial_prompt,
        hotwords=hotwords,
    )

    # The qwen3 backend and text-only external results produce coarse
    # chunk-level segments, so speaker assignment needs word-level
    # timestamps even if the caller did not ask for them; the whisper
    # backend keeps its original behaviour.
    internally_aligned = (
        result.get("_asr_backend") == "qwen3" or result.get("_qwen_align")
    )
    needs_align = word_timestamps or (should_diarize and internally_aligned)
    if needs_align:
        result = align(audio, result)

    speaker_embeddings = None
    if should_diarize:
        result, speaker_embeddings = diarize(
            audio,
            result,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            return_speaker_embeddings=return_speaker_embeddings,
        )

    # Non-whisper backends may align even when the caller did not ask for
    # word timestamps (speaker assignment needs them); strip the word-level
    # data from the response in that case, matching the whisper backend's
    # response shape.
    if not word_timestamps and internally_aligned:
        result.pop("word_segments", None)
        for seg in result.get("segments", []):
            seg.pop("words", None)

    result.pop("_asr_backend", None)
    result.pop("_language_name", None)
    result.pop("_qwen_align", None)
    return result, speaker_embeddings
