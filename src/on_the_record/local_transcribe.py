"""On-device transcription with NVIDIA Parakeet via sherpa-onnx (prototype).

A free alternative to the OpenAI backend: the models run on the local CPU,
so there is no per-minute cost and no audio leaves the machine.

:class:`LocalTranscriber` is callable with the same signature as
:func:`on_the_record.transcribe.transcribe_chunk`, so
:class:`~on_the_record.recording.RecordingSession` can use it unchanged;
the session also calls its :meth:`~LocalTranscriber.flush` when recording
stops.

Chunks are not decoded as they arrive.  The recorder cuts every 15 s
wherever that lands, often mid-word, so the transcriber decodes only up to
the best pause near the end of what it holds and carries the rest into the
next chunk (:func:`choose_cut`).  A safety net decodes again any stretch of
clear speech the first pass returned no words for, a rare Parakeet failure
on quiet speech.

The default ASR model is Parakeet TDT 0.6B **v2** (English).  The
multilingual v3 (``asr_model="parakeet-v3"``) often returns no text at all
for audio that starts mid-sentence (reproduced with int8 and fp32 weights
and with a second runtime, onnx-asr), so it is unusable on raw fixed chunks;
with the pause-aligned chunking below it scored 2.9% WER against 2.4% for v2
on the English benchmark.  It is not offered in the CLI yet.

Speaker labels: pyannote finds the speech regions, and a speaker-embedding
model identifies the voice in each ~2 s window.  The OpenAI backend diarizes
every chunk on its own, so its labels can swap between chunks; here voices
are matched against the speakers already heard, so "Speaker 1" stays the
same person for the whole recording.

Requires the optional ``sherpa-onnx`` dependency (``uv sync --extra local``).
Models are downloaded on first use into :func:`default_model_dir`.
"""

from __future__ import annotations

import io
import logging
import os
import ssl
import sys
import tarfile
import time
import urllib.error
import urllib.request
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from on_the_record.transcribe import TranscriptSegment, UsageInfo

logger = logging.getLogger("on_the_record.local_transcribe")

SAMPLE_RATE = 16_000

# Speaker labelling.  pyannote finds the speech regions; each region is cut
# into windows of about WINDOW_SECONDS, and each window's voice embedding is
# matched (cosine similarity) against the speakers heard so far.  Tuned with
# scripts/benchmark_local_stt.py.
DEFAULT_SPEAKER_MATCH_THRESHOLD = 0.4
WINDOW_SECONDS = 2.0
# Shorter windows are too noisy to embed: they take a neighbour's label.
MIN_WINDOW_SECONDS = 0.5
# Only a window at least this long may introduce a new speaker or update a
# known speaker's voice print.
MIN_NEW_SPEAKER_SECONDS = 1.0
# Voice prints are a running mean capped at this much speech, so they can
# follow slow changes (mic, room) over a long recording.
VOICE_PRINT_MAX_SECONDS = 60.0
# Without diarization, start a new segment after a pause this long.
PAUSE_SPLIT_SECONDS = 1.0
# Pause-aligned chunking.  The recorder cuts audio every N seconds wherever
# that lands, often mid-word.  Instead of decoding each chunk as it is, the
# transcriber decodes up to the best pause in the last CUT_SEARCH_SECONDS of
# what it holds and carries the rest into the next chunk, so words are never
# split.  flush() decodes the carried audio when recording stops.
CUT_SEARCH_SECONDS = 5.0
# A quiet stretch at least this long is a clean place to cut.
MIN_PAUSE_SECONDS = 0.15
# Frames this far below the loud frames of the buffer count as quiet ...
PAUSE_DB_BELOW_SPEECH = 30.0
# ... and so does anything below this RMS (digital silence, noise floor).
PAUSE_ABS_RMS = 0.001
# A larger jump between where the carried audio ends and where the next
# chunk starts means the recorder skipped silent chunks in between.
CONTIGUOUS_TOLERANCE_SECONDS = 0.5
# Safety net: now and then Parakeet returns nothing for a whole sentence in
# the middle of what it decodes (seen with quiet speech).  Every stretch of
# clearly audible sound at least RECHECK_MIN_SECONDS long that the returned
# words cover less than RECHECK_MAX_COVERAGE of is decoded again on its own.
RECHECK_MIN_SECONDS = 1.0
RECHECK_MAX_COVERAGE = 0.3
RECHECK_MERGE_GAP_SECONDS = 0.3  # louder stretches closer than this are one stretch
RECHECK_PAD_SECONDS = 0.2
# Inaudible noise (about -80 dBFS) added before ASR.  ScreenCaptureKit
# delivers exact digital silence whenever nothing is playing, and next to
# such gaps Parakeet v2 sometimes drops whole sentences, especially quiet
# ones; a noise floor prevents that.  Far below the app's silence threshold.
NOISE_FLOOR = 1e-4

ProgressCallback = Callable[[str, int, int], None]


# ---------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """A downloadable model: a ``.tar.bz2`` archive or a single ``.onnx``."""

    name: str  # directory under the model dir
    url: str
    files: tuple[str, ...]  # files that must exist in that directory
    size_mb: int  # approximate download size, for messages

    @property
    def is_archive(self) -> bool:
        return self.url.endswith(".tar.bz2")


_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

_PARAKEET_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")

PARAKEET_V2 = ModelSpec(
    name="sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
    url=f"{_RELEASES}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
    files=_PARAKEET_FILES,
    size_mb=482,
)

PARAKEET_V3 = ModelSpec(
    name="sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
    url=f"{_RELEASES}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    files=_PARAKEET_FILES,
    size_mb=488,
)

# name -> (model files, name reported in UsageInfo / logs)
ASR_MODELS: dict[str, tuple[ModelSpec, str]] = {
    "parakeet-v2": (PARAKEET_V2, "parakeet-tdt-0.6b-v2"),  # English
    "parakeet-v3": (PARAKEET_V3, "parakeet-tdt-0.6b-v3"),  # 25 languages; see module docstring
}
DEFAULT_ASR_MODEL = "parakeet-v2"
DEFAULT_MODEL_NAME = ASR_MODELS[DEFAULT_ASR_MODEL][1]

PYANNOTE_SEGMENTATION = ModelSpec(
    name="sherpa-onnx-pyannote-segmentation-3-0",
    url=f"{_RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    files=("model.onnx",),
    size_mb=7,
)


def _embedding_spec(filename: str, size_mb: int) -> ModelSpec:
    # Note: "recongition" is the actual (misspelled) release tag upstream.
    return ModelSpec(
        name=filename.removesuffix(".onnx"),
        url=f"{_RELEASES}/speaker-recongition-models/{filename}",
        files=(filename,),
        size_mb=size_mb,
    )


EMBEDDING_MODELS: dict[str, ModelSpec] = {
    "titanet-small": _embedding_spec("nemo_en_titanet_small.onnx", 40),
    "campplus-en": _embedding_spec("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", 30),
    "resnet34-en": _embedding_spec("wespeaker_en_voxceleb_resnet34.onnx", 27),
}
DEFAULT_EMBEDDING_MODEL = "titanet-small"


def default_model_dir() -> Path:
    """Return the per-user cache directory for downloaded models."""
    override = os.environ.get("ON_THE_RECORD_MODEL_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "on-the-record" / "models"


def model_path(spec: ModelSpec, model_dir: Path | None = None) -> Path:
    return (model_dir or default_model_dir()) / spec.name


def is_model_installed(spec: ModelSpec, model_dir: Path | None = None) -> bool:
    target = model_path(spec, model_dir)
    return all((target / name).is_file() for name in spec.files)


def ensure_model(
    spec: ModelSpec,
    model_dir: Path | None = None,
    *,
    progress: ProgressCallback | None = None,
) -> Path:
    """Download and unpack *spec* unless it is already installed."""
    model_dir = model_dir or default_model_dir()
    target = model_path(spec, model_dir)
    if is_model_installed(spec, model_dir):
        return target

    model_dir.mkdir(parents=True, exist_ok=True)
    download_path = model_dir / spec.url.rsplit("/", 1)[-1]
    if not download_path.is_file():
        logger.info("Downloading %s (~%d MB) …", spec.name, spec.size_mb)
        _download(spec.url, download_path, spec.name, progress or _log_progress)

    if spec.is_archive:
        _safe_extract(download_path, model_dir)
        download_path.unlink()
    else:
        target.mkdir(parents=True, exist_ok=True)
        download_path.replace(target / download_path.name)

    if not is_model_installed(spec, model_dir):
        missing = [n for n in spec.files if not (target / n).is_file()]
        raise RuntimeError(f"Model {spec.name} is missing {', '.join(missing)} after download.")
    return target


def _open_url(url: str):
    """Open *url*, falling back to certifi's CA bundle if verification fails.

    A packaged app on some Linux systems cannot find the system's CA
    certificates; certifi (installed with the OpenAI client) ships its own.
    """
    try:
        return urllib.request.urlopen(url, timeout=60)
    except urllib.error.URLError as exc:
        if not isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        return urllib.request.urlopen(url, timeout=60, context=context)


def _download(url: str, dest: Path, name: str, progress: ProgressCallback) -> None:
    partial = dest.with_name(dest.name + ".part")
    with _open_url(url) as response, open(partial, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            progress(name, done, total)
    partial.replace(dest)


_last_logged_percent: dict[str, int] = {}


def _log_progress(name: str, done: int, total: int) -> None:
    if not total:
        return
    percent = done * 100 // total
    if percent >= _last_logged_percent.get(name, -10) + 10 or done == total:
        _last_logged_percent[name] = percent
        logger.info("  %s: %d%% of %.0f MB", name, percent, total / 1e6)


def _safe_extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:bz2") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
            return
        # Python without extraction filters: refuse paths that escape *dest*.
        root = dest.resolve()
        for member in tar.getmembers():
            if not (member.isfile() or member.isdir()):
                raise RuntimeError(f"Refusing to extract {member.name!r} from {archive.name}")
            if not (root / member.name).resolve().is_relative_to(root):
                raise RuntimeError(f"Refusing to extract {member.name!r} from {archive.name}")
        tar.extractall(dest)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def wav_to_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode 16-bit PCM WAV bytes to mono float32 samples in [-1, 1]."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {8 * width}-bit")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


def _resample(samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    if from_rate == to_rate or samples.size == 0:
        return samples
    duration = samples.size / from_rate
    target = np.linspace(0.0, duration, int(round(duration * to_rate)), endpoint=False)
    source = np.arange(samples.size) / from_rate
    return np.interp(target, source, samples).astype(np.float32)


# ---------------------------------------------------------------------------
# Transcriber
# ---------------------------------------------------------------------------


@dataclass
class Word:
    text: str  # includes its leading space, as the model emits it
    start: float
    end: float


@dataclass
class SpeakerTurn:
    speaker: str
    start: float
    end: float


@dataclass
class LabelledWord:
    text: str  # includes its leading space
    start: float  # seconds since the recording started
    end: float
    speaker: str


@dataclass
class _KnownSpeaker:
    label: str
    voice_print: np.ndarray  # L2-normalised running mean embedding
    seconds: float


class LocalTranscriber:
    """Parakeet TDT 0.6B + optional speaker labels, all on-device.

    Create one per recording session: it remembers the speakers it has heard
    so labels stay consistent across chunks.
    """

    def __init__(
        self,
        *,
        diarize: bool = True,
        asr_model: str = DEFAULT_ASR_MODEL,
        model_dir: Path | None = None,
        num_threads: int | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        speaker_match_threshold: float = DEFAULT_SPEAKER_MATCH_THRESHOLD,
        progress: ProgressCallback | None = None,
    ) -> None:
        if asr_model not in ASR_MODELS:
            raise ValueError(f"Unknown ASR model {asr_model!r}; choose from {', '.join(ASR_MODELS)}")
        if embedding_model not in EMBEDDING_MODELS:
            raise ValueError(
                f"Unknown embedding model {embedding_model!r}; "
                f"choose from {', '.join(EMBEDDING_MODELS)}"
            )
        self.diarize = diarize
        self.asr_spec, self.model_name = ASR_MODELS[asr_model]
        self.model_dir = model_dir or default_model_dir()
        self.num_threads = num_threads or default_num_threads()
        self.embedding_model = embedding_model
        self.speaker_match_threshold = speaker_match_threshold
        self.progress = progress

        self._noise = np.random.default_rng(0)
        self._recognizer = None
        self._diarizer = None
        self._embedder = None
        self._speakers: list[_KnownSpeaker] = []
        # Audio received but not decoded yet (it ends mid-sentence), and the
        # recording time of its first sample.
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start = 0.0

    # -- setup ------------------------------------------------------------

    def load(self) -> None:
        """Download (if needed) and initialise the models.  Idempotent."""
        sherpa_onnx = _import_sherpa_onnx()

        if self._recognizer is None:
            asr_dir = ensure_model(self.asr_spec, self.model_dir, progress=self.progress)
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(asr_dir / "encoder.int8.onnx"),
                decoder=str(asr_dir / "decoder.int8.onnx"),
                joiner=str(asr_dir / "joiner.int8.onnx"),
                tokens=str(asr_dir / "tokens.txt"),
                num_threads=self.num_threads,
                model_type="nemo_transducer",
                decoding_method="greedy_search",
            )

        if self.diarize and self._diarizer is None:
            seg_dir = ensure_model(PYANNOTE_SEGMENTATION, self.model_dir, progress=self.progress)
            emb_spec = EMBEDDING_MODELS[self.embedding_model]
            emb_file = str(ensure_model(emb_spec, self.model_dir, progress=self.progress) / emb_spec.files[0])
            # Only pyannote's speech regions are used.  sherpa-onnx's own
            # clustering merged different voices in testing, so it is pinned to
            # one cluster and speakers are identified in speaker_turns().
            config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=str(seg_dir / "model.onnx"),
                    ),
                    num_threads=self.num_threads,
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=emb_file,
                    num_threads=self.num_threads,
                ),
                clustering=sherpa_onnx.FastClusteringConfig(num_clusters=1),
                min_duration_on=0.3,
                min_duration_off=0.2,
            )
            if not config.validate():
                raise RuntimeError("Invalid sherpa-onnx speaker diarization config")
            self._diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
            self._embedder = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=emb_file,
                    num_threads=self.num_threads,
                )
            )

    def reset(self) -> None:
        """Forget the speakers heard and any carried audio (new recording)."""
        self._speakers.clear()
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start = 0.0

    # -- RecordingSession entry points -------------------------------------

    def __call__(
        self,
        wav_bytes: bytes,
        *,
        api_key: str | None = None,  # unused; keeps transcribe_chunk's signature
        model: str | None = None,  # unused; keeps transcribe_chunk's signature
        chunk_offset: float = 0.0,
    ) -> tuple[list[TranscriptSegment], UsageInfo]:
        samples, sample_rate = wav_to_float32(wav_bytes)
        start = time.perf_counter()
        segments = self.feed(samples, sample_rate, chunk_offset=chunk_offset)
        logger.info(
            "Transcribed %d segment(s) from chunk at offset %.1f s locally in %.2f s "
            "(%.1f s carried to the next chunk, $0)",
            len(segments),
            chunk_offset,
            time.perf_counter() - start,
            self._pending.size / SAMPLE_RATE,
        )
        return segments, UsageInfo(model=self.model_name)

    def feed(
        self,
        samples: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        chunk_offset: float = 0.0,
    ) -> list[TranscriptSegment]:
        """Take the next chunk; return segments for the audio up to a pause."""
        words = self.feed_words(samples, sample_rate, chunk_offset=chunk_offset)
        return group_segments(words, split_on_pause=not self.diarize)

    def flush(self) -> list[TranscriptSegment]:
        """Decode the carried audio.  Call once when recording stops."""
        return group_segments(self.flush_words(), split_on_pause=not self.diarize)

    def feed_words(
        self,
        samples: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        chunk_offset: float = 0.0,
    ) -> list[LabelledWord]:
        """Like :meth:`feed`, but return the timed, labelled words."""
        self.load()
        samples = _resample(np.asarray(samples, dtype=np.float32), sample_rate, SAMPLE_RATE)
        words: list[LabelledWord] = []
        pending_end = self._pending_start + self._pending.size / SAMPLE_RATE
        if self._pending.size and abs(chunk_offset - pending_end) > CONTIGUOUS_TOLERANCE_SECONDS:
            # Silent chunks were skipped: the carried audio ended in silence.
            words += self.flush_words()
        if not self._pending.size:
            self._pending_start = chunk_offset
        buffer = np.concatenate([self._pending, samples]) if self._pending.size else samples
        cut = choose_cut(buffer)
        words += self._decode(buffer[:cut], self._pending_start)
        self._pending = buffer[cut:]
        self._pending_start += cut / SAMPLE_RATE
        return words

    def flush_words(self) -> list[LabelledWord]:
        """Like :meth:`flush`, but return the timed, labelled words."""
        buffer, start = self._pending, self._pending_start
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start = start + buffer.size / SAMPLE_RATE
        if not np.any(np.abs(buffer) > PAUSE_ABS_RMS):
            return []  # nothing but silence
        return self._decode(buffer, start)

    def _decode(self, samples: np.ndarray, start: float) -> list[LabelledWord]:
        """Transcribe one pause-to-pause stretch that begins at *start* seconds."""
        if samples.size == 0:
            return []
        words = self._recognize_checked(samples)
        if not words:
            return []
        turns = self.speaker_turns(samples) if self.diarize else None
        return [
            LabelledWord(
                word.text,
                start + word.start,
                start + word.end,
                speaker_at(turns, (word.start + word.end) / 2) if turns is not None else "Speaker",
            )
            for word in words
        ]

    def _recognize_checked(self, samples: np.ndarray) -> list[Word]:
        """:meth:`recognize`, then decode again any speech it left without words."""
        words = self.recognize(samples)
        duration = samples.size / SAMPLE_RATE
        for start, end in uncovered_spans(words, speech_spans(samples)):
            first = max(0.0, start - RECHECK_PAD_SECONDS)
            last = min(duration, end + RECHECK_PAD_SECONDS)
            if last - first > 0.9 * duration:
                continue  # decoding (nearly) the same audio again will not help
            piece = samples[int(first * SAMPLE_RATE): int(last * SAMPLE_RATE)]
            extra = [Word(w.text, w.start + first, w.end + first) for w in self.recognize(piece)]
            if extra:
                logger.info(
                    "Recovered %d word(s) from %.1f s of speech the first pass missed",
                    len(extra),
                    end - start,
                )
                words = [w for w in words if not start <= (w.start + w.end) / 2 <= end] + extra
        return sorted(words, key=lambda w: w.start)

    # -- building blocks (public for the benchmark) ------------------------

    def recognize(self, samples: np.ndarray) -> list[Word]:
        """Run ASR on 16 kHz samples and return timed words."""
        self.load()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, with_noise_floor(samples, self._noise))
        self._recognizer.decode_stream(stream)
        result = stream.result
        return tokens_to_words(
            list(result.tokens),
            list(result.timestamps),
            list(getattr(result, "durations", []) or []),
        )

    def speaker_turns(self, samples: np.ndarray) -> list[SpeakerTurn]:
        """Label who speaks when in 16 kHz samples.

        Labels are consistent across calls: each window is matched against
        the voice prints of every speaker heard since the last reset.
        """
        self.load()
        if samples.size < SAMPLE_RATE // 2:
            return []
        speech = self._diarizer.process(samples).sort_by_start_time()
        regions = merge_spans([(float(seg.start), float(seg.end)) for seg in speech])
        windows = [
            (start, end, region)
            for region, (r_start, r_end) in enumerate(regions)
            for start, end in split_span(r_start, r_end)
        ]
        labels: list[str | None] = []
        for start, end, _ in windows:
            seconds = end - start
            if seconds < MIN_WINDOW_SECONDS:
                labels.append(None)
                continue
            audio = samples[int(start * SAMPLE_RATE): int(end * SAMPLE_RATE)]
            labels.append(self._identify(self._embed(audio), seconds))
        labels = smooth_labels(labels, [region for _, _, region in windows])

        turns: list[SpeakerTurn] = []
        for (start, end, _), label in zip(windows, labels):
            if turns and turns[-1].speaker == label and start - turns[-1].end < 1e-3:
                turns[-1].end = end
            else:
                turns.append(SpeakerTurn(label, start, end))
        return turns

    def _identify(self, embedding: np.ndarray, seconds: float) -> str | None:
        """Return the label of the closest known voice, or register a new one."""
        best, best_score = None, -1.0
        for known in self._speakers:
            score = float(np.dot(known.voice_print, embedding))
            if score > best_score:
                best, best_score = known, score

        long_enough = seconds >= MIN_NEW_SPEAKER_SECONDS
        if best is not None and best_score >= self.speaker_match_threshold:
            if long_enough:
                weight = min(best.seconds, VOICE_PRINT_MAX_SECONDS - seconds)
                blended = best.voice_print * weight + embedding * seconds
                best.voice_print = blended / (np.linalg.norm(blended) or 1.0)
                best.seconds = min(best.seconds + seconds, VOICE_PRINT_MAX_SECONDS)
            return best.label
        if long_enough:
            label = f"Speaker {len(self._speakers) + 1}"
            self._speakers.append(_KnownSpeaker(label, embedding, seconds))
            return label
        # Too short to trust as a new voice: lean on the closest known one.
        return best.label if best is not None else None

    def _embed(self, audio: np.ndarray) -> np.ndarray:
        stream = self._embedder.create_stream()
        stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=audio)
        stream.input_finished()
        vector = np.asarray(self._embedder.compute(stream), dtype=np.float32)
        return vector / (np.linalg.norm(vector) or 1.0)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def with_noise_floor(samples: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return *samples* plus inaudible Gaussian noise (see NOISE_FLOOR)."""
    noise = rng.normal(0.0, NOISE_FLOOR, samples.size).astype(np.float32)
    return np.asarray(samples, dtype=np.float32) + noise


def default_num_threads() -> int:
    """Half the logical CPUs, capped at 4: fast, and leaves room for capture."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def tokens_to_words(
    tokens: list[str],
    timestamps: list[float],
    durations: list[float] | None = None,
) -> list[Word]:
    """Merge BPE tokens (word starts carry a leading space) into timed words."""
    words: list[Word] = []
    durations = durations if durations and len(durations) == len(tokens) else None
    for i, token in enumerate(tokens):
        if not token:
            continue
        start = float(timestamps[i]) if i < len(timestamps) else (words[-1].end if words else 0.0)
        if durations is not None:
            end = start + float(durations[i])
        elif i + 1 < len(timestamps):
            end = float(timestamps[i + 1])
        else:
            end = start + 0.08
        if token.startswith(" ") or not words:
            words.append(Word(token, start, end))
        else:
            words[-1].text += token
            words[-1].end = end
    return words


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort spans and merge any that overlap or touch."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def split_span(start: float, end: float, target: float = WINDOW_SECONDS) -> list[tuple[float, float]]:
    """Cut a speech region into equal windows of roughly *target* seconds."""
    count = max(1, int(round((end - start) / target)))
    step = (end - start) / count
    return [(start + i * step, start + (i + 1) * step) for i in range(count)]


def smooth_labels(labels: list[str | None], regions: list[int]) -> list[str]:
    """Fix one-window flips inside a region and fill unlabelled windows."""
    labels = list(labels)
    for i in range(1, len(labels) - 1):
        if (
            regions[i - 1] == regions[i] == regions[i + 1]
            and labels[i - 1] is not None
            and labels[i - 1] == labels[i + 1] != labels[i]
        ):
            labels[i] = labels[i - 1]

    def nearest(i: int) -> str | None:
        # Prefer a labelled window in the same region, then any neighbour.
        for same_region in (True, False):
            for distance in range(1, len(labels)):
                for j in (i - distance, i + distance):
                    if 0 <= j < len(labels) and labels[j] is not None:
                        if not same_region or regions[j] == regions[i]:
                            return labels[j]
        return None

    return [label if label is not None else (nearest(i) or "Unknown") for i, label in enumerate(labels)]


_FRAME = SAMPLE_RATE // 100  # 10 ms


def choose_cut(samples: np.ndarray, search_seconds: float = CUT_SEARCH_SECONDS) -> int:
    """Return the sample index where *samples* should be cut.

    Looks only at the last *search_seconds* (at most half the buffer) and
    prefers the longest quiet stretch there, cutting in its middle; ties go to
    the later one.  Without a real pause it falls back to the quietest 50 ms,
    which in speech is almost always a gap between words.
    """
    frames = samples.size // _FRAME
    if frames < 4:
        return samples.size
    smooth = _frame_energy(samples)
    search = max(1, min(int(search_seconds * 100), frames // 2))
    first = frames - search
    window = smooth[first:]
    threshold = _quiet_threshold(smooth)

    best: tuple[int, int, int] | None = None  # (length, start, end) in frames
    run_start: int | None = None
    for i, quiet in enumerate(np.append(window <= threshold, False)):
        if quiet and run_start is None:
            run_start = i
        elif not quiet and run_start is not None:
            if best is None or i - run_start >= best[0]:
                best = (i - run_start, run_start, i)
            run_start = None

    if best is not None and best[0] >= MIN_PAUSE_SECONDS * 100:
        cut_frame = (best[1] + best[2]) // 2
    else:
        cut_frame = int(np.argmin(window))
    return (first + cut_frame) * _FRAME


def _frame_energy(samples: np.ndarray) -> np.ndarray:
    """Mean square per 10 ms frame, smoothed over 50 ms.

    Padded with edge values so the ends of the buffer do not look
    artificially quiet.
    """
    frames = samples.size // _FRAME
    energy = np.mean(
        samples[: frames * _FRAME].reshape(frames, _FRAME).astype(np.float64) ** 2, axis=1
    )
    return np.convolve(np.pad(energy, 2, mode="edge"), np.ones(5) / 5, mode="valid")


def _quiet_threshold(energy: np.ndarray) -> float:
    """Energy at or below which a frame counts as a pause."""
    loud = float(np.percentile(energy, 95))
    return max(PAUSE_ABS_RMS**2, loud * 10 ** (-PAUSE_DB_BELOW_SPEECH / 10))


def speech_spans(
    samples: np.ndarray,
    *,
    merge_gap: float = RECHECK_MERGE_GAP_SECONDS,
    min_seconds: float = RECHECK_MIN_SECONDS,
) -> list[tuple[float, float]]:
    """Stretches of clearly audible sound, in seconds, from frame energy."""
    if samples.size < 4 * _FRAME:
        return []
    energy = _frame_energy(samples)
    loud = energy > _quiet_threshold(energy)
    spans: list[list[int]] = []
    run_start: int | None = None
    for i, is_loud in enumerate(np.append(loud, False)):
        if is_loud and run_start is None:
            run_start = i
        elif not is_loud and run_start is not None:
            if spans and run_start - spans[-1][1] < merge_gap * 100:
                spans[-1][1] = i
            else:
                spans.append([run_start, i])
            run_start = None
    return [(a / 100, b / 100) for a, b in spans if b - a >= min_seconds * 100]


def uncovered_spans(
    words: list[Word],
    spans: list[tuple[float, float]],
    max_coverage: float = RECHECK_MAX_COVERAGE,
) -> list[tuple[float, float]]:
    """The *spans* that *words* cover less than *max_coverage* of."""
    missed = []
    for start, end in spans:
        covered = sum(max(0.0, min(w.end, end) - max(w.start, start)) for w in words)
        if covered < max_coverage * (end - start):
            missed.append((start, end))
    return missed


def group_segments(words: list[LabelledWord], *, split_on_pause: bool) -> list[TranscriptSegment]:
    """Join consecutive words into segments: one per speaker turn, and with
    *split_on_pause* also after every pause of PAUSE_SPLIT_SECONDS."""
    segments: list[TranscriptSegment] = []
    group: list[LabelledWord] = []

    def close() -> None:
        text = "".join(w.text for w in group).strip()
        if text:
            segments.append(TranscriptSegment(group[0].speaker, text, group[0].start, group[-1].end))

    for word in words:
        if group and (
            word.speaker != group[-1].speaker
            or (split_on_pause and word.start - group[-1].end >= PAUSE_SPLIT_SECONDS)
        ):
            close()
            group = []
        group.append(word)
    if group:
        close()
    return segments


def speaker_at(turns: list[SpeakerTurn], t: float) -> str:
    """Return the speaker talking at time *t*, or the nearest turn's speaker."""
    if not turns:
        return "Unknown"
    nearest, distance = turns[0].speaker, float("inf")
    for turn in turns:
        if turn.start <= t < turn.end:
            return turn.speaker
        gap = turn.start - t if t < turn.start else t - turn.end
        if gap < distance:
            nearest, distance = turn.speaker, gap
    return nearest


def _import_sherpa_onnx():
    try:
        import sherpa_onnx
    except ImportError as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "Local transcription needs the optional sherpa-onnx package.\n"
            "Install it with:  uv sync --extra local"
        ) from exc
    return sherpa_onnx

