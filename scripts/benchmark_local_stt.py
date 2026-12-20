"""Benchmark the local Parakeet backend on LibriSpeech test-clean.

Measures what matters for on-the-record's live loop:

* model load time and peak memory
* per-chunk ASR latency per thread count
* accuracy (WER) of each Parakeet version on whole utterances, on the app's
  raw fixed 15 s chunks (which cut words and usually start mid-sentence;
  chunks that contain speech but come back empty are counted), and with the
  transcriber's pause-aligned chunking, which is what the app uses
* per-chunk latency of the full loop (pause-aligned ASR + speaker labels)
* speaker labelling on synthetic multi-speaker "meetings" built from
  LibriSpeech utterances: word-level speaker accuracy and speakers found,
  for each embedding model and match threshold

Run (downloads ~350 MB of LibriSpeech test-clean on first use):

    uv run --extra local --group benchmark python scripts/benchmark_local_stt.py

LibriSpeech is clean read speech with long, non-overlapping turns, so treat
the numbers as a best case for real meetings.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from on_the_record import local_transcribe as lt

TEST_CLEAN_URL = (
    "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/all/test.clean/0000.parquet"
)
SR = lt.SAMPLE_RATE


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class Utterance:
    id: str
    speaker: int
    text: str
    flac: bytes

    @cached_property
    def audio(self) -> np.ndarray:
        import soundfile as sf

        audio, rate = sf.read(io.BytesIO(self.flac), dtype="float32")
        if rate != SR:
            raise SystemExit(f"Unexpected sample rate {rate}")
        return audio

    @property
    def seconds(self) -> float:
        return self.audio.size / SR


@dataclass
class Turn:
    speaker: int
    start: float
    end: float


@dataclass
class Meeting:
    name: str
    audio: np.ndarray
    turns: list[Turn]
    reference: str
    speakers: list[int] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return self.audio.size / SR


def load_librispeech(parquet: Path) -> list[Utterance]:
    try:
        import pyarrow.parquet as pq
        import soundfile  # noqa: F401  (decodes lazily in Utterance.audio)
    except ImportError:
        sys.exit("Needs pyarrow and soundfile: run with  --group benchmark")
    if not parquet.is_file():
        parquet.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading LibriSpeech test-clean (~350 MB) to {parquet} …")
        partial = parquet.with_suffix(".part")
        urllib.request.urlretrieve(TEST_CLEAN_URL, partial)
        partial.replace(parquet)
    table = pq.read_table(parquet, columns=["id", "speaker_id", "text", "audio"])
    return [
        Utterance(row["id"], int(row["speaker_id"]), row["text"], row["audio"]["bytes"])
        for row in table.to_pylist()
    ]


def build_meetings(
    utterances: list[Utterance],
    speaker_counts: list[int],
    minutes: float,
    rng: random.Random,
) -> tuple[list[Meeting], set[str]]:
    by_speaker: dict[int, list[Utterance]] = {}
    for utt in utterances:
        by_speaker.setdefault(utt.speaker, []).append(utt)
    pool = sorted(by_speaker)
    rng.shuffle(pool)

    meetings, used = [], set()
    for n in speaker_counts:
        speakers, pool = pool[:n], pool[n:]
        queues = {s: list(by_speaker[s]) for s in speakers}
        parts, turns, texts = [], [], []
        t, previous = 0.0, None
        while t < minutes * 60 and any(queues.values()):
            choices = [s for s in speakers if queues[s] and s != previous] or [
                s for s in speakers if queues[s]
            ]
            speaker = rng.choice(choices)
            gap = rng.uniform(0.15, 0.7)
            parts.append(np.zeros(int(gap * SR), dtype=np.float32))
            t += gap
            for _ in range(rng.choice((1, 1, 2))):
                if not queues[speaker]:
                    break
                utt = queues[speaker].pop(0)
                used.add(utt.id)
                turns.append(Turn(speaker, t, t + utt.seconds))
                texts.append(utt.text)
                parts.append(utt.audio)
                t += utt.seconds
            previous = speaker
        meetings.append(
            Meeting(f"{n} speakers", np.concatenate(parts), turns, " ".join(texts), speakers)
        )
    return meetings, used


def chunks(audio: np.ndarray, seconds: int) -> list[tuple[float, np.ndarray]]:
    """Fixed windows, as AudioRecorder yields them (no overlap)."""
    step = seconds * SR
    return [(i / SR, audio[i: i + step]) for i in range(0, audio.size, step)]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

_ABBREVIATIONS = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint"}


def normalize(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return [_ABBREVIATIONS.get(w, w) for w in text.split()]


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    ref, hyp = normalize(reference), normalize(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h))
        previous = current
    return previous[-1], len(ref)


def true_speaker_at(turns: list[Turn], t: float) -> int:
    best, distance = turns[0].speaker, float("inf")
    for turn in turns:
        if turn.start <= t < turn.end:
            return turn.speaker
        gap = turn.start - t if t < turn.start else t - turn.end
        if gap < distance:
            best, distance = turn.speaker, gap
    return best


def speaker_accuracy(labelled: list[tuple[float, str]], turns: list[Turn]) -> tuple[float, int]:
    """Word-level accuracy after the best one-to-one label mapping."""
    counts: dict[tuple[str, int], int] = {}
    for t, label in labelled:
        key = (label, true_speaker_at(turns, t))
        counts[key] = counts.get(key, 0) + 1
    matched, used_pred, used_true = 0, set(), set()
    for (pred, true), n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if pred not in used_pred and true not in used_true:
            matched += n
            used_pred.add(pred)
            used_true.add(true)
    found = len({label for _, label in labelled if label != "Unknown"})
    return (matched / len(labelled) if labelled else 0.0), found


def probe_memory() -> dict:
    """Run the default app configuration alone and report its footprint."""
    import wave

    spec = lt.ASR_MODELS[lt.DEFAULT_ASR_MODEL][0]
    sample_wav = sorted((lt.model_path(spec) / "test_wavs").glob("*.wav"))[0]
    with wave.open(str(sample_wav)) as wf:
        rate = wf.getframerate()
        clip = np.frombuffer(wf.readframes(wf.getnframes()), "<i2").astype(np.float32) / 32768
    clip = lt._resample(clip, rate, SR)
    chunk = np.tile(clip, int(np.ceil(15 * SR / clip.size)))[: 15 * SR]
    tr = lt.LocalTranscriber(diarize=True)
    start = time.perf_counter()
    tr.load()
    load_s = time.perf_counter() - start
    for i in range(5):
        tr.feed(chunk, SR, chunk_offset=15.0 * i)
    tr.flush()
    return {"load_s": round(load_s, 2), "peak_rss_mb": round(peak_rss_mb() or 0)}


def peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if sys.platform == "darwin" else rss / 1e3


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def bench_utterances(transcriber: lt.LocalTranscriber, utts: list[Utterance]) -> dict:
    errors = words = 0
    audio_s = compute_s = 0.0
    for utt in utts:
        start = time.perf_counter()
        hyp = "".join(w.text for w in transcriber.recognize(utt.audio))
        compute_s += time.perf_counter() - start
        audio_s += utt.seconds
        e, n = word_errors(utt.text, hyp)
        errors, words = errors + e, words + n
    return {
        "utterances": len(utts),
        "audio_minutes": round(audio_s / 60, 1),
        "wer_percent": round(100 * errors / words, 2),
        "speed_x_realtime": round(audio_s / compute_s, 1),
    }


def bench_chunked_asr(asr_model: str, meetings: list[Meeting], chunk_s: int, threads: int) -> dict:
    """WER on fixed chunks (as the app cuts them) and chunks lost entirely."""
    tr = lt.LocalTranscriber(diarize=False, asr_model=asr_model, num_threads=threads)
    errors = words = empty = total = 0
    for m in meetings:
        hyp = []
        for _, chunk in chunks(m.audio, chunk_s):
            text = "".join(w.text for w in tr.recognize(chunk))
            total += 1
            if not text.strip() and np.sqrt(np.mean(chunk**2)) > 0.01:
                empty += 1
            hyp.append(text)
        e, n = word_errors(m.reference, " ".join(hyp))
        errors, words = errors + e, words + n
    return {
        "chunked_wer_percent": round(100 * errors / words, 2),
        "empty_chunks": empty,
        "chunks": total,
    }


def stream_words(
    tr: lt.LocalTranscriber, audio: np.ndarray, chunk_s: int
) -> tuple[list[lt.LabelledWord], list[float]]:
    """Feed *audio* chunk by chunk as the app does, then flush.

    Returns the words and the time each chunk took (the flush counts toward
    the last chunk, as it happens right after it when recording stops).
    """
    tr.reset()
    words: list[lt.LabelledWord] = []
    times: list[float] = []
    for offset, chunk in chunks(audio, chunk_s):
        start = time.perf_counter()
        words += tr.feed_words(chunk, SR, chunk_offset=offset)
        times.append(time.perf_counter() - start)
    start = time.perf_counter()
    words += tr.flush_words()
    times[-1] += time.perf_counter() - start
    return words, times


def bench_pause_aligned_asr(asr_model: str, meetings: list[Meeting], chunk_s: int, threads: int) -> dict:
    """WER with the transcriber's pause-aligned chunking."""
    tr = lt.LocalTranscriber(diarize=False, asr_model=asr_model, num_threads=threads)
    errors = words = 0
    for m in meetings:
        hyp, _ = stream_words(tr, m.audio, chunk_s)
        e, n = word_errors(m.reference, "".join(w.text for w in hyp))
        errors, words = errors + e, words + n
    return {"pause_aligned_wer_percent": round(100 * errors / words, 2)}


def bench_threads(meetings: list[Meeting], thread_counts: list[int], chunk_s: int, n: int) -> list[dict]:
    sample = [c for m in meetings for _, c in chunks(m.audio, chunk_s) if c.size == chunk_s * SR][:n]
    rows = []
    for threads in thread_counts:
        tr = lt.LocalTranscriber(diarize=False, num_threads=threads)
        start = time.perf_counter()
        tr.load()
        load_s = time.perf_counter() - start
        tr.recognize(sample[0])  # warm-up
        times = []
        for c in sample:
            start = time.perf_counter()
            tr.recognize(c)
            times.append(time.perf_counter() - start)
        rows.append({
            "threads": threads,
            "load_s": round(load_s, 2),
            "chunk_p50_s": round(statistics.median(times), 3),
            "chunk_p95_s": round(pct(times, 0.95), 3),
            "chunk_max_s": round(max(times), 3),
        })
        del tr
        gc.collect()
    return rows


def bench_meetings(
    meetings: list[Meeting],
    *,
    chunk_s: int,
    threads: int,
    embedding: str,
    threshold: float,
) -> dict:
    """The app's loop: pause-aligned ASR + speaker labels, chunk by chunk."""
    tr = lt.LocalTranscriber(
        diarize=True,
        num_threads=threads,
        embedding_model=embedding,
        speaker_match_threshold=threshold,
    )
    start = time.perf_counter()
    tr.load()
    load_s = time.perf_counter() - start

    per_meeting, chunk_times = [], []
    for meeting in meetings:
        words, times = stream_words(tr, meeting.audio, chunk_s)
        chunk_times += times
        e, n = word_errors(meeting.reference, "".join(w.text for w in words))
        accuracy, found = speaker_accuracy(
            [((w.start + w.end) / 2, w.speaker) for w in words], meeting.turns
        )
        per_meeting.append({
            "meeting": meeting.name,
            "minutes": round(meeting.seconds / 60, 1),
            "wer_percent": round(100 * e / n, 2),
            "speaker_accuracy_percent": round(100 * accuracy, 1),
            "speakers_found": found,
            "speakers_true": len(meeting.speakers),
        })
    return {
        "embedding": embedding,
        "threshold": threshold,
        "load_s": round(load_s, 2),
        "chunk_p50_s": round(statistics.median(chunk_times), 3),
        "chunk_p95_s": round(pct(chunk_times, 0.95), 3),
        "chunk_max_s": round(max(chunk_times), 3),
        "meetings": per_meeting,
    }


def bench_speaker_sweep(
    meetings: list[Meeting],
    *,
    chunk_s: int,
    threads: int,
    embeddings: list[str],
    thresholds: list[float],
) -> list[dict]:
    """Speaker accuracy per embedding model x threshold.

    Cut points do not depend on the speaker settings, so ASR results are
    cached by audio content and computed only once.
    """
    asr_cache: dict[bytes, list[lt.Word]] = {}
    rows = []
    for embedding in embeddings:
        tr = lt.LocalTranscriber(diarize=True, num_threads=threads, embedding_model=embedding)
        recognize = tr.recognize

        def cached(samples, recognize=recognize):
            key = hashlib.blake2b(np.ascontiguousarray(samples).tobytes(), digest_size=16).digest()
            if key not in asr_cache:
                asr_cache[key] = recognize(samples)
            return asr_cache[key]

        tr.recognize = cached
        for threshold in thresholds:
            tr.speaker_match_threshold = threshold
            accuracies, found_vs_true = [], []
            for m in meetings:
                words, _ = stream_words(tr, m.audio, chunk_s)
                accuracy, found = speaker_accuracy(
                    [((w.start + w.end) / 2, w.speaker) for w in words], m.turns
                )
                accuracies.append(accuracy)
                found_vs_true.append(f"{found}/{len(m.speakers)}")
            rows.append({
                "embedding": embedding,
                "threshold": threshold,
                "mean_speaker_accuracy_percent": round(100 * statistics.mean(accuracies), 1),
                "per_meeting_accuracy_percent": [round(100 * a, 1) for a in accuracies],
                "speakers_found_vs_true": found_vs_true,
            })
            print(f"  {embedding:14s} thr={threshold:.2f}  acc={rows[-1]['mean_speaker_accuracy_percent']:5.1f}%  "
                  f"found {', '.join(found_vs_true)}", flush=True)
        del tr
        gc.collect()
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--parquet", type=Path,
                        default=lt.default_model_dir().parent / "benchmark" / "librispeech-test-clean.parquet")
    parser.add_argument("--utterances", type=int, default=200, help="utterances for the WER test")
    parser.add_argument("--meeting-speakers", default="2,3,4", help="speakers per synthetic meeting")
    parser.add_argument("--meeting-minutes", type=float, default=5.0)
    parser.add_argument("--chunk-seconds", type=int, default=15)
    parser.add_argument("--threads", default="1,2,4,8", help="thread counts to compare")
    parser.add_argument("--thread-chunks", type=int, default=30, help="15 s chunks per thread count")
    parser.add_argument("--embeddings", default=",".join(lt.EMBEDDING_MODELS))
    parser.add_argument("--asr-models", default=",".join(lt.ASR_MODELS), help="Parakeet versions to compare")
    parser.add_argument("--thresholds", default="0.3,0.4,0.5,0.6")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", type=Path, help="write all results here")
    parser.add_argument("--probe-memory", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.probe_memory:
        print(json.dumps(probe_memory()))
        return

    rng = random.Random(args.seed)
    thread_counts = [int(x) for x in args.threads.split(",")]
    results: dict = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "default_threads": lt.default_num_threads(),
        },
        "default_asr_model": lt.DEFAULT_ASR_MODEL,
    }
    asr_models = args.asr_models.split(",")

    print("Loading LibriSpeech test-clean …", flush=True)
    utterances = load_librispeech(args.parquet)
    meetings, used = build_meetings(
        utterances,
        [int(x) for x in args.meeting_speakers.split(",")],
        args.meeting_minutes,
        rng,
    )
    rest = [u for u in utterances if u.id not in used]
    wer_set = rng.sample(rest, min(args.utterances, len(rest)))
    print(f"  {len(utterances)} utterances; meetings: "
          + ", ".join(f"{m.name} ({m.seconds / 60:.1f} min)" for m in meetings), flush=True)

    # Make sure every model is downloaded before timing anything.
    for spec in (
        *(lt.ASR_MODELS[name][0] for name in asr_models),
        lt.PYANNOTE_SEGMENTATION,
        *lt.EMBEDDING_MODELS.values(),
    ):
        lt.ensure_model(spec)

    print("\n[1/4] Thread count vs per-chunk ASR latency", flush=True)
    results["threads"] = bench_threads(meetings, thread_counts, args.chunk_seconds, args.thread_chunks)
    for row in results["threads"]:
        print(f"  {row}")
    best_threads = min(results["threads"], key=lambda r: r["chunk_p50_s"])["threads"]

    print(f"\n[2/4] Accuracy per model: {len(wer_set)} whole utterances, then the meetings in "
          f"raw fixed {args.chunk_seconds} s chunks and pause-aligned ({best_threads} threads)", flush=True)
    results["asr_models"] = {}
    for name in asr_models:
        tr = lt.LocalTranscriber(diarize=False, asr_model=name, num_threads=best_threads)
        tr.load()
        row = {"utterances": bench_utterances(tr, wer_set)}
        del tr
        gc.collect()
        row["fixed_chunks"] = bench_chunked_asr(name, meetings, args.chunk_seconds, best_threads)
        gc.collect()
        row["pause_aligned"] = bench_pause_aligned_asr(name, meetings, args.chunk_seconds, best_threads)
        gc.collect()
        results["asr_models"][name] = row
        print(f"  {name}: {row}", flush=True)

    if not args.skip_sweep:
        print("\n[3/4] Speaker labelling: embedding model x match threshold", flush=True)
        results["speaker_sweep"] = bench_speaker_sweep(
            meetings,
            chunk_s=args.chunk_seconds,
            threads=best_threads,
            embeddings=args.embeddings.split(","),
            thresholds=[float(x) for x in args.thresholds.split(",")],
        )
        best = max(results["speaker_sweep"], key=lambda r: r["mean_speaker_accuracy_percent"])
        embedding, threshold = best["embedding"], best["threshold"]
        print(f"  best: {embedding}, threshold {threshold}")

    # The full loop uses the shipped defaults, so it shows what users get.
    embedding, threshold = lt.DEFAULT_EMBEDDING_MODEL, lt.DEFAULT_SPEAKER_MATCH_THRESHOLD
    print(f"\n[4/4] Full app loop on {args.chunk_seconds} s chunks (pause-aligned), defaults "
          f"({lt.DEFAULT_ASR_MODEL}, {embedding}, threshold {threshold})", flush=True)
    results["app_loop"] = bench_meetings(
        meetings, chunk_s=args.chunk_seconds, threads=best_threads,
        embedding=embedding, threshold=threshold,
    )
    print(json.dumps(results["app_loop"], indent=2))

    probe = subprocess.run(
        [sys.executable, __file__, "--probe-memory"], capture_output=True, text=True, check=True
    )
    results["app_footprint"] = json.loads(probe.stdout.strip().splitlines()[-1])
    print(f"\nApp footprint (default settings, separate process): {results['app_footprint']}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
        print(f"Results written to {args.json}")


if __name__ == "__main__":
    main()
