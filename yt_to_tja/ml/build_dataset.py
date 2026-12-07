"""Precompute beat-aligned audio features and parsed charts for all OpenTaiko Hub songs.

Usage:
    python -m yt_to_tja.ml.build_dataset --songs-dir "C:\\Users\\user\\AppData\\Local\\OpenTaiko Hub\\Songs" --out-dir data/namco_cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

from yt_to_tja.ml import AUDIO_FEAT_DIM
from yt_to_tja.ml.features import FEAT_HOP, FEAT_SR, MultiScaleMelExtractor
from yt_to_tja.ml.tja_parser import (
    EXCLUDE_CATEGORIES,
    ParsedChart,
    ParsedSong,
    normalize_title_key,
    parse_tja_file,
)


def _select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        from yt_to_tja.stems import _select_best_torch_device

        dev, label = _select_best_torch_device(torch)
        print(f"[build_dataset] Selected device: {dev} ({label})")
        return dev
    except Exception:
        return "cpu"


def _same_timeline(a: np.ndarray, b: np.ndarray, tol_sec: float = 0.010) -> bool:
    if len(a) != len(b):
        return False
    return bool(np.max(np.abs(a - b)) <= tol_sec)


def _check_song_alignment(frame_feats: np.ndarray, ref_chart: ParsedChart, duration_sec: float) -> Tuple[float, float]:
    """Quick onset-correlation sanity check using the already-computed Mel flux channels (144..192)."""
    # Flux channels are indices 144:192
    onset_env = np.mean(frame_feats[:, 144:192], axis=1)
    n_frames = len(onset_env)
    frame_dur = FEAT_HOP / float(FEAT_SR)
    note_mask = (ref_chart.tokens >= 1) & (ref_chart.tokens <= 4)
    note_times = ref_chart.tick_times[note_mask]
    valid = note_times[(note_times >= 0.2) & (note_times < duration_sec - 0.2)]
    if len(valid) < 12 or n_frames < 10:
        return 0.0, 1.0

    bg = float(np.mean(onset_env)) + 1e-6
    lags_ms = np.linspace(-80.0, 80.0, 33)  # 5 ms step
    # Expected peak is around +5ms due to centered STFT 2-frame flux
    best_score = -1.0
    best_lag = 0.0
    for lag in lags_ms:
        pos = (valid + 0.005 + lag / 1000.0) / frame_dur
        idx = np.clip(np.round(pos).astype(np.int64), 0, n_frames - 1)
        sc = float(np.mean(onset_env[idx]))
        if sc > best_score:
            best_score = sc
            best_lag = float(lag)

    return best_lag, best_score / bg


def _load_one(
    tja_path: Path,
    songs_dir: Path,
    load_stereo: bool = True,
) -> Optional[Tuple[str, ParsedSong, Optional[np.ndarray], int, np.ndarray]]:
    try:
        song = parse_tja_file(tja_path)
        if song is None:
            return None
        y, sr = sf.read(str(song.audio_path), dtype="float32", always_2d=True)
        mono = y.mean(axis=1)
        if sr != FEAT_SR:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=FEAT_SR, res_type="soxr_lq").astype(np.float32)
        wav_stereo = y.T.copy() if load_stereo else None
        tja_rel = tja_path.relative_to(songs_dir).as_posix()
        return tja_rel, song, wav_stereo, int(sr), mono
    except Exception as exc:
        print(f"  [WARN] Failed to load {tja_path.name}: {exc}", flush=True)
        return None


def assign_splits(songs_meta: List[Dict[str, Any]], val_frac: float = 0.05, test_frac: float = 0.05) -> None:
    """Deterministically assign train/val/test strictly by normalized title group (zero leakage)."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in songs_meta:
        groups[s["title_key"]].append(s)

    for key, items in groups.items():
        # Deterministic hash in [0, 1)
        h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        if h < test_frac:
            split = "test"
        elif h < test_frac + val_frac:
            split = "val"
        else:
            split = "train"
        for it in items:
            it["split"] = split


def build_cache(
    songs_dir: Path,
    out_dir: Path,
    device: str = "auto",
    workers: int = 12,
    limit: Optional[int] = None,
    max_align_lag_ms: float = 35.0,
    min_align_ratio: float = 1.35,
    use_demucs: bool = True,
    demucs_batch_size: int = 4,
    demucs_overlap: float = 0.12,
    resume: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = _select_device(device)
    extractor = MultiScaleMelExtractor(device=dev)

    if use_demucs:
        from yt_to_tja.stems import is_demucs_available, separate_stems_from_stereo

        if not is_demucs_available():
            print("[build_dataset] WARNING: Demucs not available; falling back to zero-filled stem channels.", flush=True)
            use_demucs = False
        else:
            print(
                f"[build_dataset] Demucs 4-stem extraction ENABLED "
                f"(htdemucs, device={dev}, batch_size={demucs_batch_size}, overlap={demucs_overlap:.2f})",
                flush=True,
            )

    tja_files = sorted(
        p
        for p in songs_dir.rglob("*.tja")
        if p.relative_to(songs_dir).parts[0] not in EXCLUDE_CATEGORIES
    )
    if limit is not None:
        tja_files = tja_files[:limit]

    print(f"[build_dataset] Discovered {len(tja_files)} standard .tja files in {songs_dir}", flush=True)

    songs_out_dir = out_dir / "songs"
    songs_out_dir.mkdir(parents=True, exist_ok=True)
    meta_jsonl_path = out_dir / "songs_meta.jsonl"

    manifest_songs: List[Dict[str, Any]] = []
    manifest_charts: List[Dict[str, Any]] = []
    stats_course = Counter()
    stats_genre = Counter()
    token_counts = Counter()
    lags: List[float] = []
    skipped = 0
    skipped_misaligned = 0
    demucs_ok = 0
    demucs_fail = 0
    total_ticks_saved = 0
    unique_timelines = 0
    done_rel_paths: set[str] = set()

    if resume and meta_jsonl_path.exists():
        for line in meta_jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            tja_rel = rec.get("tja_rel")
            if not tja_rel:
                continue
            if rec.get("status") == "saved":
                entry = rec["entry"]
                npz_path = out_dir / entry["npz"]
                if not npz_path.exists():
                    continue
                done_rel_paths.add(tja_rel)
                manifest_songs.append(entry)
                lags.append(float(entry.get("align_lag_ms", 0.0)))
                stats_genre[entry["genre"]] += 1
                if entry.get("has_demucs"):
                    demucs_ok += 1
                else:
                    demucs_fail += 1
                total_ticks_saved += int(rec.get("ticks_saved", 0))
                unique_timelines += int(rec.get("unique_timelines", 0))
                for cm in entry.get("charts", []):
                    stats_course[cm["course"]] += 1
                for k_str, cnt in (rec.get("token_counts") or {}).items():
                    token_counts[int(k_str)] += int(cnt)
            elif rec.get("status") == "misaligned":
                done_rel_paths.add(tja_rel)
                skipped_misaligned += 1
            elif rec.get("status") == "skipped":
                done_rel_paths.add(tja_rel)
                skipped += 1
        print(
            f"[build_dataset] Resumed {len(done_rel_paths)} prior items "
            f"(saved={len(manifest_songs)}, misaligned={skipped_misaligned}, skipped={skipped})",
            flush=True,
        )
    elif meta_jsonl_path.exists():
        meta_jsonl_path.unlink()

    remaining_files = [p for p in tja_files if p.relative_to(songs_dir).as_posix() not in done_rel_paths]
    next_song_id = (max((int(s["song_id"]) for s in manifest_songs), default=-1) + 1)

    from collections import deque

    def _worker(p: Path):
        return _load_one(p, songs_dir=songs_dir, load_stereo=use_demucs)

    max_in_flight = max(4, min(workers * 2, 16))
    log_every = 50 if use_demucs else 250
    t_loop0 = time.time()

    with meta_jsonl_path.open("a", encoding="utf-8") as meta_fh:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            it = iter(remaining_files)
            for _ in range(min(max_in_flight, len(remaining_files))):
                pending.append(pool.submit(_worker, next(it)))

            idx = -1
            while pending:
                idx += 1
                fut = pending.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(pool.submit(_worker, nxt))
                res = fut.result()
                if res is None:
                    skipped += 1
                    continue
                tja_rel, song, wav_stereo, orig_sr, mono = res

                # Step 1: fast GPU base Mel/flux extraction (~3ms) for alignment & duration gate
                try:
                    base_feats, duration_sec = extractor.extract_frame_features(mono, stems=None)
                except Exception as exc:
                    print(f"  [WARN] GPU feature extraction failed on {song.title}: {exc}", flush=True)
                    skipped += 1
                    meta_fh.write(json.dumps({"tja_rel": tja_rel, "status": "skipped"}, ensure_ascii=False) + "\n")
                    continue

                if duration_sec < 10.0:
                    skipped += 1
                    meta_fh.write(json.dumps({"tja_rel": tja_rel, "status": "skipped"}, ensure_ascii=False) + "\n")
                    continue

                # Pick Oni (or highest course) as alignment reference BEFORE running Demucs
                ref_chart = max(song.charts, key=lambda c: (c.course_id, c.num_notes))
                best_lag_ms, peak_ratio = _check_song_alignment(base_feats, ref_chart, duration_sec)
                if (max_align_lag_ms > 0 and abs(best_lag_ms) > max_align_lag_ms) or (
                    min_align_ratio > 0 and peak_ratio < min_align_ratio
                ):
                    skipped_misaligned += 1
                    meta_fh.write(json.dumps({"tja_rel": tja_rel, "status": "misaligned"}, ensure_ascii=False) + "\n")
                    continue

                # Step 2: run batched GPU Demucs 4-stem separation on accepted songs only!
                has_demucs = False
                if use_demucs and wav_stereo is not None:
                    stems = separate_stems_from_stereo(
                        wav_stereo=wav_stereo,
                        orig_sr=orig_sr,
                        target_sr=FEAT_SR,
                        device=dev,
                        batch_size=demucs_batch_size,
                        overlap=demucs_overlap,
                    )
                    if stems is not None:
                        try:
                            frame_feats, duration_sec = extractor.extract_frame_features(mono, stems=stems)
                            has_demucs = True
                            demucs_ok += 1
                        except Exception as exc:
                            print(f"  [WARN] Stem feature extraction failed on {song.title}: {exc}", flush=True)
                            frame_feats = base_feats
                            demucs_fail += 1
                    else:
                        frame_feats = base_feats
                        demucs_fail += 1
                else:
                    frame_feats = base_feats

                lags.append(best_lag_ms)

                # Deduplicate timelines across Easy/Normal/Hard/Oni/Edit within the same song
                timelines: List[np.ndarray] = []
                arrays_to_save: Dict[str, np.ndarray] = {}
                song_charts_meta: List[Dict[str, Any]] = []
                song_tok_counts = Counter()
                song_ticks_saved = 0
                song_unique_tl = 0

                for c_idx, ch in enumerate(song.charts):
                    if len(ch.tokens) < 48:
                        continue
                    audio_idx = -1
                    for t_i, tl in enumerate(timelines):
                        if _same_timeline(ch.tick_times, tl):
                            audio_idx = t_i
                            break
                    if audio_idx < 0:
                        audio_idx = len(timelines)
                        timelines.append(ch.tick_times)
                        sampled = extractor.sample_at_ticks(frame_feats, ch.tick_times)
                        arrays_to_save[f"audio_{audio_idx}"] = sampled
                        song_ticks_saved += len(sampled)
                        song_unique_tl += 1

                    arrays_to_save[f"c{c_idx}_tokens"] = ch.tokens
                    arrays_to_save[f"c{c_idx}_gogo"] = ch.gogo
                    arrays_to_save[f"c{c_idx}_tick_bpm"] = ch.tick_bpm.astype(np.float16)
                    arrays_to_save[f"c{c_idx}_tick_in_beat"] = ch.tick_in_beat
                    arrays_to_save[f"c{c_idx}_beat_in_meas"] = ch.beat_in_meas
                    arrays_to_save[f"c{c_idx}_meas_mod4"] = ch.meas_mod4
                    arrays_to_save[f"c{c_idx}_meas_len_ticks"] = ch.meas_len_ticks
                    arrays_to_save[f"c{c_idx}_measure_starts"] = ch.measure_starts

                    vals, cnts = np.unique(ch.tokens, return_counts=True)
                    for v, cnt in zip(vals.tolist(), cnts.tolist()):
                        token_counts[int(v)] += int(cnt)
                        song_tok_counts[int(v)] += int(cnt)

                    stats_course[ch.course] += 1
                    song_charts_meta.append({
                        "chart_idx": c_idx,
                        "audio_idx": audio_idx,
                        "course": ch.course,
                        "course_id": ch.course_id,
                        "level": ch.level,
                        "num_ticks": int(len(ch.tokens)),
                        "num_measures": int(len(ch.measure_starts)),
                        "num_notes": int(ch.num_notes),
                        "gogo_frac": round(float(np.mean(ch.gogo)), 4),
                        "has_branch": bool(ch.has_branch),
                    })

                if not song_charts_meta:
                    skipped += 1
                    meta_fh.write(json.dumps({"tja_rel": tja_rel, "status": "skipped"}, ensure_ascii=False) + "\n")
                    continue

                total_ticks_saved += song_ticks_saved
                unique_timelines += song_unique_tl

                song_id = next_song_id
                next_song_id += 1
                npz_rel = f"songs/song_{song_id:05d}.npz"
                np.savez(out_dir / npz_rel, **arrays_to_save)

                stats_genre[song.genre] += 1
                song_entry = {
                    "song_id": song_id,
                    "npz": npz_rel,
                    "title": song.title,
                    "title_key": normalize_title_key(song.title),
                    "genre": song.genre,
                    "genre_id": song.genre_id,
                    "base_bpm": round(float(song.base_bpm), 2),
                    "duration_sec": round(float(duration_sec), 2),
                    "align_lag_ms": round(float(best_lag_ms), 1),
                    "align_ratio": round(float(peak_ratio), 2),
                    "has_demucs": has_demucs,
                    "charts": song_charts_meta,
                }
                manifest_songs.append(song_entry)
                meta_fh.write(
                    json.dumps(
                        {
                            "tja_rel": tja_rel,
                            "status": "saved",
                            "entry": song_entry,
                            "ticks_saved": song_ticks_saved,
                            "unique_timelines": song_unique_tl,
                            "token_counts": {str(k): int(v) for k, v in song_tok_counts.items()},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                meta_fh.flush()

                if (idx + 1) % log_every == 0 or (idx + 1) == len(remaining_files):
                    elapsed = time.time() - t_loop0
                    rate = (idx + 1) / max(1e-6, elapsed)
                    eta = (len(remaining_files) - (idx + 1)) / max(1e-6, rate)
                    print(
                        f"  [{len(done_rel_paths) + idx + 1:4d}/{len(tja_files)}] saved={len(manifest_songs)} "
                        f"charts={sum(stats_course.values())} demucs={demucs_ok} misalign={skipped_misaligned} "
                        f"skipped={skipped} ({rate:.2f} songs/s, ETA {eta / 60.0:.1f} min)",
                        flush=True,
                    )

    assign_splits(manifest_songs, val_frac=0.05, test_frac=0.05)

    split_counts = Counter()
    for s in manifest_songs:
        sp = s["split"]
        for cm in s["charts"]:
            split_counts[sp] += 1
            manifest_charts.append({
                "song_id": s["song_id"],
                "npz": s["npz"],
                "split": sp,
                "genre_id": s["genre_id"],
                "base_bpm": s["base_bpm"],
                "align_lag_ms": s["align_lag_ms"],
                "align_ratio": s["align_ratio"],
                **cm,
            })

    lags_arr = np.array(lags, dtype=np.float32) if lags else np.zeros(1)
    summary = {
        "songs_dir": str(songs_dir),
        "audio_feat_dim": AUDIO_FEAT_DIM,
        "use_demucs": use_demucs,
        "demucs_songs": demucs_ok,
        "demucs_failed": demucs_fail,
        "num_songs": len(manifest_songs),
        "num_charts": len(manifest_charts),
        "skipped": skipped,
        "skipped_misaligned": skipped_misaligned,
        "max_align_lag_ms": max_align_lag_ms,
        "min_align_ratio": min_align_ratio,
        "unique_timelines": unique_timelines,
        "total_audio_ticks": total_ticks_saved,
        "split_charts": dict(split_counts),
        "courses": dict(stats_course),
        "genres": dict(stats_genre),
        "token_counts": {str(k): int(v) for k, v in sorted(token_counts.items())},
        "align_lag_median_ms": round(float(np.median(lags_arr)), 1),
        "align_lag_p90_abs_ms": round(float(np.percentile(np.abs(lags_arr), 90)), 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    manifest = {
        "summary": summary,
        "songs": manifest_songs,
        "charts": manifest_charts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Dataset Cache Complete ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build beat-aligned OpenTaiko Hub ML dataset cache.")
    parser.add_argument(
        "--songs-dir",
        type=Path,
        default=Path(r"C:\Users\user\AppData\Local\OpenTaiko Hub\Songs"),
        help="Path to OpenTaiko Hub Songs folder.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/namco_cache"),
        help="Output cache directory.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda:1, cpu.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU audio loader threads.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for smoke testing.")
    parser.add_argument(
        "--max-align-lag-ms",
        type=float,
        default=35.0,
        help="Exclude songs with |align_lag_ms| above this threshold (0 to disable; default: 35.0).",
    )
    parser.add_argument(
        "--min-align-ratio",
        type=float,
        default=1.35,
        help="Exclude songs with onset correlation peak ratio below this threshold (0 to disable; default: 1.35).",
    )
    parser.add_argument(
        "--no-demucs",
        dest="use_demucs",
        action="store_false",
        default=True,
        help="Disable Demucs 4-stem extraction (zero-fill stem channels 196..211).",
    )
    parser.add_argument("--demucs-batch-size", type=int, default=4, help="GPU chunk batch size for HTDemucs.")
    parser.add_argument("--demucs-overlap", type=float, default=0.12, help="HTDemucs chunk overlap fraction.")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume an interrupted dataset cache build using songs_meta.jsonl.",
    )
    args = parser.parse_args()

    build_cache(
        songs_dir=args.songs_dir,
        out_dir=args.out_dir,
        device=args.device,
        workers=args.workers,
        limit=args.limit,
        max_align_lag_ms=args.max_align_lag_ms,
        min_align_ratio=args.min_align_ratio,
        use_demucs=args.use_demucs,
        demucs_batch_size=args.demucs_batch_size,
        demucs_overlap=args.demucs_overlap,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
