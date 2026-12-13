"""Diarization pipeline using ERes2Net-Large.

Tối ưu hiệu năng:
- Batch GPU inference cho cả clustering pass và boundary refinement pass
- Sử dụng embed_direct() / embed_batch() thay vì file I/O
- Giảm số lần gọi model đáng kể nhờ gom batch
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speaker_diarize.audio_io import load_audio, save_audio
from speaker_diarize.clustering import TwoSpeakerClusterer, batch_cluster_two
from speaker_diarize.embedding import ERes2NetEmbedder
from speaker_diarize.segmentation import RmsVad, SlidingWindowBuffer, SpeechWindow

LABELS = ("Speaker A", "Speaker B")
ROLE_TEACHER = "Teacher"
ROLE_STUDENT = "Student"


@dataclass
class DiarizationSegment:
    start: float
    end: float
    speaker: str
    confidence: float
    teacher_score: float | None = None
    student_score: float | None = None


@dataclass
class SplitResult:
    segments: list[DiarizationSegment]
    duration_sec: float
    teacher_cluster: int | None = None
    teacher_segments: list[DiarizationSegment] | None = None
    student_segments: list[DiarizationSegment] | None = None
    teacher_path: Path | None = None
    student_path: Path | None = None


class TwoSpeakerSplitter:
    """Diarize a 2-speaker recording and export separate audio tracks."""

    def __init__(
        self,
        device: str = "cpu",
        embedder: ERes2NetEmbedder | None = None,
        vad: RmsVad | None = None,
        vad_threshold_db: float = -42.0,
        cluster_window_sec: float = 1.5,
        boundary_window_sec: float = 0.75,
        min_speech_sec: float = 0.25,
        min_segment_sec: float = 0.3,
        merge_gap_sec: float = 0.5,
        consecutive_merge_gap_sec: float = 2.5,
        step_sec: float = 0.5,
        boundary_step_sec: float = 0.1,
        min_similarity_threshold: float = 0.40,
        switch_penalty_continuous: float = 1.45,
        switch_penalty_pause: float = 0.55,
        short_turn_max_sec: float = 1.3,
        short_turn_min_margin: float = 0.10,
    ) -> None:
        self.embedder = embedder or ERes2NetEmbedder(device=device)
        self.vad = vad or RmsVad(threshold_db=vad_threshold_db)
        self.min_segment_sec = min_segment_sec
        self.merge_gap_sec = merge_gap_sec
        self.consecutive_merge_gap_sec = consecutive_merge_gap_sec
        self.min_similarity_threshold = min_similarity_threshold
        self.switch_penalty_continuous = float(switch_penalty_continuous)
        self.switch_penalty_pause = float(switch_penalty_pause)
        self.short_turn_max_sec = float(short_turn_max_sec)
        self.short_turn_min_margin = float(short_turn_min_margin)
        self.buffer = SlidingWindowBuffer(window_sec=cluster_window_sec, step_sec=step_sec)
        self.boundary_buffer = SlidingWindowBuffer(
            window_sec=boundary_window_sec, 
            step_sec=boundary_step_sec, 
            min_speech_sec=min_speech_sec
        )

    def split_file(
        self,
        input_path: str | Path,
        output_dir: str | Path | None = None,
        *,
        teacher_reference_path: str | Path | None = None,
        teacher_embedding: np.ndarray | None = None,
        student_embedding: np.ndarray | None = None,
        apply_denoise: bool = True,
    ) -> SplitResult:
        input_path = Path(input_path)

        teacher_emb = teacher_embedding
        if teacher_emb is None and teacher_reference_path:
            teacher_emb = self._embed_reference(teacher_reference_path)
        elif teacher_emb is not None:
            pass

        audio, sr = load_audio(input_path)

        diarize_audio = audio
        if apply_denoise:
            from speaker_diarize.denoise import denoise_with_deepfilternet, level_audio_to_target
            print("[Info] Applying DeepFilterNet denoise and leveling for accurate VAD segmentation...")
            diarize_audio, _ = denoise_with_deepfilternet(audio, sr)
            diarize_audio = level_audio_to_target(diarize_audio, sr)

        segments, teacher_cluster = self._diarize(
            diarize_audio, sr, teacher_emb=teacher_emb, student_emb=student_embedding
        )

        teacher_segments = [s for s in segments if s.speaker == ROLE_TEACHER] if teacher_cluster is not None else None
        student_segments = [s for s in segments if s.speaker == ROLE_STUDENT] if teacher_cluster is not None else None

        teacher_path = student_path = None
        if teacher_segments is not None and student_segments is not None:
            teacher_track = np.zeros_like(audio)
            student_track = np.zeros_like(audio)
            for s in teacher_segments:
                teacher_track[int(s.start * sr):int(s.end * sr)] = audio[int(s.start * sr):int(s.end * sr)]
            for s in student_segments:
                student_track[int(s.start * sr):int(s.end * sr)] = audio[int(s.start * sr):int(s.end * sr)]
            
            if output_dir is not None:
                out_dir = Path(output_dir)
            else:
                out_dir = input_path.parent / f"{input_path.stem}_split"
            out_dir.mkdir(parents=True, exist_ok=True)
            teacher_path = out_dir / f"{input_path.stem}_teacher.wav"
            student_path = out_dir / f"{input_path.stem}_student.wav"
            csv_path = out_dir / f"{input_path.stem}_cosine_scores.csv"
            
            save_audio(teacher_path, teacher_track, sr)
            save_audio(student_path, student_track, sr)
            
            # Lưu file CSV hiển thị điểm cosine
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("Start,End,Assigned_Speaker,Teacher_Score,Student_Score\n")
                for s in segments:
                    ts = f"{s.teacher_score:.4f}" if s.teacher_score is not None else "N/A"
                    ss = f"{s.student_score:.4f}" if s.student_score is not None else "N/A"
                    f.write(f"{s.start:.2f},{s.end:.2f},{s.speaker},{ts},{ss}\n")

        return SplitResult(
            segments=segments,
            duration_sec=len(audio) / sr,
            teacher_cluster=teacher_cluster,
            teacher_segments=teacher_segments,
            student_segments=student_segments,
            teacher_path=teacher_path,
            student_path=student_path,
        )

    def _embed_reference(self, reference_path: str | Path, apply_denoise: bool = True) -> np.ndarray:
        """Trích xuất embedding tham chiếu cho 1 giọng nói (dùng embed_batch cho tốc độ)."""
        audio, sr = load_audio(reference_path)
        
        if apply_denoise:
            from speaker_diarize.denoise import denoise_with_deepfilternet, level_audio_to_target
            audio, _ = denoise_with_deepfilternet(audio, sr)
            audio = level_audio_to_target(audio, sr)
            
        # Lọc windows có giọng nói
        speech_windows = [w for w in self.buffer.iter_windows(audio) if self.vad.is_speech(w.audio)]

        if speech_windows:
            # Batch inference: gom tất cả windows → 1 lần GPU forward
            audio_list = [w.audio for w in speech_windows]
            embs = self.embedder.embed_batch(audio_list)
        
        if speech_windows and embs:
            vec = np.mean(embs, axis=0).astype(np.float32)
        else:
            vec = self.embedder.embed_direct(audio)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def _diarize(
        self,
        audio: np.ndarray,
        sample_rate: int,
        teacher_emb: np.ndarray | None = None,
        student_emb: np.ndarray | None = None,
    ) -> tuple[list[DiarizationSegment], int | None]:
        t0 = time.time()

        # ════════════════════════════════════════════════════════════════════
        # Pass 1: Clustering — Gom speech windows → Batch GPU Inference
        # ════════════════════════════════════════════════════════════════════
        all_cluster_windows = self.buffer.iter_windows(audio)
        speech_cluster_windows = [w for w in all_cluster_windows if self.vad.is_speech(w.audio)]

        if not speech_cluster_windows:
            raise ValueError("Không phát hiện giọng nói trong file audio.")

        # Batch inference: gom tất cả speech windows → 1 lần GPU forward
        cluster_audio_list = [w.audio for w in speech_cluster_windows]
        cluster_embeddings = self.embedder.embed_batch(cluster_audio_list)

        # Loại bỏ windows mà embedding extraction thất bại (quá ngắn)
        windows: list[SpeechWindow] = []
        embeddings: list[np.ndarray] = []
        for w, emb in zip(speech_cluster_windows, cluster_embeddings):
            if emb is not None:
                windows.append(w)
                embeddings.append(emb)

        if not windows:
            raise ValueError("Không phát hiện giọng nói trong file audio.")

        t1 = time.time()
        print(f"[Diarize] Pass 1 Clustering: {len(windows)} windows embedded in {t1 - t0:.2f}s (batch)")

        teacher_cluster: int | None = None
        labels = batch_cluster_two(embeddings)
        centers = self._cluster_centers(embeddings, labels)
        n_clusters = len(set(labels))

        if n_clusters == 1:
            if teacher_emb is not None and student_emb is not None:
                sim_t0 = float(np.dot(centers[0], teacher_emb))
                sim_s0 = float(np.dot(centers[0], student_emb))
                teacher_cluster = 0 if sim_t0 >= sim_s0 else 1
                print(f"\n[Mapping Similarity - Single Cluster]")
                print(f"- Cluster 0 vs Teacher: {sim_t0:.3f}, vs Student: {sim_s0:.3f} => {'Teacher' if teacher_cluster == 0 else 'Student'}")
            elif teacher_emb is not None or student_emb is not None:
                teacher_cluster = 0 if teacher_emb is not None else 1
            else:
                teacher_cluster = None
        elif teacher_emb is not None or student_emb is not None:
            sim_t0 = float(np.dot(centers[0], teacher_emb)) if teacher_emb is not None else 0.0
            sim_t1 = float(np.dot(centers[1], teacher_emb)) if teacher_emb is not None else 0.0
            sim_s0 = float(np.dot(centers[0], student_emb)) if student_emb is not None else 0.0
            sim_s1 = float(np.dot(centers[1], student_emb)) if student_emb is not None else 0.0

            score_a = sim_t0 + sim_s1
            score_b = sim_t1 + sim_s0

            teacher_cluster = 0 if score_a >= score_b else 1
            print(f"\n[Mapping Similarity (In-Domain Clusters + Reference Mapping)]")
            print(f"- Giao vien (Teacher) so voi Cluster 0: {sim_t0:.3f}, Cluster 1: {sim_t1:.3f}")
            print(f"- Hoc sinh (Student)  so voi Cluster 0: {sim_s0:.3f}, Cluster 1: {sim_s1:.3f}")
            print(f"=> Quyet dinh: Gan Giao vien = Cluster {teacher_cluster}, Hoc sinh = Cluster {1 - teacher_cluster}")
        else:
            teacher_cluster = None

        # ════════════════════════════════════════════════════════════════════
        # Pass 2: Boundary Refinement — Energy-Weighted Signed Margin + 2-State Viterbi
        # ════════════════════════════════════════════════════════════════════
        t2 = time.time()
        frame_len = max(1, int(0.05 * sample_rate))
        n_frames = max(1, len(audio) // frame_len)
        trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
        vad_speech = frame_rms > self.vad.threshold_lin
        # 50ms dilation around active speech frames so edges stay crisp without cross-speaker bleed
        is_speech = vad_speech.copy()
        if n_frames > 1:
            is_speech[:-1] |= vad_speech[1:]
            is_speech[1:] |= vad_speech[:-1]

        speech_boundary_windows: list[SpeechWindow] = []
        if n_clusters == 1:
            states = np.zeros(n_frames, dtype=np.int32)
        else:
            all_boundary_windows = self.boundary_buffer.iter_windows(audio)
            speech_boundary_windows = [
                w for w in all_boundary_windows if self.vad.is_speech(w.audio, min_ratio=0.15)
            ]
            margin_sum = np.zeros(n_frames, dtype=np.float64)
            weight_sum = np.zeros(n_frames, dtype=np.float64)

            if speech_boundary_windows:
                boundary_audio_list = [w.audio for w in speech_boundary_windows]
                boundary_embeddings = self.embedder.embed_batch(boundary_audio_list)

                for w, emb in zip(speech_boundary_windows, boundary_embeddings):
                    if emb is None:
                        continue
                    margin = float(np.dot(emb, centers[0])) - float(np.dot(emb, centers[1]))
                    f0 = max(0, w.start_sample // frame_len)
                    f1 = min(n_frames, max(f0 + 1, (w.end_sample + frame_len - 1) // frame_len))
                    sr_ratio = float(np.mean(vad_speech[f0:f1])) if f1 > f0 else 0.0
                    wt = max(0.05, sr_ratio)
                    seg_len = f1 - f0
                    tri = (
                        1.0 - np.abs(np.linspace(-1.0, 1.0, seg_len)) * 0.5
                        if seg_len > 1
                        else np.ones(1, dtype=np.float64)
                    )
                    margin_sum[f0:f1] += margin * wt * tri
                    weight_sum[f0:f1] += wt * tri

            obs = np.where(weight_sum > 1e-6, margin_sum / (weight_sum + 1e-9), 0.0)
            obs_eff = np.where(vad_speech, obs, 0.0)
            states = self._viterbi_decode_states(
                obs_eff,
                vad_speech,
                p_cont=self.switch_penalty_continuous,
                p_pause=self.switch_penalty_pause,
            )

        t3 = time.time()
        print(f"[Diarize] Pass 2 Boundary: {len(speech_boundary_windows)} windows embedded in {t3 - t2:.2f}s (batch)")

        frame_sec = frame_len / float(sample_rate)
        raw_segments = []
        cur_state: int | None = None
        cur_start = 0
        for t_idx in range(n_frames):
            if not is_speech[t_idx]:
                if cur_state is not None:
                    raw_segments.append({
                        "start": cur_start * frame_sec,
                        "end": t_idx * frame_sec,
                        "cluster": cur_state,
                    })
                    cur_state = None
            else:
                st_t = int(states[t_idx])
                if cur_state is None:
                    cur_state = st_t
                    cur_start = t_idx
                elif st_t != cur_state:
                    raw_segments.append({
                        "start": cur_start * frame_sec,
                        "end": t_idx * frame_sec,
                        "cluster": cur_state,
                    })
                    cur_state = st_t
                    cur_start = t_idx
        if cur_state is not None:
            raw_segments.append({
                "start": cur_start * frame_sec,
                "end": n_frames * frame_sec,
                "cluster": cur_state,
            })

        raw_segments = [s for s in raw_segments if (s["end"] - s["start"]) >= self.min_segment_sec]
        
        merged_segments = []
        for seg in raw_segments:
            if not merged_segments:
                merged_segments.append(seg)
                continue
                
            last = merged_segments[-1]
            if last["cluster"] == seg["cluster"] and (seg["start"] - last["end"] < self.merge_gap_sec):
                last["end"] = seg["end"]
            else:
                merged_segments.append(seg)

        if n_clusters > 1:
            merged_segments = self._verify_short_sandwiched_turns(audio, sample_rate, merged_segments, centers)

        # ════════════════════════════════════════════════════════════════════
        # Pass 3: Role Assignment from In-Domain Clustered Segments
        # (Uses in-domain session centroids from Pass 1+2 to avoid out-of-domain
        # channel/mic bias and short-utterance drops on child voices)
        # ════════════════════════════════════════════════════════════════════
        t4 = time.time()
        final_segments = []
        for s in merged_segments:
            if teacher_cluster is not None:
                role = ROLE_TEACHER if s["cluster"] == teacher_cluster else ROLE_STUDENT
            else:
                role = LABELS[s["cluster"]]

            final_segments.append(DiarizationSegment(
                start=s["start"], end=s["end"], speaker=role, confidence=1.0,
                teacher_score=None, student_score=None
            ))

        t5 = time.time()
        print(f"[Diarize] Pass 3 Role Assignment: {len(merged_segments)} segments finalized in {t5 - t4:.2f}s")

        # Hậu xử lý: Gộp các lượt nói liền kề của cùng 1 người nếu người kia không nói xen vào
        merged_roles = []
        for seg in final_segments:
            if not merged_roles:
                merged_roles.append(seg)
                continue
            last = merged_roles[-1]
            gap = seg.start - last.end
            if last.speaker == seg.speaker and (gap <= self.consecutive_merge_gap_sec):
                d1 = max(0.01, last.end - last.start)
                d2 = max(0.01, seg.end - seg.start)
                last.end = seg.end
                if last.teacher_score is not None and seg.teacher_score is not None:
                    last.teacher_score = round((last.teacher_score * d1 + seg.teacher_score * d2) / (d1 + d2), 4)
                if last.student_score is not None and seg.student_score is not None:
                    last.student_score = round((last.student_score * d1 + seg.student_score * d2) / (d1 + d2), 4)
            else:
                merged_roles.append(seg)
        final_segments = merged_roles

        total_time = time.time() - t0
        print(f"[Diarize] ✅ Total diarization completed in {total_time:.2f}s ({len(final_segments)} segments)")
        return final_segments, teacher_cluster

    def _verify_short_sandwiched_turns(
        self,
        audio: np.ndarray,
        sample_rate: int,
        segs: list[dict],
        centers: list[np.ndarray],
    ) -> list[dict]:
        """Keep a short turn sandwiched between the other speaker only if its own embedding clearly matches its Pass-1 centroid.

        Rejected false flips are absorbed back into the surrounding speaker and re-merged.
        """
        if len(segs) < 3 or len(centers) < 2:
            return segs
        cand = [
            i for i in range(1, len(segs) - 1)
            if (segs[i]["end"] - segs[i]["start"]) < self.short_turn_max_sec
            and segs[i - 1]["cluster"] == segs[i + 1]["cluster"] != segs[i]["cluster"]
        ]
        if not cand:
            return segs
        cents = {k: centers[k] / (np.linalg.norm(centers[k]) + 1e-9) for k in (0, 1)}
        cand_embs = self.embedder.embed_batch(
            [audio[int(segs[i]["start"] * sample_rate):int(segs[i]["end"] * sample_rate)] for i in cand]
        )
        for i, e in zip(cand, cand_embs):
            own = segs[i]["cluster"]
            if e is None:
                segs[i]["cluster"] = 1 - own
                continue
            e = e / (np.linalg.norm(e) + 1e-9)
            margin = float(np.dot(e, cents[own])) - float(np.dot(e, cents[1 - own]))
            if margin < self.short_turn_min_margin:
                segs[i]["cluster"] = 1 - own
        out: list[dict] = []
        for s in segs:
            if out and out[-1]["cluster"] == s["cluster"] and (s["start"] - out[-1]["end"]) < self.merge_gap_sec:
                out[-1]["end"] = s["end"]
            else:
                out.append(dict(s))
        return out

    @staticmethod
    def _viterbi_decode_states(
        obs_eff: np.ndarray,
        vad_speech: np.ndarray,
        *,
        p_cont: float = 1.45,
        p_pause: float = 0.55,
        pause_frames: int = 5,
    ) -> np.ndarray:
        """Decode optimal 2-speaker state sequence over 50ms frames with gap-aware switch penalties."""
        n_frames = len(obs_eff)
        if n_frames == 0:
            return np.zeros(0, dtype=np.int32)
        dp = np.zeros((n_frames, 2), dtype=np.float64)
        ptr = np.zeros((n_frames, 2), dtype=np.int32)
        dp[0, 0] = float(obs_eff[0])
        dp[0, 1] = -float(obs_eff[0])
        silence_run = 0
        for t in range(1, n_frames):
            silence_run = silence_run + 1 if not vad_speech[t - 1] else 0
            p_sw = p_pause if silence_run >= pause_frames else p_cont
            obs_t = float(obs_eff[t])
            for s in (0, 1):
                stay = dp[t - 1, s]
                switch = dp[t - 1, 1 - s] - p_sw
                if stay >= switch:
                    dp[t, s] = stay
                    ptr[t, s] = s
                else:
                    dp[t, s] = switch
                    ptr[t, s] = 1 - s
                dp[t, s] += obs_t if s == 0 else -obs_t

        states = np.zeros(n_frames, dtype=np.int32)
        states[-1] = 0 if dp[-1, 0] >= dp[-1, 1] else 1
        for t in range(n_frames - 2, -1, -1):
            states[t] = ptr[t + 1, states[t + 1]]
        return states

    @staticmethod
    def _cluster_centers(embeddings: list[np.ndarray], labels: list[int]) -> list[np.ndarray]:
        centers = []
        for k in (0, 1):
            members = [embeddings[i] for i, lb in enumerate(labels) if lb == k]
            if not members:
                centers.append(TwoSpeakerClusterer._normalize(embeddings[0]))
            else:
                c = np.mean(members, axis=0)
                centers.append(TwoSpeakerClusterer._normalize(c))
        return centers
