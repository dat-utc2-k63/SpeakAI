"""
End-to-end Pronunciation Assessment model.

Full pipeline:
  waveform -> WavLM -> TaskTransformer -> CTC align -> GAT graph -> multi-task heads
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavlm_encoder import WavLMEncoder
from .transformer_encoder import TaskTransformerEncoder
from .ctc_aligner import CTCAligner, PhonemeAlignment
from .phoneme_graph import PhonemeGraphNetwork
from .multitask_heads import MultiTaskHeads


class PronunciationAssessmentModel(nn.Module):
    """Full pronunciation assessment pipeline."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        wavlm_cfg = config.get("wavlm", {})
        trans_cfg = config.get("transformer", {})
        ctc_cfg = config.get("ctc_align", {})
        graph_cfg = config.get("phoneme_graph", {})
        mt_cfg = config.get("multitask", {})

        self.wavlm = WavLMEncoder(
            model_name=wavlm_cfg.get("model_name", "microsoft/wavlm-large"),
            freeze=wavlm_cfg.get("freeze", True),
            use_lora=wavlm_cfg.get("use_lora", False),
            lora_r=wavlm_cfg.get("lora_r", 8),
            lora_alpha=wavlm_cfg.get("lora_alpha", 16),
            lora_dropout=wavlm_cfg.get("lora_dropout", 0.05),
            lora_target_modules=wavlm_cfg.get("lora_target_modules"),
        )
        d = self.wavlm.output_dim

        self.task_transformer = TaskTransformerEncoder(
            input_dim=d,
            num_layers=trans_cfg.get("num_layers", 3),
            num_heads=trans_cfg.get("num_heads", 8),
            ff_dim=trans_cfg.get("ff_dim", 3072),
            dropout=trans_cfg.get("dropout", 0.1),
            max_seq_len=trans_cfg.get("max_seq_len", 2000),
        )

        self.ctc_aligner = CTCAligner(
            input_dim=d,
            use_pretrained_bundle=not ctc_cfg.get("use_wavlm_ctc_head", True),
        )

        # Canonical Phoneme Conditioning (canon_emb + 4 CTC cues, matching SpeechOcean762 checkpoint)
        self.use_canon_conditioning = bool(mt_cfg.get("use_canon_conditioning", True))
        if self.use_canon_conditioning:
            canon_emb_dim = int(mt_cfg.get("canon_emb_dim", 256))
            self.canon_emb = nn.Embedding(self.ctc_aligner.num_tokens, canon_emb_dim)
            self.node_fusion = nn.Sequential(
                nn.Linear(d + canon_emb_dim + 4, d),
                nn.LayerNorm(d),
                nn.GELU(),
            )
        else:
            self.canon_emb = None
            self.node_fusion = None

        graph_hidden = graph_cfg.get("hidden_dim", 256)
        self.phoneme_graph = PhonemeGraphNetwork(
            input_dim=d,
            hidden_dim=graph_hidden,
            num_layers=graph_cfg.get("num_gat_layers", 2),
            num_heads=graph_cfg.get("num_heads", 4),
            dropout=graph_cfg.get("dropout", 0.1),
            edge_sequential=graph_cfg.get("edge_types", {}).get("sequential", True),
            edge_same_word=graph_cfg.get("edge_types", {}).get("same_word", True),
            edge_same_syllable=graph_cfg.get("edge_types", {}).get("same_syllable", False),
        )

        self.multitask_heads = MultiTaskHeads(
            input_dim=graph_hidden,
            utterance_aspects=mt_cfg.get("utterance_aspects"),
            word_aspects=mt_cfg.get("word_aspects"),
            phoneme_aspects=mt_cfg.get("phoneme_aspects"),
            dropout=mt_cfg.get("dropout", 0.1),
        )

        self.sample_rate = config.get("train", {}).get("dataset", {}).get("sample_rate", 16000)

    def _frame_lengths_from_wave(self, wav_lengths: torch.Tensor) -> torch.Tensor:
        """Convert sample lengths to WavLM frame lengths using model conv math."""
        return self.wavlm.frame_lengths_from_samples(wav_lengths)

    def _condition_nodes(
        self,
        acoustic_nodes: torch.Tensor,
        ctc_log_probs_uttr: torch.Tensor,
        spans: List[PhonemeAlignment],
        phoneme_tokens: List[str],
    ) -> torch.Tensor:
        if not self.use_canon_conditioning or self.canon_emb is None or acoustic_nodes.shape[0] == 0:
            return acoustic_nodes
        n = acoustic_nodes.shape[0]
        device = acoustic_nodes.device
        target_ids = self.ctc_aligner.phonemes_to_ids(phoneme_tokens[:n]).to(device)
        canon_vecs = self.canon_emb(target_ids)

        t_u = ctc_log_probs_uttr.shape[0]
        probs = ctc_log_probs_uttr.detach().float().exp()
        cues = []
        for i in range(n):
            tid = int(target_ids[i].item())
            sp = spans[i] if i < len(spans) else None
            if sp is not None and t_u > 0:
                sf = max(0, min(t_u - 1, int(sp.start_frame)))
                ef = max(sf, min(t_u - 1, int(sp.end_frame)))
                seg = probs[sf : ef + 1]
                p_tgt = seg[:, tid].max() if tid < seg.shape[1] else probs.new_tensor(0.0)
                p_blk = seg[:, 0].mean()
                other = seg.clone()
                other[:, :3] = 0.0
                if tid < other.shape[1]:
                    other[:, tid] = 0.0
                p_oth = other.max()
                dur_norm = min(1.0, (ef - sf + 1) / 10.0)
                cues.append(torch.stack([p_tgt, p_blk, p_oth, p_tgt.new_tensor(dur_norm)]))
            else:
                cues.append(probs.new_zeros(4))
        cues_t = torch.stack(cues, dim=0).to(device=device, dtype=acoustic_nodes.dtype)
        fused = torch.cat([acoustic_nodes, canon_vecs.to(dtype=acoustic_nodes.dtype), cues_t], dim=-1)
        return self.node_fusion(fused)

    def forward(
        self,
        waveforms: torch.Tensor,
        wav_lengths: torch.Tensor,
        phoneme_tokens: List[List[str]],
        word_phone_ranges: List[List[tuple]],
        return_alignments: bool = False,
    ) -> Dict[str, Any]:
        """
        Forward pass for a batch.

        Args:
            waveforms: (B, samples) padded.
            wav_lengths: (B,) actual sample counts.
            phoneme_tokens: list of phoneme strings per utterance.
            word_phone_ranges: word -> phoneme index ranges.

        Returns:
            dict with per-utterance predictions, optional alignments, ctc_loss.
        """
        # Step 1: WavLM features
        frame_feats = self.wavlm(waveforms, wav_lengths=wav_lengths)  # (B, T, D)
        T = frame_feats.shape[1]
        frame_lengths = self._frame_lengths_from_wave(wav_lengths).clamp(min=1, max=T)

        # padding mask for transformer
        pad_mask = (torch.arange(T, device=waveforms.device).unsqueeze(0) >= frame_lengths.unsqueeze(1)).bool()

        # Step 2: task transformer
        frame_feats = self.task_transformer(frame_feats, src_key_padding_mask=pad_mask)

        # Step 3: CTC alignment -> phoneme node features (+ canonical conditioning)
        ctc_logits = self.ctc_aligner.ctc_proj(frame_feats).float()
        batch_log_probs = F.log_softmax(ctc_logits, dim=-1)

        align_results = self.ctc_aligner.batch_align(
            frame_feats, phoneme_tokens, frame_lengths, batch_log_probs=batch_log_probs
        )
        if self.use_canon_conditioning:
            node_features_list = []
            for b, (spans, acoustic_nodes) in enumerate(align_results):
                t_b = int(frame_lengths[b].item())
                cond_nodes = self._condition_nodes(
                    acoustic_nodes, batch_log_probs[b, :t_b], spans, phoneme_tokens[b]
                )
                node_features_list.append(cond_nodes)
        else:
            node_features_list = [nodes for _, nodes in align_results]
        alignments_list = [spans for spans, _ in align_results] if return_alignments else None

        # Step 4: graph attention
        graph_out = self.phoneme_graph.forward_batch(
            node_features_list, word_phone_ranges
        )

        # Step 5: multi-task heads
        predictions = self.multitask_heads.forward_batch(graph_out, word_phone_ranges)

        # auxiliary CTC loss
        ctc_loss = self.ctc_aligner.ctc_loss(
            frame_feats, phoneme_tokens, frame_lengths, batch_log_probs=batch_log_probs
        )

        out = {
            "predictions": predictions,
            "ctc_loss": ctc_loss,
            "graph_embeddings": graph_out,
        }
        if return_alignments:
            out["alignments"] = alignments_list
        return out

    @classmethod
    def from_config_path(cls, path: str) -> "PronunciationAssessmentModel":
        import yaml

        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return cls(config)
