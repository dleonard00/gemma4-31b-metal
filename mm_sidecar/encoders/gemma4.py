"""Gemma 4 vision (+ optional audio) encoder (`gemma4`, `gemma4_unified`).

Covers:
  - gemma-4-31b-it-8bit (vision_tower.* BF16 + embed_vision.embedding_projection 8-bit MLX affine)
  - Future Gemma 4 models with audio_tower + embed_audio

C++ Engine Integration Notes (CRITICAL for gemma4-31b-metal):
  1. `embeds_post_scale == true` (MM_FLAG_EMBEDS_POST_SCALE):
     Gemma 4 scales text embeddings by `embed_scale = sqrt(hidden_size)` (~73.32 for H=5376)
     BEFORE scattering multimodal embeddings! Vision/audio embeddings from the sidecar
     are ALREADY in post-scale space — scatter `mm_embeds_bf16[i]` into `hidden[mm_positions[i]]`
     AFTER multiplying text `embed_tokens[input_ids]` by `embed_scale`!
  2. Bidirectional vision attention (`bidir_spans` + `mm_token_types`):
     `gemma-4-31b-it-8bit` sets `use_bidirectional_attention = "vision"`. During prefill,
     tokens within each contiguous `[start, end)` span in `bidir_spans` attend to each other
     bidirectionally (OR'd on top of the causal / sliding-window causal mask)!
  3. Standard 1D RoPE (no M-RoPE).
  4. `gemma-4-31b-it-8bit` has `hidden_size_per_layer_input = 0` (no PLE). For 2B/4B Gemma4
     variants with PLE, mask PLE tokens to 0 wherever `mm_token_types[t] != 0`.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np

from mlx_vlm.models.gemma4.audio import AudioEncoder
from mlx_vlm.models.gemma4.config import (
    AudioConfig,
    ModelConfig,
    TextConfig,
    VisionConfig,
)
from mlx_vlm.models.gemma4.gemma4 import MultimodalEmbedder
from mlx_vlm.models.gemma4.processing_gemma4 import Gemma4Processor
from mlx_vlm.models.gemma4.vision import VisionModel

from .base import (
    MM_TYPE_AUDIO,
    MM_TYPE_IMAGE,
    MM_TYPE_VIDEO,
    BaseMultimodalEncoder,
    EncodeResult,
    MediaSpec,
    ParsedRequestMeta,
    apply_selective_quantization,
    compute_bidir_spans,
    detect_in_thinking,
    load_audio_waveform,
    load_pil_image,
    load_selected_weights,
    load_video_frames,
    mlx_to_bf16_u16,
)

_MM_PREFIXES = (
    "vision_tower.",
    "embed_vision.",
    "audio_tower.",
    "embed_audio.",
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
)


class Gemma4Encoder(BaseMultimodalEncoder):
    """Vision (+ optional audio) persistent MLX encoder for Gemma 4."""

    family = "gemma4"
    modalities = ("image", "video")

    def __init__(self, model_dir: Path, config_dict: Dict[str, Any]):
        super().__init__(model_dir, config_dict)
        self.cfg = ModelConfig.from_dict(config_dict)
        if isinstance(self.cfg.text_config, dict):
            self.cfg.text_config = TextConfig.from_dict(self.cfg.text_config)
        if isinstance(self.cfg.vision_config, dict):
            self.cfg.vision_config = VisionConfig.from_dict(self.cfg.vision_config)
        if isinstance(self.cfg.audio_config, dict):
            self.cfg.audio_config = AudioConfig.from_dict(self.cfg.audio_config)
        self.hidden_size = int(self.cfg.text_config.hidden_size)
        self.use_bidir_vision = (
            getattr(self.cfg.text_config, "use_bidirectional_attention", None) == "vision"
        )
        self.has_audio = self.cfg.audio_config is not None
        if self.has_audio:
            self.modalities = ("image", "video", "audio")

        # 1. Load Gemma4Processor (pure numpy/PIL, zero torch)
        self.processor = Gemma4Processor.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer

        # 2. Instantiate ONLY vision_tower + embed_vision (+ optional audio_tower + embed_audio)
        self.vision_tower = VisionModel(self.cfg.vision_config)
        self.embed_vision = MultimodalEmbedder(
            embedding_dim=self.cfg.vision_config.hidden_size,
            text_hidden_size=self.cfg.text_config.hidden_size,
            eps=self.cfg.vision_config.rms_norm_eps,
        )
        if self.has_audio:
            self.audio_tower = AudioEncoder(self.cfg.audio_config)
            audio_out_dim = (
                self.cfg.audio_config.output_proj_dims or self.cfg.audio_config.hidden_size
            )
            self.embed_audio = MultimodalEmbedder(
                embedding_dim=audio_out_dim,
                text_hidden_size=self.cfg.text_config.hidden_size,
                eps=self.cfg.audio_config.rms_norm_eps,
            )
        else:
            self.audio_tower = None
            self.embed_audio = None

        # 3. Selective weight loading (NEVER touches language_model!)
        raw_weights = load_selected_weights(
            self.model_dir,
            lambda k: k.startswith(_MM_PREFIXES),
        )
        if not raw_weights:
            raise ValueError(f"No Gemma4 vision/audio weights found in {self.model_dir}")

        use_clipped = getattr(self.cfg.vision_config, "use_clipped_linears", False)
        vis_w: Dict[str, mx.array] = {}
        emb_vis_w: Dict[str, mx.array] = {}
        aud_w: Dict[str, mx.array] = {}
        emb_aud_w: Dict[str, mx.array] = {}

        for k, v in raw_weights.items():
            if any(s in k for s in ("input_max", "input_min", "output_max", "output_min")):
                if "vision_tower" in k and not use_clipped:
                    continue
            if "rotary_emb" in k:
                continue
            nk = k[len("model.") :] if k.startswith("model.") else k

            if nk.startswith("vision_tower."):
                vis_w[nk[len("vision_tower.") :]] = v
            elif nk.startswith("embed_vision."):
                emb_vis_w[nk[len("embed_vision.") :]] = v
            elif nk.startswith("audio_tower.") and self.has_audio:
                sub = nk[len("audio_tower.") :]
                if "subsample_conv_projection" in sub and "conv.weight" in sub and v.ndim == 4:
                    expected_in = (
                        1
                        if ".layer0." in sub
                        else self.cfg.audio_config.subsampling_conv_channels[0]
                    )
                    if v.shape[-1] != expected_in:
                        v = v.transpose(0, 2, 3, 1)
                if "depthwise_conv1d.weight" in sub and v.ndim == 3 and v.shape[-1] != 1:
                    v = v.transpose(0, 2, 1)
                aud_w[sub] = v
            elif nk.startswith("embed_audio.") and self.has_audio:
                emb_aud_w[nk[len("embed_audio.") :]] = v

        quant_cfg = config_dict.get("quantization") or config_dict.get("quantization_config")
        apply_selective_quantization(self.vision_tower, vis_w, quant_cfg, prefix="vision_tower.")
        apply_selective_quantization(self.embed_vision, emb_vis_w, quant_cfg, prefix="embed_vision.")

        self.vision_tower.load_weights(list(vis_w.items()), strict=True)
        self.embed_vision.load_weights(list(emb_vis_w.items()), strict=True)
        self.vision_tower.eval()
        self.embed_vision.eval()

        to_eval = [self.vision_tower.parameters(), self.embed_vision.parameters()]
        if self.has_audio and aud_w:
            apply_selective_quantization(self.audio_tower, aud_w, quant_cfg, prefix="audio_tower.")
            apply_selective_quantization(self.embed_audio, emb_aud_w, quant_cfg, prefix="embed_audio.")
            self.audio_tower.load_weights(list(aud_w.items()), strict=True)
            self.embed_audio.load_weights(list(emb_aud_w.items()), strict=True)
            self.audio_tower.eval()
            self.embed_audio.eval()
            to_eval.extend([self.audio_tower.parameters(), self.embed_audio.parameters()])

        mx.eval(*to_eval)

    def _render_prompt(
        self, messages: List[Dict[str, Any]], meta: ParsedRequestMeta
    ) -> tuple[str, bool]:
        kw: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": meta.add_generation_prompt,
        }
        if meta.tools is not None:
            kw["tools"] = meta.tools
        if meta.enable_thinking is not None:
            kw["enable_thinking"] = meta.enable_thinking
        try:
            prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        except TypeError:
            kw.pop("enable_thinking", None)
            prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        return prompt_str, detect_in_thinking(prompt_str)

    def _encode_vision_batched(self, pixel_values, pos_ids) -> mx.array:
        """Encode Gemma4 image/video patches 1 item (or 1 frame) at a time for minimal peak RSS.

        100% mathematically identical to batched VisionModel.__call__ since each image/frame
        attends only within itself.
        """
        if isinstance(pixel_values, list):
            pos_list = pos_ids if isinstance(pos_ids, list) else [None] * len(pixel_values)
            parts: List[mx.array] = []
            for pv, pi in zip(pixel_values, pos_list):
                parts.append(self._encode_vision_batched(pv, pi))
            return mx.concatenate(parts, axis=0)

        pv_mx = pixel_values if isinstance(pixel_values, mx.array) else mx.array(pixel_values)
        pi_mx = (
            None
            if pos_ids is None
            else (pos_ids if isinstance(pos_ids, mx.array) else mx.array(pos_ids))
        )
        # Gemma4Processor returns a list of unbatched [C, H, W] arrays when images have different sizes
        if pi_mx is None and pv_mx.ndim == 3:
            pv_mx = pv_mx[None]
        # Single unbatched patch sequence [L, D] with pos_ids [L, 2]
        if pi_mx is not None and pv_mx.ndim == 2:
            pv_mx = pv_mx[None]
            if pi_mx.ndim == 2:
                pi_mx = pi_mx[None]
        # Flatten video [B, F, L, D] -> [B*F, L, D] so we can iterate 1 frame at a time
        if pv_mx.ndim == 4 and pi_mx is not None:
            bsz, frames, seq_len, patch_dim = pv_mx.shape
            pv_mx = pv_mx.reshape(bsz * frames, seq_len, patch_dim)
            pi_mx = pi_mx.reshape(bsz * frames, seq_len, 2)

        if pv_mx.ndim >= 3 and pv_mx.shape[0] > 1:
            parts = []
            for idx in range(int(pv_mx.shape[0])):
                pv_i = pv_mx[idx : idx + 1]
                pi_i = pi_mx[idx : idx + 1] if pi_mx is not None else None
                vis_i = self.vision_tower(pv_i, pi_i)
                emb_i = self.embed_vision(vis_i)
                if emb_i.ndim == 3:
                    emb_i = emb_i.reshape(-1, emb_i.shape[-1])
                mx.eval(emb_i)
                parts.append(emb_i)
            mx.clear_cache()
            return mx.concatenate(parts, axis=0)

        vis_out = self.vision_tower(pv_mx, pi_mx)
        emb = self.embed_vision(vis_out)
        if emb.ndim == 3:
            emb = emb.reshape(-1, emb.shape[-1])
        mx.eval(emb)
        return emb

    def encode(
        self,
        messages: List[Dict[str, Any]],
        images: List[MediaSpec],
        videos: List[MediaSpec],
        audios: List[MediaSpec],
        meta: ParsedRequestMeta,
    ) -> EncodeResult:
        if audios and not self.has_audio:
            raise ValueError(
                f"This Gemma 4 checkpoint ({self.model_dir.name}) has no audio_tower (audio_config is None)"
            )

        prompt_str, in_thinking = self._render_prompt(messages, meta)
        # Gemma4 pools each image to at most max_soft_tokens * pooling^2 * patch^2 pixels (~645K px)
        gemma_max_px = (
            int(self.cfg.vision_config.default_output_length)
            * (int(self.cfg.vision_config.pooling_kernel_size) ** 2)
            * (int(self.cfg.vision_config.patch_size) ** 2)
        )
        pil_images = (
            [load_pil_image(spec, draft_max_pixels=gemma_max_px) for spec in images]
            if images
            else None
        )

        vid_arrays = None
        vid_fps_list = None
        if videos:
            vid_fps = meta.video_fps or 2.0
            max_frames = meta.max_video_frames or int(os.environ.get("MM_MAX_VIDEO_FRAMES", "32"))
            vid_arrays = []
            vid_fps_list = []
            gemma_vid_px = (
                int(getattr(self.processor.video_processor, "max_soft_tokens", 70))
                * (int(self.cfg.vision_config.pooling_kernel_size) ** 2)
                * (int(self.cfg.vision_config.patch_size) ** 2)
            )
            for spec in videos:
                vdata = load_video_frames(
                    spec,
                    default_fps=vid_fps,
                    min_frames=4,
                    max_frames=max_frames,
                    max_frame_pixels=gemma_vid_px,
                )
                vid_arrays.append(vdata.to_numpy_tchw())
                eff_fps = (
                    len(vdata.frames) / max(vdata.total_num_frames / max(vdata.source_fps, 1e-6), 1e-6)
                    if vdata.total_num_frames > 0
                    else vid_fps
                )
                vid_fps_list.append(max(eff_fps, 1e-3))

        aud_arrays = None
        if audios:
            sr = (
                int(self.processor.feature_extractor.sampling_rate)
                if self.processor.feature_extractor is not None
                else 16000
            )
            aud_arrays = [(load_audio_waveform(spec, sample_rate=sr), sr) for spec in audios]

        # Gemma4 chat_template already emits <bos>, so add_special_tokens=False avoids double BOS
        proc_out = self.processor(
            images=pil_images,
            text=[prompt_str],
            videos=vid_arrays,
            audio=aud_arrays,
            fps=vid_fps_list,
            return_mm_token_type_ids=True,
            add_special_tokens=False,
        )
        # Immediately release raw PIL / video frame buffers before GPU vision forward
        if pil_images is not None:
            for im in pil_images:
                im.close()
            del pil_images
        if vid_arrays is not None:
            del vid_arrays
        gc.collect()

        input_ids_raw = np.asarray(proc_out["input_ids"])
        if input_ids_raw.ndim == 2:
            input_ids_arr = input_ids_raw[0].astype(np.int32)
        else:
            input_ids_arr = input_ids_raw.astype(np.int32)

        # Safety: if raw prompt lacked BOS, ensure BOS is present
        bos_id = self.tokenizer.bos_token_id
        prepended_bos = False
        if bos_id is not None and (len(input_ids_arr) == 0 or int(input_ids_arr[0]) != int(bos_id)):
            input_ids_arr = np.concatenate(
                [np.array([int(bos_id)], dtype=np.int32), input_ids_arr]
            )
            prepended_bos = True

        if "mm_token_type_ids" in proc_out:
            mm_types_raw = np.asarray(proc_out["mm_token_type_ids"])
            mm_token_types = (mm_types_raw[0] if mm_types_raw.ndim == 2 else mm_types_raw).astype(np.uint8)
            if prepended_bos:
                mm_token_types = np.concatenate([np.array([0], dtype=np.uint8), mm_token_types])
        else:
            mm_token_types = np.zeros(len(input_ids_arr), dtype=np.uint8)
            if self.cfg.image_token_id is not None:
                mm_token_types[input_ids_arr == self.cfg.image_token_id] = MM_TYPE_IMAGE
            if getattr(self.cfg, "video_token_id", None) is not None:
                mm_token_types[input_ids_arr == self.cfg.video_token_id] = MM_TYPE_VIDEO
            if getattr(self.cfg, "audio_token_id", None) is not None:
                mm_token_types[input_ids_arr == self.cfg.audio_token_id] = MM_TYPE_AUDIO

        pos_parts: List[np.ndarray] = []
        emb_parts: List[np.ndarray] = []

        # 1. Encode images
        pixel_values = proc_out.get("pixel_values")
        if pixel_values is not None:
            img_pos_ids = proc_out.get("image_position_ids")
            img_feats = self._encode_vision_batched(pixel_values, img_pos_ids)
            img_slots = np.where(input_ids_arr == int(self.cfg.image_token_id))[0].astype(np.int32)
            if img_feats.shape[0] != len(img_slots):
                raise ValueError(
                    f"Gemma4 image feature count ({img_feats.shape[0]}) != placeholder slots ({len(img_slots)})"
                )
            pos_parts.append(img_slots)
            emb_parts.append(mlx_to_bf16_u16(img_feats))

        # 2. Encode videos
        pv_videos = proc_out.get("pixel_values_videos")
        if pv_videos is not None:
            vid_pos_ids = proc_out.get("video_position_ids")
            vid_feats = self._encode_vision_batched(pv_videos, vid_pos_ids)
            vid_slots = np.where(input_ids_arr == int(self.cfg.video_token_id))[0].astype(np.int32)
            if vid_feats.shape[0] != len(vid_slots):
                raise ValueError(
                    f"Gemma4 video feature count ({vid_feats.shape[0]}) != placeholder slots ({len(vid_slots)})"
                )
            pos_parts.append(vid_slots)
            emb_parts.append(mlx_to_bf16_u16(vid_feats))

        # 3. Encode audio (if supported)
        audio_features = proc_out.get("input_features", proc_out.get("audio_features"))
        if audio_features is not None and self.audio_tower is not None and self.embed_audio is not None:
            af = mx.array(audio_features)
            in_mask = proc_out.get("input_features_mask")
            if in_mask is not None:
                amask = ~mx.array(in_mask).astype(mx.bool_)
            else:
                amask = mx.zeros(af.shape[:2], dtype=mx.bool_)
            enc, _ = self.audio_tower(af, amask)
            aud_feats = self.embed_audio(enc)
            if aud_feats.ndim == 3:
                aud_feats = aud_feats.reshape(-1, aud_feats.shape[-1])
            mx.eval(aud_feats)
            aud_slots = np.where(input_ids_arr == int(self.cfg.audio_token_id))[0].astype(np.int32)
            if aud_feats.shape[0] != len(aud_slots):
                raise ValueError(
                    f"Gemma4 audio feature count ({aud_feats.shape[0]}) != placeholder slots ({len(aud_slots)})"
                )
            pos_parts.append(aud_slots)
            emb_parts.append(mlx_to_bf16_u16(aud_feats))

        if pos_parts:
            all_pos = np.concatenate(pos_parts, axis=0)
            all_emb = np.concatenate(emb_parts, axis=0)
            order = np.argsort(all_pos, kind="stable")
            mm_positions = np.ascontiguousarray(all_pos[order], dtype=np.int32)
            mm_embeds_bf16 = np.ascontiguousarray(all_emb[order], dtype=np.uint16)
        else:
            mm_positions = np.zeros((0,), dtype=np.int32)
            mm_embeds_bf16 = np.zeros((0, self.hidden_size), dtype=np.uint16)

        bidir_spans = (
            compute_bidir_spans(mm_token_types, types=(MM_TYPE_IMAGE, MM_TYPE_VIDEO))
            if self.use_bidir_vision
            else None
        )

        return EncodeResult(
            input_ids=np.ascontiguousarray(input_ids_arr, dtype=np.int32),
            mm_positions=mm_positions,
            mm_embeds_bf16=mm_embeds_bf16,
            hidden_size=self.hidden_size,
            position_ids_3d=None,
            mrope_delta=0,
            mm_token_types=np.ascontiguousarray(mm_token_types, dtype=np.uint8),
            bidir_spans=bidir_spans,
            embeds_post_scale=True,  # CRITICAL: Gemma4 scatters AFTER embed_scale!
            in_thinking=in_thinking,
        )
