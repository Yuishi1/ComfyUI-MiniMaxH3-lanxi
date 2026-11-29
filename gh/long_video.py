"""Long-video multi-segment continuation for the unified MiniMax H3 node.

The integrated node owns the segment table (UI) and emits a lightweight
``MINIMAX_H3_SEGMENTS`` plan.  ``MiniMaxH3LongVideoRunnerGH`` walks the selected
range, rebuilds that segment's conditioning with the previous segment's tail as
its first frame, applies the segment's LoRAs, samples with the dual clock,
decodes, trims the overlap and concatenates the result.

Only ``MODEL`` is patched per segment; CLIP stays untouched (the UI only exposes
a model strength for each LoRA slot), so prompts keep encoding with the base
text encoder.
"""

from __future__ import annotations

import json
import math
import os
import time

import folder_paths
import nodes as comfy_nodes
import torch
import torch.nn.functional as F
from comfy_api.latest import io

import comfy.nested_tensor
import comfy.utils

from .audio_ops import decode_av_latent
from .conditioning import build_conditioning
from .latent_cache import (
    CACHE_TYPE,
    cleanup_snapshots,
    next_snapshot_path,
    resolve_snapshot_path,
)
from .sampling import (
    DEFAULT_SAMPLER_NAME,
    DEFAULT_SCHEDULER_NAME,
    SAMPLER_OPTIONS,
    SCHEDULER_OPTIONS,
    setup_dual_clock_sampling_gh,
)
from ..refmod.nodes import load_visual_mods

MAX_SEGMENTS = 8
MAX_IMAGES = 6
MAX_VIDEOS = 2
MAX_AUDIOS = 3
MAX_MODS = 8
MAX_LORAS = 4
MIN_DURATION = 2
MAX_DURATION = 30
DEFAULT_DURATION = 5
MIN_OVERLAP = 0
MAX_OVERLAP = 20
DEFAULT_OVERLAP = 20
# Latent continuation (the 'latent_continue' toggle): carry the previous
# segment's last 7 latent tokens (22 pixel frames on H3's 17n+5 grid) as
# the next segment's first tokens, held at sigma 0 via noise_mask=0.
CARRY_TOKENS = 7
CARRY_FRAMES = 22
CARRY_AUDIO_STEPS = 36
SEGMENT_TYPE = "LANXI_H3_SEGMENTS"


def _clamp_int(value, default, low, high):
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = int(default)
    return max(int(low), min(int(high), number))


def _clamp_float(value, default, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)
    if not math.isfinite(number):
        number = float(default)
    return max(float(low), min(float(high), number))


def _media():
    """Resolve shared media helpers lazily (``nodes.py`` imports this module)."""
    from . import nodes as gh_nodes
    return gh_nodes


def _clean_name(value) -> str:
    return str(value or "").strip().replace("\\", "/")


def _segment_duration(raw):
    """Accept fractional seconds or an explicit duration_frames value."""
    raw = raw if isinstance(raw, dict) else {}
    frames = raw.get("duration_frames")
    if frames is not None:
        frames = _clamp_int(frames, DEFAULT_DURATION * 24, MIN_DURATION * 24, MAX_DURATION * 24)
        return frames / 24.0
    return _clamp_float(
        raw.get("duration", DEFAULT_DURATION),
        DEFAULT_DURATION, MIN_DURATION, MAX_DURATION,
    )


def _normalize_segment(raw, index):
    raw = raw if isinstance(raw, dict) else {}
    images = []
    for item in raw.get("images") or []:
        name = _clean_name(item)
        if name and name not in images and len(images) < MAX_IMAGES:
            images.append(name)
    videos = []
    for item in raw.get("videos") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        if name and len(videos) < MAX_VIDEOS:
            videos.append({"name": name, "muted": bool(item.get("muted"))})
    audios = []
    for item in raw.get("audios") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        if not name or len(audios) >= MAX_AUDIOS:
            continue
        try:
            start = max(0.0, float(item.get("trimStart", 0) or 0))
        except (TypeError, ValueError):
            start = 0.0
        try:
            raw_end = item.get("trimEnd")
            end = float(raw_end) if raw_end is not None else None
        except (TypeError, ValueError):
            end = None
        audios.append({
            "name": name,
            "trimStart": start,
            "trimEnd": end if end is not None and end > start else None,
        })
    mods = []
    for item in raw.get("mods") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        if not name or name in ("(none)", "None"):
            continue
        strength = _clamp_float(item.get("strength", 1.0), 1.0, 0.05, 1.0)
        count = _clamp_int(item.get("count", item.get("visuals", 1)), 1, 1, 256)
        if len(mods) < MAX_MODS:
            mods.append({"name": name, "strength": strength, "count": count})
    loras = []
    for item in raw.get("loras") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        if not name or name in ("(none)", "None"):
            continue
        strength = _clamp_float(item.get("strength_model", item.get("strength", 1.0)), 1.0, -10.0, 10.0)
        if len(loras) < MAX_LORAS:
            loras.append({"name": name, "strength_model": strength})
    return {
        "index": index,
        "duration": _segment_duration(raw),
        "prompt": str(raw.get("prompt") or ""),
        "first_frame": _clean_name(raw.get("first_frame")),
        "last_frame": _clean_name(raw.get("last_frame")),
        "images": images,
        "videos": videos,
        "audios": audios,
        "mods": mods,
        "loras": loras,
    }


def parse_segments(segments_json) -> dict:
    """Validate the panel's segment config into a plain plan dictionary."""
    data = segments_json
    if isinstance(data, str):
        try:
            data = json.loads(data) if data.strip() else {}
        except (TypeError, ValueError):
            data = {}
    if not isinstance(data, dict):
        data = {}
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raw_segments = [{}]
    segments = [
        _normalize_segment(raw, index)
        for index, raw in enumerate(raw_segments[:MAX_SEGMENTS])
    ]
    count = len(segments)
    raw_range = data.get("range") if isinstance(data.get("range"), dict) else {}
    start = _clamp_int(raw_range.get("start", 1), 1, 1, count)
    end = _clamp_int(raw_range.get("end", count), count, 1, count)
    if start > end:
        start, end = end, start
    overlap = _clamp_int(data.get("overlap_frames", DEFAULT_OVERLAP), DEFAULT_OVERLAP, MIN_OVERLAP, MAX_OVERLAP)
    return {
        "version": 1,
        "segments": segments,
        "count": count,
        "range": {"start": start, "end": end},
        "overlap_frames": overlap,
        "latent_continue": bool(data.get("latent_continue", True)),
    }


def _segment_source_size(segment):
    """Best-effort aspect source for the adaptive canvas."""
    loader = _media()._load_image_file
    if segment.get("first_frame"):
        image = loader(segment["first_frame"])
        if image is not None:
            return int(image.shape[2]), int(image.shape[1])
    for name in segment.get("images") or []:
        image = loader(name)
        if image is not None:
            return int(image.shape[2]), int(image.shape[1])
    return None, None


def _video_soundtrack(frames, soundtrack, muted, duration_seconds):
    if soundtrack is None or muted:
        return None
    from .core import align_frame_count_down
    reference_duration = align_frame_count_down(int(frames.shape[0])) / 24.0
    return _media()._trim_audio_to_duration(soundtrack, min(duration_seconds, reference_duration))


def build_segment_bundle(plan, index, first_frame_override=None, clip=None, length_override=None):
    """Build one segment's conditioning bundle (also used for the ``>`` preview)."""
    segments = plan["segments"]
    segment = segments[index]
    width, height = int(plan["width"]), int(plan["height"])
    length = int(
        length_override
        or segment.get("length")
        or _media().calculate_length(segment["duration"])
    )
    effective_duration = length / 24.0
    loader = _media()
    if clip is None:
        clip = plan.get("clip") or _load_clip(plan)

    if first_frame_override is not None:
        first = first_frame_override[:1]
    else:
        first = loader._load_image_file(segment.get("first_frame") or "")
    last = loader._load_image_file(segment.get("last_frame") or "")

    refs = {}
    for image_index, name in enumerate(segment.get("images") or [], 1):
        image = loader._load_image_file(name)
        if image is not None:
            refs[f"ref_image_{image_index}"] = image

    ref_videos = {}
    video_audio = {}
    for video_index, item in enumerate(segment.get("videos") or [], 1):
        frames, soundtrack = loader._load_video_frames(item["name"], length)
        if frames is None:
            continue
        ref_videos[f"ref_video_{video_index}"] = frames
        audio = _video_soundtrack(frames, soundtrack, bool(item.get("muted")), effective_duration)
        if audio is not None:
            video_audio[f"ref_video_audio_{video_index}"] = audio

    audios = {}
    for audio_index, item in enumerate(segment.get("audios") or [], 1):
        audio = loader._load_audio_file(item["name"])
        selection = None
        if item.get("trimEnd") is not None:
            selection = (float(item.get("trimStart") or 0.0), float(item["trimEnd"]))
        audio = loader._apply_audio_selection(audio, selection)
        audio = loader._trim_audio_to_duration(audio, effective_duration)
        if audio is not None:
            audios[f"ref_audio_{audio_index}"] = audio

    mods = load_visual_mods(segment.get("mods") or [])
    ordered_drive = list(video_audio.values()) + list(audios.values())
    drive_audio = ordered_drive[0] if ordered_drive else None
    # The panel's global Audio reference mode controls every segment: the
    # speaker only decides whether that reference video contributes Audio 1.
    audio_mode = str(plan.get("audio_mode") or "lock_source")
    if audio_mode not in {"lock_source", "reference_only", "native"}:
        audio_mode = "lock_source"
    if drive_audio is None:
        audio_mode = "native"
    add_source_as_reference = audio_mode != "native"
    final_audio = loader._trim_audio_to_duration(drive_audio, effective_duration)

    result = build_conditioning(
        clip, plan["video_vae"], plan["audio_vae"],
        segment.get("prompt") or "", width, height, length,
        "auto", audio_mode, 0.0, add_source_as_reference,
        False, plan.get("ref_image_size") or "match",
        drive_audio, final_audio,
        first, last, refs, ref_videos, video_audio, audios,
        ref_mods=mods,
    )
    bundle = {
        "positive": result[0], "av_latent": result[1], "mux_audio": result[2],
        "conditioned_prompt": result[3], "media_map_json": result[4], "report": result[5],
        "video_vae": plan["video_vae"], "audio_vae": plan["audio_vae"],
        "width": width, "height": height, "length": length,
        "duration_seconds": segment["duration"], "resolved_mode": "all_reference",
        "is_original_audio": audio_mode == "lock_source",
        "refmods": mods, "segment_index": index + 1, "prompt": segment.get("prompt") or "",
    }
    report = bundle.get("report") or ""
    bundle["report"] = f"segment={index + 1}\n{report}".strip()
    return bundle


def build_multi_plan(*, aspect, megapixels, segments_json, clip_name, video_vae_name,
                     audio_vae_name, audio_mode, audio_denoise_strength,
                     strict_prompt_tags, ref_image_size):
    """Load shared models, compute the global canvas and build the start preview."""
    config = parse_segments(segments_json)
    clip = comfy_nodes.CLIPLoader().load_clip(clip_name, "minimax")[0]
    video_vae = comfy_nodes.VAELoader().load_vae(video_vae_name)[0]
    audio_vae = comfy_nodes.VAELoader().load_vae(audio_vae_name)[0]

    source_width, source_height = _segment_source_size(config["segments"][0])
    width, height = _media().calculate_canvas(aspect, megapixels, source_width, source_height)
    for segment in config["segments"]:
        segment["length"] = _media().calculate_length(segment["duration"])

    plan = {
        **config,
        "width": width,
        "height": height,
        "clip_name": clip_name,
        "video_vae_name": video_vae_name,
        "audio_vae_name": audio_vae_name,
        "aspect": aspect,
        "megapixels": megapixels,
        "audio_mode": audio_mode,
        "audio_denoise_strength": audio_denoise_strength,
        "strict_prompt_tags": strict_prompt_tags,
        "ref_image_size": ref_image_size,
        "clip": clip,
        "video_vae": video_vae,
        "audio_vae": audio_vae,
        "preview": None,
    }
    start_index = config["range"]["start"] - 1
    preview = build_segment_bundle(plan, start_index, clip=clip)
    plan["preview"] = {"index": start_index, "bundle": preview}
    return preview, preview["refmods"], plan


def _load_clip(plan):
    clip = comfy_nodes.CLIPLoader().load_clip(plan["clip_name"], "minimax")[0]
    plan["clip"] = clip
    return clip


def _release_clip(plan, clip):
    from .nodes import _release_text_encoder
    _release_text_encoder(clip)
    plan["clip"] = None


def _lora_cache():
    return {}


def _apply_model_loras(model, loras, cache):
    if not loras:
        return model
    import comfy.sd
    import comfy.utils

    patched = model.clone()
    for entry in loras:
        name = entry.get("name")
        path = folder_paths.get_full_path("loras", name)
        if not path or not os.path.isfile(path):
            try:
                searched = ", ".join(str(item) for item in folder_paths.get_folder_paths("loras"))
            except Exception:
                searched = "ComfyUI/models/loras"
            raise ValueError(
                f"LoRA '{name}' not found. Searched loras folders: {searched}. "
                "Refresh the LoRA list in the long-video panel after adding files."
            )
        key = os.path.normcase(os.path.abspath(path))
        weights = cache.get(key)
        if weights is None:
            weights = comfy.utils.load_torch_file(path)
            cache[key] = weights
        patched, _clip = comfy.sd.load_lora_for_models(
            patched, None, weights, float(entry.get("strength_model", 1.0)), 0.0
        )
    return patched


def _make_guider(model, positive, cfg):
    cfg = float(cfg)
    if abs(cfg - 1.0) < 1e-6:
        # H3 is distilled and normally runs without CFG; Guider_Basic also
        # avoids evaluating the negative branch for every step.
        #
        # Current ComfyUI exposes the guiders in comfy_extras as V3 nodes
        # (io.ComfyNode subclasses): instantiating them with a model raises
        # "_ComfyNodeBaseInternal.__init__() takes 1 positional argument".
        # Use the runtime class Guider_Basic from the same module instead;
        # the CFG path below uses comfy.samplers.CFGGuider.
        try:
            from comfy_extras.nodes_custom_sampler import Guider_Basic
            guider = Guider_Basic(model)
            guider.set_conds(positive)
            return guider
        except Exception:
            pass
    try:
        import comfy.samplers
        guider = comfy.samplers.CFGGuider(model)
    except Exception as exc:  # pragma: no cover - depends on ComfyUI version
        raise RuntimeError("This ComfyUI build has no CFGGuider; update ComfyUI to use long video.") from exc
    guider.set_conds(positive, positive)
    guider.set_cfg(cfg)
    return guider


def _randn_like(part, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    dtype = part.dtype if getattr(part.dtype, "is_floating_point", False) else torch.float32
    return torch.randn(
        part.size(), dtype=dtype, layout=part.layout, generator=generator, device="cpu"
    )


def _make_noise(samples, seed):
    if getattr(samples, "is_nested", False):
        from comfy.nested_tensor import NestedTensor
        parts = [
            _randn_like(part, int(seed) + index * 104729)
            for index, part in enumerate(samples.unbind())
        ]
        return NestedTensor(parts)
    return _randn_like(samples, int(seed))


def _save_tail_latent(samples, path, width, height):
    if not getattr(samples, "is_nested", False):
        return
    video, audio = samples.unbind()
    tokens = min(CARRY_TOKENS, int(video.shape[2]))
    audio_steps = min(CARRY_AUDIO_STEPS, int(audio.shape[-1]))
    if tokens <= 0:
        return
    payload = {
        "video": video[..., -tokens:, :, :].detach().cpu(),
        "audio": audio[..., -audio_steps:].detach().cpu() if audio_steps > 0 else audio[..., :0].detach().cpu(),
        "width": int(width),
        "height": int(height),
    }
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(payload, path)


def _load_tail_latent(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        video = payload["video"]
        audio = payload["audio"]
        if video.numel() == 0:
            return None
        return comfy.nested_tensor.NestedTensor((video, audio))
    except Exception:
        return None


def _resize_video_tail(tail, height, width):
    if tuple(tail.shape[-2:]) == (int(height), int(width)):
        return tail
    return F.interpolate(
        tail.float(), size=(int(tail.shape[2]), int(height), int(width)),
        mode="trilinear", align_corners=False,
    ).to(dtype=tail.dtype)


def _carry_latent(previous_samples, av_latent, context_noise=0.0):
    """Place the previous segment's latent tail at the start of the next one.

    The carried video tokens use ``context_noise`` as their denoise mask: 0
    keeps them exactly, while 0.1-0.3 lets the sampler re-noise and clean the
    carried face without breaking motion.  Audio stays at 0 so speech stays
    continuous.  ``CARRY_TOKENS=7`` and ``CARRY_FRAMES=22`` are the same point
    on H3's 5n+2 latent / 17n+5 pixel grids, so the duplicated pixel span can
    be trimmed 1:1 after decoding.
    """
    if not getattr(previous_samples, "is_nested", False):
        return av_latent
    samples = av_latent.get("samples")
    if not getattr(samples, "is_nested", False):
        return av_latent
    previous_video, previous_audio = previous_samples.unbind()
    video, audio = samples.unbind()
    tokens = min(CARRY_TOKENS, int(previous_video.shape[2]), int(video.shape[2]))
    audio_steps = min(CARRY_AUDIO_STEPS, int(previous_audio.shape[-1]), int(audio.shape[-1]))
    if tokens <= 0:
        return av_latent
    video[..., :tokens, :, :] = _resize_video_tail(
        previous_video[..., -tokens:, :, :], video.shape[-2], video.shape[-1]
    ).to(video)
    if audio_steps > 0:
        audio[..., :audio_steps] = previous_audio[..., -audio_steps:].to(audio)

    existing = av_latent.get("noise_mask")
    if getattr(existing, "is_nested", False):
        video_mask, audio_mask = existing.unbind()
        # H3's own masks are channel-shaped, but the generic sampler's
        # denoise_mask is a single-channel mask.  Keeping 24 channels here
        # made prepare_mask/KSamplerX0Inpaint reinterpret the mask and the
        # carried rows were effectively not held, which is why the seams
        # still jumped.  Collapse to [B, 1, T, H, W] / [B, 1, 2, T].
        if video_mask.shape[1] != 1:
            video_mask = video_mask.amax(dim=1, keepdim=True)
        if audio_mask.shape[1] != 1:
            audio_mask = audio_mask.amax(dim=1, keepdim=True)
        video_mask = video_mask.clone()
        audio_mask = audio_mask.clone()
    else:
        video_mask = torch.ones(
            (video.shape[0], 1, video.shape[2], video.shape[3], video.shape[4]),
            device=video.device, dtype=torch.float32,
        )
        audio_mask = torch.ones(
            (audio.shape[0], 1, audio.shape[2], audio.shape[3]),
            device=audio.device, dtype=torch.float32,
        )
    video_mask[..., :tokens, :, :] = max(0.0, min(1.0, float(context_noise)))
    if audio_steps > 0:
        audio_mask[..., :audio_steps] = 0.0
    out = dict(av_latent)
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return out


def _sample_bundle(model, bundle, *, steps, shift_video, shift_audio,
                   sampler_name, scheduler, seed, cfg, progress=None,
                   sigmas_override=None):
    av_latent = bundle["av_latent"]
    patched_model, sampler, sigmas = setup_dual_clock_sampling_gh(
        model, av_latent, steps, shift_video, shift_audio, sampler_name, scheduler
    )
    if sigmas_override is not None:
        sigmas = sigmas_override
    guider = _make_guider(patched_model, bundle["positive"], cfg)
    samples = av_latent["samples"]
    noise = _make_noise(samples, seed)
    disable_pbar = not getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True)
    previewer = None
    try:
        import latent_preview
        previewer = latent_preview.get_previewer(
            patched_model.load_device, patched_model.model.latent_format
        )
    except Exception:
        previewer = None
    progress_callback = None
    if progress is not None:
        def progress_callback(step, x0, x, total):
            preview_bytes = None
            if previewer is not None:
                try:
                    latent = x0.tensors[0] if getattr(x0, "is_nested", False) else x0
                    preview_bytes = previewer.decode_latent_to_preview_image("JPEG", latent)
                except Exception:
                    preview_bytes = None
            progress.update_absolute(progress.current + 1, progress.total, preview_bytes)
    sampled = guider.sample(
        noise, samples, sampler, sigmas,
        denoise_mask=av_latent.get("noise_mask"),
        seed=int(seed), disable_pbar=disable_pbar,
        callback=progress_callback,
    )
    out = dict(av_latent)
    out["samples"] = sampled
    return out


_SELFLIFT_SAMPLER_CLASS = None


def _upscaler_options():
    try:
        from .latent_upscaler_core import scan_models
        names = [str(name) for name in scan_models() if name]
    except Exception:
        names = []
    return ["auto"] + names


def _resolve_upscaler_model(name):
    from .latent_upscaler_core import scan_models
    names = [str(item) for item in scan_models() if item]
    if not names:
        raise RuntimeError(
            "No latent upscaler found in models/latent_upscale_models."
        )
    requested = str(name or "auto")
    if requested in names:
        return requested
    return names[0]


def _load_selflift_sampler():
    global _SELFLIFT_SAMPLER_CLASS
    if _SELFLIFT_SAMPLER_CLASS is not None:
        return _SELFLIFT_SAMPLER_CLASS
    import importlib
    import sys
    import types

    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "comfyui-SelfLift")
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise RuntimeError("SelfLift mode requires the comfyui-SelfLift custom node.")
    package_name = "lanxi_selflift_runtime"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [root]
        sys.modules[package_name] = package
    module = importlib.import_module(f"{package_name}.nodes")
    _SELFLIFT_SAMPLER_CLASS = module.SelfLiftH3Sampler
    return _SELFLIFT_SAMPLER_CLASS


def _target_av_latent(av_latent, scale):
    scale = float(scale)
    if scale <= 1.0001:
        return av_latent
    video, audio = av_latent["samples"].unbind()
    t, h, w = int(video.shape[2]), int(video.shape[3]), int(video.shape[4])
    nh = max(2, int(round(h * scale / 2.0)) * 2)
    nw = max(2, int(round(w * scale / 2.0)) * 2)
    if (nh, nw) == (h, w):
        return av_latent
    up_video = F.interpolate(
        video.float(), size=(t, nh, nw), mode="trilinear", align_corners=False
    ).to(dtype=video.dtype)
    result = dict(av_latent)
    result["samples"] = comfy.nested_tensor.NestedTensor((up_video, audio))
    masks = av_latent.get("noise_mask")
    if getattr(masks, "is_nested", False):
        mask_parts = tuple(masks.unbind())
        if len(mask_parts) == 2:
            video_mask, audio_mask = mask_parts
            if isinstance(video_mask, torch.Tensor) and video_mask.ndim == 5:
                up_mask = F.interpolate(
                    video_mask.float(), size=(t, nh, nw), mode="trilinear", align_corners=False
                ).to(dtype=video_mask.dtype)
                result["noise_mask"] = comfy.nested_tensor.NestedTensor((up_mask, audio_mask))
    return result


def _selflift_sample(model, bundle, plan, *, steps, shift_video, shift_audio,
                     scheduler, seed, cfg, scale, transition_step,
                     sigmas_override=None, upscaler_model="auto"):
    resolved_upscaler = _resolve_upscaler_model(upscaler_model)
    target = _target_av_latent(bundle["av_latent"], scale)
    mask = target.get("noise_mask")
    if getattr(mask, "is_nested", False):
        mask_parts = tuple(mask.unbind())
        mask = mask_parts[0] if mask_parts else None
    if isinstance(mask, torch.Tensor):
        # H3 latents carry channel-shaped masks; SelfLift accepts only a
        # single-channel video mask. Collapse [B, C, T, H, W] / [B, C, H, W].
        if mask.ndim in (4, 5) and mask.shape[1] != 1:
            mask = mask.amax(dim=1, keepdim=True)
        if mask.ndim == 3:
            mask = mask[:, None]
        target["noise_mask"] = mask
    else:
        target.pop("noise_mask", None)
    patched_model, sampler, sigmas = setup_dual_clock_sampling_gh(
        model, target, steps, shift_video, shift_audio, "euler", scheduler
    )
    if sigmas_override is not None:
        sigmas = sigmas_override
    sampler_cls = _load_selflift_sampler()
    result = sampler_cls().sample(
        model=patched_model,
        positive=bundle["positive"],
        negative=bundle["positive"],
        vae=plan["video_vae"],
        latent_image=target,
        sampler=sampler,
        sigmas=sigmas,
        seed=int(seed),
        cfg=float(cfg),
        transition_step=int(transition_step),
        lowres_scale=0.5,
        rho=0.0,
        w_min=0.5,
        w_max=1.0,
        upscaler_model=resolved_upscaler,
        highres_tiling=False,
        upscaler_unload=True,
    )
    out = dict(target)
    out["samples"] = result[0]["samples"]
    return out


def _audio_samples(audio, seconds):
    sample_rate = int(audio.get("sample_rate") or 0)
    return max(0, int(round(float(seconds) * sample_rate))) if sample_rate else 0


def _concat_audio(clips):
    if not clips:
        return None
    sample_rate = int(clips[0].get("sample_rate") or 0)
    waveforms = []
    for clip in clips:
        waveform = clip.get("waveform")
        if waveform is None:
            continue
        if sample_rate and int(clip.get("sample_rate") or sample_rate) != sample_rate:
            waveform = torchaudio_resample(waveform, int(clip["sample_rate"]), sample_rate)
        waveforms.append(waveform)
    if not waveforms:
        return None
    return {"waveform": torch.cat(waveforms, dim=-1), "sample_rate": sample_rate}


def torchaudio_resample(waveform, source_rate, target_rate):
    try:
        import torchaudio
        return torchaudio.functional.resample(waveform, source_rate, target_rate)
    except Exception:
        # Linear fallback keeps the loop alive on installs without torchaudio.
        ratio = target_rate / float(source_rate)
        length = max(1, int(round(waveform.shape[-1] * ratio)))
        indices = torch.linspace(0, waveform.shape[-1] - 1, length).round().long()
        return waveform[..., indices]


def _preview_ui(frames):
    if frames is None or int(frames.shape[0]) <= 0:
        return None
    folder = os.path.join(folder_paths.get_temp_directory(), "lanxi_preview")
    os.makedirs(folder, exist_ok=True)
    stamp = int(time.time() * 1000)
    try:
        import numpy as np
        from PIL import Image

        count = int(frames.shape[0])
        # Keep the preview to a manageable animated WebP while still covering
        # the whole run (step through very long clips).
        stride = max(1, (count + 159) // 160)
        images = []
        for index in range(0, count, stride):
            array = (frames[index].detach().cpu().float().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            image = Image.fromarray(array).convert("RGB")
            image.thumbnail((512, 512), Image.LANCZOS)
            images.append(image)
        if images:
            name = f"lanxi_preview_{stamp}.webp"
            duration = max(20, int(round(1000.0 * stride / 24.0)))
            images[0].save(
                os.path.join(folder, name),
                format="WEBP", save_all=True, append_images=images[1:],
                duration=duration, loop=0, quality=72, method=4,
            )
            return {"images": [{"filename": name, "subfolder": "lanxi_preview", "type": "temp"}]}
    except Exception:
        pass
    try:
        import numpy as np
        from PIL import Image

        count = int(frames.shape[0])
        picks = sorted({0, count // 3, (2 * count) // 3, count - 1})
        while len(picks) < 4:
            picks.append(picks[-1])
        thumbs = []
        for index in picks[:4]:
            array = (frames[index].detach().cpu().float().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            image = Image.fromarray(array).convert("RGB")
            image.thumbnail((384, 384), Image.LANCZOS)
            thumbs.append(image)
        cell_w = max(image.width for image in thumbs)
        cell_h = max(image.height for image in thumbs)
        sheet = Image.new("RGB", (cell_w * 2, cell_h * 2), (16, 24, 32))
        for slot, image in enumerate(thumbs):
            x = (slot % 2) * cell_w + (cell_w - image.width) // 2
            y = (slot // 2) * cell_h + (cell_h - image.height) // 2
            sheet.paste(image, (x, y))
        name = f"lanxi_preview_{stamp}.png"
        sheet.save(os.path.join(folder, name))
        return {"images": [{"filename": name, "subfolder": "lanxi_preview", "type": "temp"}]}
    except Exception:
        return None


def _upscale_output_latent(samples, scale, model_name="auto"):
    from .latent_upscaler import GoohaiMinimaxH3LatentUpscaler

    resolved = _resolve_upscaler_model(model_name)
    return GoohaiMinimaxH3LatentUpscaler.execute(
        av_latent=samples,
        model_name=resolved,
        mode={"mode": "scale by multiplier", "scale": float(scale)},
        align=32,
        force_unload=True,
        device="cuda",
        precision="fp16",
    ).result[0]


def run_long_video(model, segments, *, steps, shift_video, shift_audio,
                   sampler_name, scheduler, seed, seed_policy, cfg,
                   release_clip, free_between_segments, context_noise=0.0,
                   selflift=False, selflift_scale=1.5, selflift_transition_step=6,
                   latent_upscale=False, latent_upscale_scale=2.0,
                   upscaler_model="auto",
                   latent_cache=None, sigmas=None):
    plan = segments
    if not isinstance(plan, dict) or not plan.get("segments"):
        raise ValueError("Connect the integrated node's 'segments' output to the long video sampler.")
    start = int(plan["range"]["start"]) - 1
    end = int(plan["range"]["end"]) - 1
    selflift_active = bool(selflift)
    if selflift_active:
        for index in range(start, end + 1):
            segment = plan["segments"][index]
            if segment.get("first_frame") or segment.get("last_frame"):
                selflift_active = False
                break
    latent_continue = bool(plan.get("latent_continue", True))
    lora_cache = _lora_cache()
    clip = plan.get("clip")
    frames_out = []
    audio_out = []
    reports = []
    infos = []
    cursor = 0
    preview = plan.get("preview") or {}
    if selflift_active:
        reports.append(
            f"SelfLift: ON ({float(selflift_scale):.2f}x target, "
            f"transition {int(selflift_transition_step)}, lowres 0.5, Euler)"
        )
    elif selflift:
        reports.append("SelfLift: OFF (first/last keyframes present; SelfLift only runs without keyframes)")
    if latent_upscale:
        if selflift_active:
            reports.append("Latent upscale: OFF (SelfLift already outputs at target resolution)")
        else:
            reports.append(f"Latent upscale: ON ({float(latent_upscale_scale):.2f}x, output only; carry stays low-res)")
    progress = None
    if getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True):
        progress = comfy.utils.ProgressBar(max(1, int(steps)) * max(1, end - start + 1))
    previous_samples = None
    cache_cfg = latent_cache if isinstance(latent_cache, dict) else {}
    cache_enabled = bool(cache_cfg.get("enabled"))
    cache_value = str(cache_cfg.get("path") or "")
    try:
        cache_version = int(cache_cfg.get("version") or 0)
    except (TypeError, ValueError):
        cache_version = 0
    cache_load_path = resolve_snapshot_path(cache_value, cache_version) if cache_enabled else ""
    cache_save_path = next_snapshot_path(cache_value) if cache_enabled else ""
    if cache_enabled:
        loaded = _load_tail_latent(cache_load_path)
        if loaded is not None:
            previous_samples = loaded
            suffix = f" (version {cache_version})" if cache_version else ""
            reports.append(f"Latent cache: loaded tail from {cache_load_path}{suffix}")
        else:
            reports.append(
                f"Latent cache: no snapshot for version {cache_version} at "
                f"{cache_value or 'default location'}; starting fresh"
            )

    for index in range(start, end + 1):
        segment = plan["segments"][index]
        carried = bool(latent_continue and previous_samples is not None)
        length_override = None
        if carried:
            # The carried 22 frames are generated and then trimmed.  To make
            # the surviving new content match the nominal duration, generate
            # a 17-frame multiple of new content plus the 22-frame carry.
            nominal_frames = max(5, int(round(float(segment["duration"]) * 24)))
            content_frames = max(17, int(round(nominal_frames / 17.0)) * 17)
            length_override = content_frames + CARRY_FRAMES
        if preview.get("index") == index and preview.get("bundle") is not None and not carried:
            bundle = preview["bundle"]
        else:
            if clip is None:
                clip = _load_clip(plan)
            # No automatic previous-tail keyframe: continuation is carried in
            # latent space below, not as a first-frame conditioning image.
            bundle = build_segment_bundle(
                plan, index, first_frame_override=None, clip=clip,
                length_override=length_override,
            )

        if release_clip and clip is not None:
            _release_clip(plan, clip)
            clip = None

        if selflift_active:
            bundle = dict(bundle)
            bundle["av_latent"] = _target_av_latent(bundle["av_latent"], selflift_scale)

        if carried:
            bundle = dict(bundle)
            bundle["av_latent"] = _carry_latent(
                previous_samples, bundle["av_latent"], context_noise=float(context_noise)
            )

        seg_seed = int(seed) if seed_policy == "fixed" else int(seed) + (index - start)
        seg_model = _apply_model_loras(model, segment.get("loras") or [], lora_cache)
        if selflift_active:
            samples = _selflift_sample(
                seg_model, bundle, plan,
                steps=int(steps), shift_video=float(shift_video), shift_audio=float(shift_audio),
                scheduler=scheduler, seed=seg_seed, cfg=float(cfg),
                scale=1.0, transition_step=int(selflift_transition_step),
                sigmas_override=sigmas, upscaler_model=upscaler_model,
            )
        else:
            samples = _sample_bundle(
                seg_model, bundle,
                steps=int(steps), shift_video=float(shift_video), shift_audio=float(shift_audio),
                sampler_name=sampler_name, scheduler=scheduler, seed=seg_seed, cfg=float(cfg),
                progress=progress, sigmas_override=sigmas,
            )
        if cache_enabled:
            try:
                _save_tail_latent(
                    samples["samples"], cache_save_path,
                    int(plan["width"]), int(plan["height"]),
                )
            except Exception as exc:
                reports.append(f"Latent cache save error for segment {index + 1}: {exc}")
        if latent_continue:
            # ``samples`` is the segment's output dict; carry its nested latent
            # tensor into the next segment.
            previous_samples = samples["samples"]
        decode_samples = samples
        if latent_upscale and not selflift_active and float(latent_upscale_scale) > 1.001:
            try:
                decode_samples = _upscale_output_latent(samples, latent_upscale_scale, upscaler_model)
            except Exception as exc:
                reports.append(f"Latent upscale error for segment {index + 1}: {exc}")
                decode_samples = samples
        frames, audio, _video_latent, _audio_latent = decode_av_latent(
            decode_samples, plan["video_vae"], plan["audio_vae"]
        )
        del samples, decode_samples, seg_model
        frames = frames.detach().to("cpu")
        if audio is not None and audio.get("waveform") is not None:
            audio = dict(audio)
            audio["waveform"] = audio["waveform"].detach().to("cpu")

        if carried:
            if int(frames.shape[0]) > CARRY_FRAMES:
                frames = frames[CARRY_FRAMES:]
            trim_samples = _audio_samples(audio, CARRY_FRAMES / 24.0)
            if trim_samples and audio.get("waveform") is not None:
                audio = dict(audio)
                audio["waveform"] = audio["waveform"][..., trim_samples:]

        infos.append({
            "segment": index + 1,
            "seed": seg_seed,
            "start_frame": cursor,
            "frames": int(frames.shape[0]),
            "carried_frames": CARRY_FRAMES if carried else 0,
            "latent_continue": bool(latent_continue),
            "latent_upscale": bool(latent_upscale and not selflift_active),
            "duration_seconds": int(frames.shape[0]) / 24.0,
        })
        frames_out.append(frames)
        if audio is not None:
            audio_out.append(audio)
        cursor += int(frames.shape[0])
        reports.append(
            f"[segment {index + 1}] seed={seg_seed} frames={int(frames.shape[0])} "
            f"carried={CARRY_FRAMES if carried else 0} loras={len(segment.get('loras') or [])}"
        )

        if free_between_segments:
            try:
                import comfy.model_management as model_management
                model_management.soft_empty_cache()
            except Exception:
                pass

    if cache_enabled and cache_save_path:
        try:
            removed = cleanup_snapshots(cache_value, protect=cache_load_path)
            reports.append(f"Latent cache: saved snapshot {os.path.basename(cache_save_path)}")
            if removed:
                reports.append(f"Latent cache: pruned {removed} old snapshot(s)")
        except Exception as exc:
            reports.append(f"Latent cache cleanup error: {exc}")

    if not frames_out:
        raise RuntimeError("Long video sampler produced no frames.")
    all_frames = torch.cat(frames_out, dim=0)
    all_audio = _concat_audio(audio_out)
    last_frame = all_frames[-1:]
    segment_info = json.dumps(
        {
            "range": {"start": start + 1, "end": end + 1},
            "latent_continue": latent_continue,
            "context_noise": float(context_noise),
            "width": int(plan["width"]),
            "height": int(plan["height"]),
            "total_frames": int(all_frames.shape[0]),
            "segments": infos,
        },
        ensure_ascii=False,
        indent=2,
    )
    return all_frames, all_audio, last_frame, "\n".join(reports), segment_info


class MiniMaxH3LongVideoRunnerGH(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LanxiH3LongVideo",
            display_name="MiniMax-H3 长视频分段采样（lanxi）",
            category="Goohai/MiniMax H3 Integration",
            description=(
                "Runs the integrated node's 1-8 segment plan: per-segment LoRA, "
                "previous-tail continuation, dual-clock sampling, decode and concatenation."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Custom(SEGMENT_TYPE).Input("segments", display_name="segments"),
                io.Int.Input("steps", default=4, min=1, max=1000),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01, advanced=True),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01, advanced=True),
                io.Combo.Input("sampler_name", options=SAMPLER_OPTIONS, default=DEFAULT_SAMPLER_NAME, optional=True),
                io.Combo.Input("scheduler", options=SCHEDULER_OPTIONS, default=DEFAULT_SCHEDULER_NAME, optional=True),
                io.Sigmas.Input("sigmas", optional=True),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.Combo.Input("seed_policy", options=["increment", "fixed"], default="increment"),
                io.Float.Input(
                    "context_noise", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "Noise applied to the carried context frames at each seam. "
                        "0 keeps the previous tail exactly; 0.1-0.3 lets the sampler "
                        "clean the carried face instead of compounding texture. "
                        "Audio remains held for speech continuity."
                    ),
                ),
                io.Boolean.Input(
                    "selflift", default=False,
                    tooltip="Use SelfLift progressive sampling (low-res prefix + high-res finish) instead of plain single-pass sampling. Requires comfyui-SelfLift and an H3 latent upscaler.",
                ),
                io.Float.Input("selflift_scale", default=1.5, min=1.0, max=2.0, step=0.05),
                io.Int.Input("selflift_transition_step", default=6, min=1, max=50),
                io.Boolean.Input(
                    "latent_upscale", default=False,
                    tooltip="Upscale a copy of each segment's latent only for decoding. Carried tails and cache stay low-resolution, so continuation is unchanged.",
                ),
                io.Float.Input("latent_upscale_scale", default=2.0, min=1.0, max=4.0, step=0.05),
                io.Combo.Input("upscaler_model", options=_upscaler_options(), default="auto"),
                io.Custom(CACHE_TYPE).Input("latent_cache", optional=True),
                io.Float.Input("cfg", default=1.0, min=0.0, max=20.0, step=0.1, advanced=True),
                io.Boolean.Input(
                    "release_clip", default=True, advanced=True,
                    tooltip="Unload the H3 text encoder before each segment's sampling and reload it for the next conditioning. Disable only if VRAM allows keeping CLIP and the DiT together.",
                ),
                io.Boolean.Input("free_between_segments", default=True, advanced=True),
                io.Boolean.Input(
                    "release_after_run", default=True,
                    tooltip=(
                        "运行结束后卸载全部模型、清空显存并回收内存（与 AV Decode 节点的自动释放相同）。"
                        "关闭可让连续多次运行更快，但会一直占用显存。"
                    ),
                ),
            ],
            outputs=[
                io.Image.Output("frames", display_name="frames"),
                io.Audio.Output("audio", display_name="audio"),
                io.Image.Output("last_frame", display_name="last_frame"),
                io.String.Output("report", display_name="report"),
                io.String.Output("segment_info", display_name="segment_info"),
            ],
        )

    @classmethod
    def execute(cls, model, segments, steps, shift_video, shift_audio,
                sampler_name=DEFAULT_SAMPLER_NAME, scheduler=DEFAULT_SCHEDULER_NAME,
                sigmas=None,
                seed=0, seed_policy="increment", cfg=1.0, context_noise=0.0,
                selflift=False, selflift_scale=1.5, selflift_transition_step=6,
                latent_upscale=False, latent_upscale_scale=2.0,
                upscaler_model="auto",
                latent_cache=None,
                release_clip=True, free_between_segments=True, release_after_run=True):
        frames, audio, last_frame, report, segment_info = run_long_video(
            model, segments,
            steps=steps, shift_video=shift_video, shift_audio=shift_audio,
            sampler_name=sampler_name or DEFAULT_SAMPLER_NAME,
            scheduler=scheduler or DEFAULT_SCHEDULER_NAME,
            sigmas=sigmas,
            seed=seed, seed_policy=seed_policy, cfg=cfg,
            release_clip=release_clip, free_between_segments=free_between_segments,
            context_noise=context_noise,
            selflift=selflift, selflift_scale=selflift_scale,
            selflift_transition_step=selflift_transition_step,
            latent_upscale=latent_upscale, latent_upscale_scale=latent_upscale_scale,
            upscaler_model=upscaler_model,
            latent_cache=latent_cache,
        )
        if release_after_run:
            try:
                # Imported at call time: gh/nodes.py imports this module at load
                # time, so a top-level import would create a cycle.
                from .nodes import _schedule_background_model_cleanup
                _schedule_background_model_cleanup()
                report = f"{report}\nMemory: scheduled post-run model and VRAM release"
            except Exception as exc:
                report = f"{report}\nMemory: post-run release scheduling failed: {exc}"
        return io.NodeOutput(
            frames, audio, last_frame, report, segment_info,
            ui=_preview_ui(frames),
        )

