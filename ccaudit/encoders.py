"""Registry of frozen pretrained encoders.

All encoders return one pooled feature vector per image. Heavy libraries (torch,
timm, open_clip, transformers) are imported only when an encoder needs them, so
only the selected model library is required.

Add an encoder in the YAML under `custom_encoders`, using the same fields, e.g.
    custom_encoders:
      swavderm: {lib: timm, id: resnet50, checkpoint: /path/to/swavderm.pth}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image

# Public weights only. Access terms can change; if one fails to download, remove
# it from the YAML 'encoders' list and the rest of the pipeline is unaffected.
ENCODERS: dict[str, dict[str, Any]] = {
    # --- general, supervised (ImageNet) ---
    "resnet50_in1k": {"lib": "timm", "id": "resnet50.a1_in1k"},
    "densenet121_in1k": {"lib": "timm", "id": "densenet121.tv_in1k"},
    "efficientnet_b0_in1k": {"lib": "timm", "id": "efficientnet_b0.ra_in1k"},
    "convnext_base_in22k": {"lib": "timm", "id": "convnext_base.fb_in22k_ft_in1k"},
    "vit_base_in21k": {"lib": "timm", "id": "vit_base_patch16_224.augreg2_in21k_ft_in1k"},
    # --- general, self-supervised ---
    "dino_vitb16": {"lib": "timm", "id": "vit_base_patch16_224.dino"},
    "mae_vitb16": {"lib": "timm", "id": "vit_base_patch16_224.mae"},
    "dinov2_vits14": {"lib": "timm", "id": "vit_small_patch14_dinov2.lvd142m", "kwargs": {"img_size": 224}},
    "dinov2_vitb14": {"lib": "timm", "id": "vit_base_patch14_dinov2.lvd142m", "kwargs": {"img_size": 224}},
    "dinov2_vitl14": {"lib": "timm", "id": "vit_large_patch14_dinov2.lvd142m", "kwargs": {"img_size": 224}},
    # --- general, vision-language ---
    "clip_vitb16_openai": {"lib": "open_clip", "arch": "ViT-B-16", "pretrained": "openai"},
    "clip_vitl14_openai": {"lib": "open_clip", "arch": "ViT-L-14", "pretrained": "openai"},
    "siglip_vitb16": {"lib": "open_clip", "arch": "ViT-B-16-SigLIP", "pretrained": "webli"},
    # --- biomedical ---
    "biomedclip": {"lib": "open_clip_hub",
                   "id": "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"},
    "rad_dino": {"lib": "hf", "id": "microsoft/rad-dino"},
    # --- supervised (ImageNet), new architectures ---
    "swin_base_in1k": {"lib": "timm", "id": "swin_base_patch4_window7_224.ms_in1k"},
    "deit_base_in1k": {"lib": "timm", "id": "deit_base_patch16_224.fb_in1k"},
    "coatnet0_in1k": {"lib": "timm", "id": "coatnet_0_rw_224.sw_in1k"},
    "maxvit_tiny_in1k": {"lib": "timm", "id": "maxvit_tiny_tf_224.in1k"},
    "caformer_s18_in1k": {"lib": "timm", "id": "caformer_s18.sail_in1k"},
    "mixer_b16_in21k": {"lib": "timm", "id": "mixer_b16_224.goog_in21k_ft_in1k"},
    # --- self-supervised ---
    "eva02_mim_vitb14": {"lib": "timm", "id": "eva02_base_patch14_224.mim_in22k"},
    "convnextv2_fcmae_base": {"lib": "timm", "id": "convnextv2_base.fcmae"},
    "ijepa_vith14": {"lib": "timm", "id": "vit_huge_patch14_gap_224.in1k_ijepa"},
    "mae_vitl16": {"lib": "timm", "id": "vit_large_patch16_224.mae"},
    "dinov2reg_vitb14": {"lib": "timm", "id": "vit_base_patch14_reg4_dinov2.lvd142m", "kwargs": {"img_size": 224}},
    # --- image-text ---
    "openclip_vitb16_laion2b": {"lib": "open_clip", "arch": "ViT-B-16", "pretrained": "laion2b_s34b_b88k"},
    "openclip_vitl14_laion2b": {"lib": "open_clip", "arch": "ViT-L-14", "pretrained": "laion2b_s32b_b82k"},
    "clip_convnext_base_laion2b": {"lib": "open_clip", "arch": "convnext_base_w", "pretrained": "laion2b_s13b_b82k"},
    "clip_rn50_openai": {"lib": "open_clip", "arch": "RN50", "pretrained": "openai"},
    "siglip2_vitb16": {"lib": "open_clip", "arch": "ViT-B-16-SigLIP2", "pretrained": "webli"},
    "siglip_so400m": {"lib": "open_clip", "arch": "ViT-SO400M-14-SigLIP", "pretrained": "webli"},
    "evaclip_vitb16": {"lib": "open_clip", "arch": "EVA02-B-16", "pretrained": "merged2b_s8b_b131k"},
}


# Store the frozen encoder and its preprocessing.
@dataclass
class LoadedEncoder:
    name: str
    kind: str                      # "torch" or "numpy"
    weights_id: str
    preprocess: Callable | None = None
    model: Any = None
    device: Any = None
    forward: Callable | None = None
    numpy_fn: Callable | None = None
    amp: bool = True
    meta: dict = field(default_factory=dict)

    # Run a frozen torch encoder on an image batch.
    def encode_tensors(self, batch) -> np.ndarray:
        import contextlib
        import torch
        batch = batch.to(self.device, non_blocking=True)
        use_amp = self.amp and self.device.type == "cuda"
        amp_ctx = (torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp
                   else contextlib.nullcontext())
        with torch.inference_mode(), amp_ctx:
            out = self.forward(self.model, batch)
        return pool_output(out).float().cpu().numpy()

    # Encode a batch of PIL images.
    def encode_pils(self, images: list[Image.Image]) -> np.ndarray:
        return np.stack([self.numpy_fn(im) for im in images]).astype(np.float32)


# Pool the encoder output into one vector per image.
def pool_output(out):
    """Turn any encoder output into [batch, dim]."""
    if isinstance(out, (list, tuple)):
        out = out[0]
    if hasattr(out, "pooler_output") and getattr(out, "pooler_output") is not None:
        out = out.pooler_output
    elif hasattr(out, "last_hidden_state"):
        out = out.last_hidden_state[:, 0]
    if out.ndim == 4:        # CNN feature map [B, C, H, W]
        out = out.mean(dim=(2, 3))
    elif out.ndim == 3:      # tokens [B, N, C]
        out = out.mean(dim=1)
    if out.ndim != 2:
        raise ValueError(f"Cannot pool encoder output of shape {tuple(out.shape)}")
    return out


# Return the frozen encoder registry.
def registry(cfg: dict | None = None) -> dict[str, dict[str, Any]]:
    reg = dict(ENCODERS)
    if cfg:
        reg.update(cfg.get("custom_encoders") or {})
    return reg


# Adapt Hugging Face preprocessing to the image loader.
class HFImagePreprocess:
    # Initialize the model or dataset and its required parameters.
    def __init__(self, processor):
        self.processor = processor

    # Apply the encoder-specific preprocessing.
    def __call__(self, img: Image.Image):
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]


# Run the Hugging Face encoder forward pass.
def _hf_forward(model, x):
    return model(pixel_values=x)


# Run the timm encoder forward pass.
def _timm_forward(model, x):
    return model(x)


# Run the CLIP image encoder forward pass.
def _clip_forward(model, x):
    return model.encode_image(x)


# ---------------------------------------------------------------- loading
def load_encoder(name: str, cfg: dict | None = None, device: str = "cpu", amp: bool = True) -> LoadedEncoder:
    spec = registry(cfg).get(name)
    if spec is None:
        raise KeyError(f"Unknown encoder '{name}'. Known: {sorted(registry(cfg))}")
    lib = spec["lib"]
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device {device} requested but CUDA is not available")
    dev = torch.device(device)

    if lib == "timm":
        import timm
        kwargs = dict(spec.get("kwargs") or {})
        if spec.get("checkpoint"):
            model = timm.create_model(spec["id"], pretrained=False, num_classes=0,
                                      checkpoint_path=spec["checkpoint"], **kwargs)
        else:
            model = timm.create_model(spec["id"], pretrained=True, num_classes=0, **kwargs)
        try:
            data_cfg = timm.data.resolve_model_data_config(model)
        except AttributeError:  # older timm
            data_cfg = timm.data.resolve_data_config({}, model=model)
        if "img_size" in kwargs:
            data_cfg["input_size"] = (3, int(kwargs["img_size"]), int(kwargs["img_size"]))
        preprocess = timm.data.create_transform(**data_cfg, is_training=False)
        wid, fwd = f"timm:{spec['id']}:{spec.get('checkpoint', 'pretrained')}", _timm_forward
    elif lib == "open_clip":
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(spec["arch"], pretrained=spec["pretrained"])
        wid, fwd = f"open_clip:{spec['arch']}:{spec['pretrained']}", _clip_forward
    elif lib == "open_clip_hub":
        import open_clip
        model, preprocess = open_clip.create_model_from_pretrained(spec["id"])
        wid, fwd = f"open_clip:{spec['id']}", _clip_forward
    elif lib == "hf":
        from transformers import AutoImageProcessor, AutoModel
        preprocess = HFImagePreprocess(AutoImageProcessor.from_pretrained(spec["id"]))
        model = AutoModel.from_pretrained(spec["id"])
        wid, fwd = f"hf:{spec['id']}", _hf_forward
    else:
        raise ValueError(f"Unknown encoder library '{lib}' for {name}")

    model = model.to(dev).eval()
    return LoadedEncoder(name, "torch", wid, preprocess=preprocess, model=model, device=dev,
                         forward=fwd, amp=amp)
