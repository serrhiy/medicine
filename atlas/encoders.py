"""Image (and optionally text) encoders behind one interface.

Every encoder returns L2-normalised float32 embeddings.  Models are downloaded once from the
Hugging Face hub (cached in ~/.cache/huggingface) and then work offline.
Only non-gated models are registered; gated ones (UNI, CONCH, Virchow, Prov-GigaPath ...) need an
HF token and accepting their terms - see reports/models.md.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

log = logging.getLogger("atlas.encoders")

_THREADS = int(os.environ.get("ATLAS_TORCH_THREADS", "0")) or max(1, min(8, (os.cpu_count() or 4)))
torch.set_num_threads(_THREADS)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class EncoderInfo:
    name: str
    hub_id: str
    family: str  # "general" | "histo" | "medical-clip" | "histo-clip"
    license: str
    params_m: float
    trained_on: str
    has_text: bool


class Encoder:
    info: EncoderInfo
    batch_size = 32

    def __init__(self, info: EncoderInfo, model: torch.nn.Module, preprocess: Callable[[Image.Image], torch.Tensor]):
        self.info = info
        self.model = model.eval()
        self.preprocess = preprocess

    @property
    def name(self) -> str:
        return self.info.name

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @torch.inference_mode()
    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images[i : i + self.batch_size]])
            feats = self._forward(batch).float()
            out.append(torch.nn.functional.normalize(feats, dim=-1).numpy())
        if not out:
            return np.zeros((0, self.dim), np.float32)
        return np.concatenate(out).astype(np.float32)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError(f"{self.name} has no text tower")

    @property
    def dim(self) -> int:
        return int(self.embed_images([Image.new("RGB", (64, 64))]).shape[1])


class OpenClipEncoder(Encoder):
    def __init__(self, info, model, preprocess, tokenizer):
        super().__init__(info, model, preprocess)
        self.tokenizer = tokenizer

    def _forward(self, x):
        return self.model.encode_image(x)

    @torch.inference_mode()
    def embed_texts(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            tok = self.tokenizer(list(texts[i : i + 64]))
            out.append(torch.nn.functional.normalize(self.model.encode_text(tok).float(), dim=-1).numpy())
        return np.concatenate(out).astype(np.float32)


class HFClipEncoder(Encoder):
    def __init__(self, info, model, preprocess, tokenizer):
        super().__init__(info, model, preprocess)
        self.tokenizer = tokenizer

    def _forward(self, x):
        out = self.model.get_image_features(pixel_values=x)
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    @torch.inference_mode()
    def embed_texts(self, texts):
        tok = self.tokenizer(list(texts), padding=True, truncation=True, max_length=77, return_tensors="pt")
        out = self.model.get_text_features(**tok)
        out = out if isinstance(out, torch.Tensor) else out.pooler_output
        return torch.nn.functional.normalize(out.float(), dim=-1).numpy().astype(np.float32)


class HFViTEncoder(Encoder):
    """transformers ViT backbones (Phikon): CLS token of the last hidden state."""

    def _forward(self, x):
        return self.model(pixel_values=x).last_hidden_state[:, 0, :]


class TimmClsMeanEncoder(Encoder):
    """timm ViT: concatenation of CLS token and mean patch token (better for retrieval than CLS alone)."""

    def _forward(self, x):
        tokens = self.model.forward_features(x)
        npt = getattr(self.model, "num_prefix_tokens", 1)
        cls = tokens[:, 0]
        mean = tokens[:, npt:].mean(dim=1)
        return torch.cat([torch.nn.functional.normalize(cls, dim=-1), torch.nn.functional.normalize(mean, dim=-1)], -1)


def _tv_preprocess(size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD, resize: int | None = None):
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize(resize or size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


# ----------------------------------------------------------------------------- registry
def _timm(info: EncoderInfo, model_name: str, size: int = 224, cls=TimmClsMeanEncoder, mean=IMAGENET_MEAN, std=IMAGENET_STD, **kw):
    import timm

    model = timm.create_model(model_name, pretrained=True, num_classes=0, **kw)
    return cls(info, model, _tv_preprocess(size, mean, std))


def _open_clip(info: EncoderInfo, arch: str, pretrained: str | None = None):
    import open_clip

    if pretrained is None:
        model, _, preprocess = open_clip.create_model_and_transforms(arch)
        tokenizer = open_clip.get_tokenizer(arch)
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(arch)
    return OpenClipEncoder(info, model, preprocess, tokenizer)


def _hf_clip(info: EncoderInfo, hub_id: str):
    from transformers import AutoTokenizer, CLIPModel

    model = CLIPModel.from_pretrained(hub_id)
    tok = AutoTokenizer.from_pretrained(hub_id)
    return HFClipEncoder(info, model, _tv_preprocess(224, CLIP_MEAN, CLIP_STD), tok)


def _hf_vit(info: EncoderInfo, hub_id: str):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(hub_id)
    return HFViTEncoder(info, model, _tv_preprocess(224))


REGISTRY: dict[str, tuple[EncoderInfo, Callable[[EncoderInfo], Encoder]]] = {}


def _reg(info: EncoderInfo, factory: Callable[[EncoderInfo], Encoder]) -> None:
    REGISTRY[info.name] = (info, factory)


_reg(
    EncoderInfo("dinov2_s", "timm/vit_small_patch14_dinov2.lvd142m", "general", "Apache-2.0", 22,
                "LVD-142M curated web images, self-supervised (DINOv2)", False),
    lambda i: _timm(i, "vit_small_patch14_dinov2.lvd142m", img_size=224),
)
_reg(
    EncoderInfo("dinov2_b", "timm/vit_base_patch14_dinov2.lvd142m", "general", "Apache-2.0", 86,
                "LVD-142M curated web images, self-supervised (DINOv2)", False),
    lambda i: _timm(i, "vit_base_patch14_dinov2.lvd142m", img_size=224),
)
_reg(
    EncoderInfo("clip_b32", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "general", "MIT", 88,
                "LAION-2B image-text pairs (OpenCLIP)", True),
    lambda i: _open_clip(i, "ViT-B-32", "laion2b_s34b_b79k"),
)
_reg(
    EncoderInfo("siglip2_b16", "timm/ViT-B-16-SigLIP2", "general", "Apache-2.0", 86,
                "WebLI image-text pairs (SigLIP 2)", True),
    lambda i: _open_clip(i, "hf-hub:timm/ViT-B-16-SigLIP2"),
)
_reg(
    EncoderInfo("biomedclip", "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "medical-clip", "MIT", 86,
                "PMC-15M figure-caption pairs from PubMed Central (all biomedical imaging)", True),
    lambda i: _open_clip(i, "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
)
_reg(
    EncoderInfo("quilt_b32", "wisdomik/QuiltNet-B-32", "histo-clip", "MIT", 88,
                "Quilt-1M histopathology image-text pairs (YouTube lectures, PubMed, Twitter)", True),
    lambda i: _open_clip(i, "hf-hub:wisdomik/QuiltNet-B-32"),
)
_reg(
    EncoderInfo("plip", "vinid/plip", "histo-clip", "research-only (see model card)", 88,
                "OpenPath: 208k pathology image-text pairs from medical Twitter", True),
    lambda i: _hf_clip(i, "vinid/plip"),
)
_reg(
    EncoderInfo("phikon", "owkin/phikon", "histo", "Owkin non-commercial (other)", 86,
                "iBOT on 43M TCGA H&E tiles (40M pan-cancer)", False),
    lambda i: _hf_vit(i, "owkin/phikon"),
)
_reg(
    EncoderInfo("phikon_v2", "owkin/phikon-v2", "histo", "Owkin non-commercial (other)", 303,
                "DINOv2 on 456M tiles from 58k public WSIs (PANCAN-XL)", False),
    lambda i: _hf_vit(i, "owkin/phikon-v2"),
)
_reg(
    EncoderInfo("kaiko_s16", "1aurent/vit_small_patch16_224.kaiko_ai_towards_large_pathology_fms", "histo",
                "kaiko.ai (other, research)", 22, "DINO on TCGA tiles (kaiko.ai 'Towards large-scale training of pathology FMs')", False),
    lambda i: _timm(i, "hf-hub:1aurent/vit_small_patch16_224.kaiko_ai_towards_large_pathology_fms",
                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
)
_reg(
    EncoderInfo("lunit_s8", "1aurent/vit_small_patch8_224.lunit_dino", "histo", "Lunit non-commercial (other)", 22,
                "DINO on 33k WSIs / 19M tiles (Lunit 'Benchmarking SSL on pathology')", False),
    lambda i: _timm(i, "hf-hub:1aurent/vit_small_patch8_224.lunit_dino",
                    mean=(0.70322989, 0.53606487, 0.66096631), std=(0.21716536, 0.26081574, 0.20723464)),
)

GATED = {
    "UNI / UNI2-h": ("MahmoodLab/UNI, MahmoodLab/UNI2-h", "CC-BY-NC-ND-4.0", "gated (auto)"),
    "CONCH / CONCH v1.5": ("MahmoodLab/CONCH, MahmoodLab/conchv1_5", "CC-BY-NC-ND-4.0", "gated (auto)"),
    "Virchow / Virchow2": ("paige-ai/Virchow, paige-ai/Virchow2", "Apache-2.0 / CC-BY-NC-ND-4.0", "gated (auto)"),
    "Prov-GigaPath / -Flash": ("prov-gigapath/prov-gigapath(-flash)", "Apache-2.0", "gated (auto)"),
    "H-optimus-0/1, H0-mini": ("bioptimus/*", "Apache-2.0 / CC-BY-NC-ND-4.0", "gated (auto/manual)"),
    "Hibou-B/L": ("histai/hibou-b, histai/hibou-L", "Apache-2.0", "gated (auto)"),
}


class EnsembleEncoder(Encoder):
    """Concatenation of L2-normalised embeddings of several encoders, each scaled by sqrt(w/sum w).

    The cosine similarity of two such vectors equals the weighted mean of the member cosines, so the
    rest of the pipeline (kNN, calibration, cache) works unchanged.  Name: ``a+b`` or ``a*2+b``.
    """

    def __init__(self, name: str, members: list[tuple[Encoder, float]]):
        total = sum(w for _, w in members)
        self.members = [(e, float(np.sqrt(w / total))) for e, w in members]
        self.info = EncoderInfo(
            name, " + ".join(e.info.hub_id for e, _ in members), "ensemble",
            " + ".join(e.info.license for e, _ in members), sum(e.info.params_m for e, _ in members),
            "; ".join(e.info.trained_on for e, _ in members), False,
        )

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return np.concatenate([e.embed_images(images) * s for e, s in self.members], axis=1).astype(np.float32)


def parse_ensemble(name: str) -> list[tuple[str, float]]:
    out = []
    for part in name.split("+"):
        base, _, w = part.partition("*")
        out.append((base.strip(), float(w) if w else 1.0))
    return out


def available() -> list[str]:
    return list(REGISTRY)


_CACHE: dict[str, Encoder] = {}


class _HubOffline:
    """Force huggingface_hub/transformers to use only the local cache (no network round-trips)."""

    def __enter__(self):
        import huggingface_hub.constants as hc

        self._old = (os.environ.get("HF_HUB_OFFLINE"), hc.HF_HUB_OFFLINE)
        os.environ["HF_HUB_OFFLINE"] = "1"
        hc.HF_HUB_OFFLINE = True
        return self

    def __exit__(self, *exc):
        import huggingface_hub.constants as hc

        env, const = self._old
        if env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = env
        hc.HF_HUB_OFFLINE = const
        return False


def load(name: str) -> Encoder:
    """Load an encoder: from the local cache first (works offline), downloading only if missing."""
    if name not in _CACHE and "+" in name:
        _CACHE[name] = EnsembleEncoder(name, [(load(n), w) for n, w in parse_ensemble(name)])
    if name not in _CACHE:
        if name not in REGISTRY:
            raise KeyError(f"unknown encoder {name!r}; available: {', '.join(REGISTRY)}")
        info, factory = REGISTRY[name]
        t = time.perf_counter()
        try:
            with _HubOffline():
                enc = factory(info)
        except Exception as exc:
            log.info("%s not in the local cache (%s) - downloading", name, type(exc).__name__)
            enc = factory(info)
        _CACHE[name] = enc
        log.info("loaded encoder %s in %.1fs", name, time.perf_counter() - t)
    return _CACHE[name]
