"""Compare two local torchvision ImageNet-1K V1 encoders on the same pair of views.

No weights are downloaded. The cosine is a view similarity diagnostic, not a
model quality score, downstream action metric, or grasp success probability.
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from robodatakit.vision_corpus import read_corpus
from robodatakit.vision_models import build_encoder


# Official torchvision ImageNet-1K V1 files. Compare the entire checksum, not just the URL prefix.
WEIGHTS = {
    "resnet18": ("f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec", 512),
    "vit_b_16": ("c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9", 768),
}


def verify_weights(name, path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHTS[name][0]:
        raise ValueError(
            f"{name}: expected the official ImageNet-1K V1 state dict with SHA256 {WEIGHTS[name][0]}"
        )
    return digest.hexdigest()


@torch.inference_mode()
def probe(corpus, resnet18, vit_b_16):
    images = corpus.val_images
    if len(images) < 8 or len(corpus.meta["cameras"]) != 2:
        raise ValueError("expected two cameras and at least eight validation frames")
    idx = np.linspace(0, len(images) - 1, 8).round().astype(int)
    selected = images[idx]
    rgb = torch.from_numpy(selected).flatten(0, 1).permute(0, 3, 1, 2).contiguous()
    results = []
    for name, path in (("resnet18", resnet18), ("vit_b_16", vit_b_16)):
        checksum = verify_weights(name, path)
        encoder = build_encoder(name, size=corpus.meta["size"], weights=path, rgb_skip=False).eval()
        values = encoder(rgb)
        if (
            values.shape != (len(rgb), WEIGHTS[name][1])
            or not torch.isfinite(values).all()
            or (values.norm(dim=1) == 0).any()
        ):
            raise ValueError(f"{name}: invalid embedding shape or zero/nonfinite vector")
        pairs = values.reshape(len(idx), 2, -1)
        cosine = torch.nn.functional.cosine_similarity(pairs[:, 0], pairs[:, 1], dim=-1)
        results.append(
            dict(
                name=name,
                weights="IMAGENET1K_V1",
                sha256=checksum,
                output_dim=values.shape[-1],
                output_shape=list(pairs.shape),
                cosine=cosine.tolist(),
                mean_cosine=cosine.double().mean().item(),
            )
        )
        del encoder
    return dict(
        corpus_digest=corpus.digest,
        split="validation",
        frame_indices=idx.tolist(),
        cameras=corpus.meta["cameras"],
        input_shape=list(selected.shape),
        encoder_input_shape=list(rgb.shape),
        backbone_input_shape=[len(rgb), 3, 224, 224],
        preprocessing="RGB uint8 letterbox -> bilinear resize 224x224 -> ImageNet normalization",
        interpretation="Same-time camera embedding cosine only. No policy training or task evaluation.",
        models=results,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--resnet18", type=Path, required=True)
    parser.add_argument("--vit-b-16", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        results = probe(read_corpus(args.corpus), args.resnet18, args.vit_b_16)
    except (OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
