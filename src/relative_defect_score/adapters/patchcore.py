"""Thin adapter around amazon-research/patchcore-inspection's native PatchCore.

The upstream package supplies the backbone, embeddings, coreset sampler, FAISS
retrieval, and bilinear-plus-Gaussian segmentor. Both branches use one fitted
model and one retrieval result per test batch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from relative_defect_score.scoring import relative_defect_score


class _Images(Dataset):
    def __init__(self, paths):
        self.paths = [Path(path) for path in paths]
        self.transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return {"image": self.transform(image.convert("RGB"))}


def fit_patchcore(train_good, device, batch_size, seed):
    """Fit the paper's PatchCore configuration on the selected normal fold."""
    try:
        import patchcore.backbones as backbones
        import patchcore.common as common
        import patchcore.patchcore as patchcore_model
        import patchcore.sampler as sampler
    except ImportError as exc:
        raise ImportError("Install the pinned upstream PatchCore source; see README.md") from exc

    if not train_good:
        raise ValueError("empty normal training fold")
    torch.manual_seed(seed)
    backbone = backbones.load("wideresnet50")
    backbone.name, backbone.seed = "wideresnet50", seed
    model = patchcore_model.PatchCore(device)
    model.load(
        backbone=backbone, layers_to_extract_from=["layer2", "layer3"],
        device=device, input_shape=(3, 256, 256),
        pretrain_embed_dimension=1024, target_embed_dimension=1024,
        patchsize=3, patchstride=1, anomaly_score_num_nn=1,
        featuresampler=sampler.ApproximateGreedyCoresetSampler(0.1, device),
        nn_method=common.FaissNN(False, 4),
    )
    loader = DataLoader(_Images(train_good), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    model.fit(loader)
    return model


def paired_maps(model, test_images, device, batch_size):
    """Yield (baseline, proposed) pixel maps from shared native patch scores."""
    loader = DataLoader(_Images(test_images), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    model.forward_modules.eval()
    for batch in loader:
        images = batch["image"].to(device)
        with torch.inference_mode():
            features, shapes = model._embed(images, provide_patch_shapes=True)
            scores = model.anomaly_scorer.predict([np.asarray(features)])[0]
            grid = tuple(map(int, shapes[0]))
            if grid != (32, 32):
                raise ValueError(f"unexpected PatchCore native grid: {grid}")
            raw = torch.from_numpy(np.asarray(scores).reshape(len(images), *grid)).to(device)
            proposed = relative_defect_score(raw)
        native = model.anomaly_segmentor.convert_to_segmentation
        baseline_maps = np.stack(native(raw.detach().cpu().numpy()))
        proposed_maps = np.stack(native(proposed.detach().cpu().numpy()))
        yield baseline_maps, proposed_maps
