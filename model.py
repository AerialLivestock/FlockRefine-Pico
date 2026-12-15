"""FlockRefine-Pico model, upstream construction, and tensor-only smoke test."""

import argparse
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from sheep_box_loss import SheepBoxCriterion


class RefinedLayer(nn.Module):
    """Add within-box detail to the query entering the final decoder layer."""

    def __init__(self, layer, detail_channels, hidden_dim):
        super().__init__()
        self.layer = layer
        self.projection = nn.Linear(9 * detail_channels, hidden_dim)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        points = torch.tensor([-1 / 3, 0.0, 1 / 3])
        y, x = torch.meshgrid(points, points, indexing="ij")
        offsets = torch.stack([x.flatten(), y.flatten()], dim=-1)
        self.register_buffer("offsets", offsets, persistent=False)
        self.detail_map = None

    def forward(self, query, reference, *args):
        # The upstream decoder passes normalized (cx, cy, w, h) references.
        boxes = reference.squeeze(2).float()
        centers = boxes[:, :, None, :2]
        sizes = boxes[:, :, None, 2:]
        grid = centers + sizes * self.offsets
        sampled = F.grid_sample(
            self.detail_map.float(), 2 * grid - 1, mode="bilinear",
            padding_mode="zeros", align_corners=False,
        )
        residual = self.projection(sampled.permute(0, 2, 3, 1).flatten(2))
        return self.layer(query + residual.to(query.dtype), reference, *args)


class FlockRefinePico(nn.Module):
    """HGNetv2-Pico, LiteEncoder, and three DEIMv2 decoder layers."""

    def __init__(self, pico, detail_in_channels, detail_channels, detail_groups):
        super().__init__()
        self.backbone = pico.backbone
        self.encoder = pico.encoder
        self.decoder = pico.decoder
        self.backbone.return_idx = [1, 2]
        self.detail = nn.Sequential(
            nn.Conv2d(detail_in_channels, detail_channels, 1, bias=False),
            nn.GroupNorm(detail_groups, detail_channels),
            nn.SiLU(),
        )
        layers = self.decoder.decoder.layers
        layers[-1] = RefinedLayer(layers[-1], detail_channels, self.decoder.hidden_dim)

    def forward(self, x, targets=None):
        shallow, deep = self.backbone(x)
        memory = self.encoder([deep])
        final_layer = self.decoder.decoder.layers[-1]
        final_layer.detail_map = self.detail(shallow)
        try:
            return self.decoder(memory, targets)
        finally:
            final_layer.detail_map = None

    def deploy(self):
        """Fold the native reparameterizable blocks before inference."""
        self.eval()
        for module in self.modules():
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self


def build(deimv2_dir):
    """Construct the randomly initialized model and its training criterion."""
    upstream_dir = Path(deimv2_dir).resolve()
    engine_path = upstream_dir / "engine" / "__init__.py"
    if not engine_path.is_file():
        raise FileNotFoundError(f"Expected a DEIMv2 checkout at {upstream_dir}")

    # DEIMv2 uses the top-level package name "engine".
    sys.path.insert(0, str(upstream_dir))
    try:
        from engine.core import YAMLConfig
    finally:
        sys.path.pop(0)
    if Path(sys.modules["engine"].__file__).resolve() != engine_path:
        raise ImportError("A different 'engine' package is already loaded.")

    with Path(__file__).with_name("flockrefine_pico.yaml").open(encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    cfg = YAMLConfig(str(upstream_dir / settings["upstream_config"]))
    overrides = settings["pico_overrides"]
    cfg.yaml_cfg.update(
        num_classes=overrides["num_classes"],
        eval_spatial_size=overrides["eval_spatial_size"],
        remap_mscoco_category=overrides["remap_mscoco_category"],
    )
    for module_name in ("HGNetv2", "LiteEncoder", "DEIMTransformer"):
        cfg.yaml_cfg[module_name].update(overrides[module_name])
    cfg.yaml_cfg["DEIMCriterion"]["matcher"].update(overrides["matcher"])

    model = FlockRefinePico(cfg.model, **settings["detail_branch"])
    criterion = SheepBoxCriterion(cfg.criterion, weight=settings["small_box_weight"])
    return model, criterion


def main():
    parser = argparse.ArgumentParser(description="Run an untrained CPU forward pass.")
    parser.add_argument("--deimv2-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, _ = build(args.deimv2_dir)
    model.deploy()
    with torch.inference_mode():
        outputs = model(torch.zeros(1, 3, 1024, 1024))
    print("Deployment parameters:", sum(p.numel() for p in model.parameters()))
    print("Logits:", tuple(outputs["pred_logits"].shape))
    print("Boxes:", tuple(outputs["pred_boxes"].shape))


if __name__ == "__main__":
    main()
