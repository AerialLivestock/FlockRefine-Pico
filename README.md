# FlockRefine-Pico

FlockRefine-Pico is a lightweight aerial livestock detector evaluated on sheep. It uses an HGNetv2-Pico backbone, a LiteEncoder, and a three-layer DEIMv2 decoder with 200 queries. It has 1,528,207 parameters after deployment conversion.

## Files

- `model.py` builds the network and defines its forward pass and nine-point feature sampling.
- `sheep_box_loss.py` computes the scale-weighted normalized Wasserstein distance (NWD) loss for small boxes matched by the native Hungarian matcher.
- `flockrefine_pico.yaml` records the base configuration, channel sizes, decoder settings, detail branch, and small-box loss weight.
- `requirements.txt` lists the reference Python dependencies.

## Installation

Use Python 3.12. The reference setup used Python 3.12.14 with PyTorch 2.14.0 and TorchVision 0.29.0 (CUDA 13.0 builds for training). A CPU build of the same PyTorch and TorchVision versions can run the checks below. Install the dependencies and obtain the exact external DEIMv2 source revision:

```sh
python -m pip install -r requirements.txt
git clone https://github.com/Intellindust-AI-Lab/DEIMv2.git ../DEIMv2
git -C ../DEIMv2 checkout --detach f005f50ce565e63f6c298feccb51901a98c3d035
python -B model.py --deimv2-dir ../DEIMv2
```

[DEIMv2's upstream license](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/LICENSE.md) applies to the upstream source. This package contains the FlockRefine-Pico source and its configuration. The model is initialized randomly by `build()`, and the check uses a zero tensor.

## Forward pass

Divide 8-bit RGB values by 255 and pass the resulting floating-point tensors in BCHW order. The paper configuration uses 1,024 × 1,024 inputs.

```python
import torch
from model import build

model, criterion = build("../DEIMv2")
model.deploy()

with torch.inference_mode():
    outputs = model(torch.zeros(1, 3, 1024, 1024))
    probabilities = outputs["pred_logits"].sigmoid()
    boxes = outputs["pred_boxes"]

print(probabilities.shape, boxes.shape)  # [1, 200, 1] and [1, 200, 4]
```

The backbone sends its stride-16 feature map to the encoder. The stride-8 map is reduced from 256 to 32 channels by a 1 × 1 convolution, group normalization, and SiLU. At the final decoder layer, the model samples this map bilinearly at a 3 × 3 grid within each candidate box. The grid is centered on the reference box with offsets at −1/3, 0, and +1/3 of its width and height. The sampled vectors are concatenated and projected to 112 channels, then added to the final-layer query. The decoder returns classification logits and normalized boxes in `(cx, cy, w, h)` order.

## Training objective

Build a fresh model for training and call `model.train()` before the training forward. Each target is a dictionary with `labels` (a LongTensor of class indices, with 0 for sheep), `boxes` (normalized `cxcywh`), and `size` (input height and width in pixels after augmentation). Pass the same target list to the model and criterion and use the zero-based epoch for Hungarian matching. For mixed precision, compute the criterion on FP32 model outputs.

```python
model, criterion = build("../DEIMv2")
model.train()
targets = [{
    "labels": torch.tensor([0], dtype=torch.long),
    "boxes": torch.tensor([[0.5, 0.5, 0.02, 0.015]]),
    "size": torch.tensor([1024, 1024]),
}]
images = torch.rand(1, 3, 1024, 1024)
outputs = model(images, targets)
losses = criterion(outputs, targets, epoch=0)
sum(losses.values()).backward()
```

The auxiliary loss converts matched boxes to input pixels, weights them by the ground-truth short side, and normalizes the sum by `max(N, 1)`, where `N` is the total number of ground-truth boxes in the batch. Its weight is 0.25. The native detection losses are computed alongside it.
