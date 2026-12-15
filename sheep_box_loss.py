"""Optional final-layer regression supervision for single-GPU DEIMv2-Pico training.

Distances use pixels in the network input after augmentation. The scale gate and
loss coefficient are experimental settings, not constants from Wang et al.
"""
import torch
from torch import nn


def small_box_loss(pred, truth, sizes_hw, normalizer):
    h,w = sizes_hw.float().unbind(-1)
    pixels = torch.stack((w,h,w,h),dim=-1)
    pred, truth = pred.float()*pixels, truth.float()*pixels
    short = truth[:,2:].amin(dim=1)
    gate = ((32.0-short)/16.0).clamp(0,1)
    delta = (pred-truth)*pred.new_tensor([1,1,.5,.5])
    distance = torch.linalg.vector_norm(delta,dim=1)
    return (gate*(-torch.expm1(-distance/16.0))).sum()/max(normalizer,1)


class SheepBoxCriterion(nn.Module):
    """Reuse the native final Hungarian assignment and keep all native losses."""
    def __init__(self, native, weight=.25):
        super().__init__()
        self.native = native
        self.weight = weight

    def forward(self, outputs, targets, **kwargs):
        matches=[]
        def capture(module,args,result):
            if args[0]['pred_boxes'] is outputs['pred_boxes']:
                matches.append(result['indices'])
        with self.native.matcher.register_forward_hook(capture):
            losses=self.native(outputs,targets,**kwargs)
        if len(matches)!=1:
            raise RuntimeError('Expected exactly one final-output assignment')
        preds, truths, sizes=[],[],[]
        for prediction,target,(src,dst) in zip(outputs['pred_boxes'],targets,matches[0],strict=True):
            preds.append(prediction[src])
            truths.append(target['boxes'][dst])
            sizes.append(target['size'].to(prediction.device).expand(len(src),2))
        normalizer=sum(len(target['boxes']) for target in targets)
        losses['loss_small_sheep_nwd']=self.weight*small_box_loss(
            torch.cat(preds), torch.cat(truths), torch.cat(sizes), normalizer)
        return losses

