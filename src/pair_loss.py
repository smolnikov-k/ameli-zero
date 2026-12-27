"""Small training add-on. PyTorch only. Does not read the evaluation prompts or load a model.
A row group is (prompt A, good A), (A, good B), (B, good A), (B, good B).
All four examples use the same event state. Only the instruction changes.
"""
from __future__ import annotations
import math
import torch
from torch.nn import functional as F

def answer_scores(logits,labels):
    """Mean next-token log probability over answer + end marker only.
    Shape [4*P,L,V] for unshifted causal LM logits, [4*P,L] for unshifted labels.
    Use -100 on prompt/padding. Caller creates both input_ids and labels.
    """
    if logits.ndim!=3 or logits.shape[:2]!=labels.shape or not len(labels) or len(labels)%4:
        raise ValueError('expected nonempty groups of 4, aligned logits and labels')
    if labels.dtype!=torch.long or labels.device!=logits.device:
        raise ValueError('need torch.long labels on same device')
    if labels.shape[1]<2 or (labels[:,0]!=-100).any():
        raise ValueError('missing prefix or incorrect label shift')
    target=labels[:,1:]
    valid=target.ne(-100)
    count=valid.sum(-1)
    if (count==0).any():raise ValueError('every completion must have scored tokens')
    # Avoid an fp32 [batch, length, vocabulary] copy of all prompt positions.
    values=-F.cross_entropy(logits[:,:-1][valid].float(),target[valid],reduction='none')
    if not torch.isfinite(values).all():raise ValueError('non-finite scores')
    scores=values.new_zeros(target.shape).masked_scatter(valid,values)
    return (scores.sum(-1)/count).reshape(-1,2,2)

def paired_loss(scores,weight=.1,beta=2.0,gamma=.2):
    """SFT plus optional pairwise preference term. Hyperparameters are pilot choices."""
    if scores.ndim!=3 or scores.shape[1:]!=(2,2) or not len(scores):
        raise ValueError('expected [pairs,2,2]')
    if not torch.is_floating_point(scores) or not torch.isfinite(scores).all():
        raise ValueError('invalid scores')
    if not all(math.isfinite(x) for x in (weight,beta,gamma)) or weight<0 or beta<=0 or gamma<0:
        raise ValueError('invalid hyperparameters')
    good=scores.diagonal(dim1=1,dim2=2)
    wrong=scores.flip(-1).diagonal(dim1=1,dim2=2)
    gap=good-wrong
    sft=-good.mean()
    rank=F.softplus(gamma-beta*gap).mean()
    total=sft+weight*rank
    diagnostics={'sft':sft.detach(),'rank':rank.detach(),
                 'both_preferred':(gap>0).all(dim=1).float().mean().detach(),
                 'min_gap_mean':gap.amin(dim=1).mean().detach()}
    return total,diagnostics
