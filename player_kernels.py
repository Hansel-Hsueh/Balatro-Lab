"""Fast tensor kernels over the existing attention and candidate weights."""
import torch
from torch.nn import functional as F


def entity_layer(layer, x, mask=None):
    """The pinned encoder layers use batch-first self-attention and zero dropout."""
    attn = layer.self_attn

    def attention(y):
        b, n, d = y.shape
        qkv = F.linear(y, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.view(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return attn.out_proj(z.transpose(1, 2).reshape(b, n, d))

    def feedforward(y):
        return layer.linear2(layer.activation(layer.linear1(y)))

    if layer.norm_first:
        x = x + attention(layer.norm1(x))
        return x + feedforward(layer.norm2(x))
    x = layer.norm1(x + attention(x))
    return layer.norm2(x + feedforward(x))


def cross_attention(attn, query, memory):
    """One K/V projection per public token, independently of candidate count."""
    d, h, w = attn.embed_dim, attn.num_heads, attn.head_dim
    weights, bias = attn.in_proj_weight, attn.in_proj_bias
    q = F.linear(query, weights[:d], bias[:d]).view(1, -1, h, w).transpose(1, 2)
    kv = F.linear(memory, weights[d:], bias[d:]).view(1, -1, 2, h, w)
    k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
    z = F.scaled_dot_product_attention(q, k, v)
    return attn.out_proj(z.transpose(1, 2).reshape(len(query), d))


def _slot_projection(table, weight, k):
    d = table.shape[-1]
    w = weight.reshape(d, k, d).transpose(0, 1).reshape(k * d, d)
    return F.linear(table, w).view(len(table), k, d).transpose(0, 1)


def ordered_slots(table, pointers, weight):
    k = pointers.size(1)
    projected = _slot_projection(table, weight, k).flatten(0, 1)
    shifted = pointers + torch.arange(k, device=table.device) * len(table)
    return F.embedding(shifted, projected).sum(1)


def hand_slots(hand, selection, weight):
    k = selection.slots.shape[1]
    projected = _slot_projection(hand, weight, k)
    if selection.position is not None:
        position = torch.as_tensor(selection.position, device=hand.device, dtype=hand.dtype)
        return position @ projected.flatten(0, 1)
    # Only ordinary hand sizes use the bounded dense indicator. Expanded
    # hands stay O(number of candidates * number of targets), not O(hand size).
    projected = F.pad(projected, (0, 0, 1, 0)).flatten(0, 1)
    slots = torch.as_tensor(selection.slots, device=hand.device, dtype=torch.long)
    shifted = slots + torch.arange(k, device=hand.device) * (len(hand) + 1)
    return F.embedding(shifted, projected).sum(1)


def selected_sum(projected, selection):
    if selection.membership is not None:
        return torch.as_tensor(selection.membership, device=projected.device, dtype=projected.dtype) @ projected
    slots = torch.as_tensor(selection.slots, device=projected.device, dtype=torch.long)
    return F.embedding(slots, F.pad(projected, (0, 0, 1, 0))).sum(1)
