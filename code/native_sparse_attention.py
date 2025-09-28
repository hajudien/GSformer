from __future__ import annotations
from math import ceil
import torch
import einx
from torch.nn import Module, ModuleList
from torch import nn, arange, stack, cat
import torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding
from einops import einsum, repeat, rearrange
from einops.layers.torch import Rearrange


# b - batch
# h - heads
# n - sequence (token level or compressed)
# w - windows, for fine or compressed
# i, j - query / key sequence
# d - feature dimension
# s - strategies

## helpers
#
def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def round_down_mult(n, mult):
    return n // mult * mult

def round_up_mult(n, mult):
    return ceil(n / mult) * mult


# classes

class SparseAttention(Module):
    def __init__(
        self,
        dim,
        dim_head,
        heads,
        compress_block_size,
        selection_block_size,
        num_selected_blocks,
        norm = True
    ):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5

        assert compress_block_size == selection_block_size, 'start off with compressed being equal to selection block sizes'

        dim_inner = dim_head * heads

        self.norm = nn.RMSNorm(dim) if norm else nn.Identity()

        # rotary

        self.rotary_emb = RotaryEmbedding(dim_head)

        # qkv

        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias = False)


        # compress strategy

        self.compress_block_size = compress_block_size
        self.k_intrablock_positions = nn.Parameter(torch.zeros(heads, compress_block_size, dim_head))
        self.v_intrablock_positions = nn.Parameter(torch.zeros(heads, compress_block_size, dim_head))

        self.k_compress = nn.Sequential(
            Rearrange('b h n d -> b (h d) n'),
            nn.Conv1d(dim_head * heads, dim_head * heads, compress_block_size, stride = compress_block_size, groups = heads),
            Rearrange('b (h d) nc -> b h nc d', h = heads)
        )

        self.v_compress = nn.Sequential(
            Rearrange('b h n d -> b (h d) n'),
            nn.Conv1d(dim_head * heads, dim_head * heads, compress_block_size, stride = compress_block_size, groups = heads),
            Rearrange('b (h d) nc -> b h nc d', h = heads)
        )

        # selection related


        self.selection_block_size = selection_block_size
        self.num_selected_blocks = num_selected_blocks

        # they combine the three sparse branches through a learned combine with sigmoid activation

        self.to_strategy_combine = nn.Sequential(
            nn.Linear(dim, 2 * heads),
            nn.Sigmoid(),
            Rearrange('b n (h s) -> b h n s', h = heads)
        )

        # split and merging heads

        self.split_heads = Rearrange('b n (h d) -> b h n d', h = heads)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        # combining heads

        self.combine_heads = nn.Linear(dim_inner, dim, bias = False)

    def forward(
        self,
        inp
    ):
        batch, seq_len, scale, heads, device = *inp.shape[:2], self.scale, self.heads, inp.device

        compress_divisible_seq_len = round_down_mult(seq_len, self.compress_block_size)
        num_compress_blocks = compress_divisible_seq_len // self.compress_block_size

        fine_divisible_seq_len = round_up_mult(seq_len, self.selection_block_size)
        num_fine_blocks = fine_divisible_seq_len // self.selection_block_size

        # maybe prenorm

        inp = self.norm(inp)

        # queries, keys, values

        q, k, v = self.to_qkv(inp).chunk(3, dim = -1)

        q, k, v = map(self.split_heads, (q, k, v))

        # compressed key / values

        k_pos = repeat(self.k_intrablock_positions, 'h n d -> h (r n) d', r = num_compress_blocks)
        v_pos = repeat(self.v_intrablock_positions, 'h n d -> h (r n) d', r = num_compress_blocks)

        ck = self.k_compress(k[..., :compress_divisible_seq_len, :] + k_pos)
        cv = self.v_compress(v[..., :compress_divisible_seq_len, :] + v_pos)

        # 1. coarse attention over compressed

        csim = einsum(q, ck, 'b h i d, b h j d -> b h i j') * self.scale
        cattn = csim.softmax(dim = -1)
        compressed_attn_out = einsum(cattn, cv, 'b h i j, b h j d -> b h i d')

        # 2. fine attention over selected based on compressed attention logits

        importance_scores = cattn#[..., num_mem_compress_kv:]
        selected_importance_values, selected_block_indices = importance_scores.topk(self.num_selected_blocks, dim = -1)

        fq = q
        fk = k
        fv = v

        fq, fk = self.rotary_emb.rotate_queries_with_cached_keys(fq, fk)

        fk = rearrange(fk, 'b h (w n) d -> b h w n d', w = num_fine_blocks)
        fv = rearrange(fv, 'b h (w n) d -> b h w n d', w = num_fine_blocks)

        fk = repeat(fk, 'b h w j d -> b h i w j d', i = selected_block_indices.shape[2])
        fv = repeat(fv, 'b h w j d -> b h i w j d', i = selected_block_indices.shape[2])
        #print(fk.shape)
        selected_block_indices = repeat(selected_block_indices, 'b h i sel -> b h i sel j d', j = fk.shape[-2], d = fk.shape[-1])
        #print(selected_block_indices.shape)
        fk = fk.gather(3, selected_block_indices)
        fv = fv.gather(3, selected_block_indices)
        #print(fk.shape)
        fk = rearrange(fk, 'b h i w j d -> b h i (w j) d')
        fv = rearrange(fv, 'b h i w j d -> b h i (w j) d')

        # fine attention

        fsim = einsum(fq, fk, 'b h i d, b h i j d -> b h i j') * self.scale
        fattn = fsim.softmax(dim = -1)
        fine_attn_out = einsum(fattn, fv, 'b h i j, b h i j d -> b h i d')
        #print(fine_attn_out.shape)
        fine_attn_out = fine_attn_out[..., :seq_len, :]
        #print(fine_attn_out.shape)
        strategy_weighted_combine = self.to_strategy_combine(inp)

        out = einsum(strategy_weighted_combine, stack([compressed_attn_out, fine_attn_out]), 'b h n s, s b h n d -> b h n d')

        # merge heads and combine them

        out = self.merge_heads(out)

        return self.combine_heads(out)
