import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):
    """Post-norm transformer encoder: a stack of ``nn.TransformerEncoderLayer``.

    The layers are built independently and run in a plain loop.
    ``nn.TransformerEncoder`` is not used, for two reasons: it deep-copies one
    layer, so all layers start from the same weights, and its fast path sets
    the outputs of padded tokens to zero in eval mode. The loop also keeps the
    attention maps of each layer available.
    """

    def __init__(self, d_model, nhead, num_layers, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.nhead = nhead
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                       batch_first=True)
            for _ in range(num_layers)])

    def forward(self, src, key_padding_mask=None, return_attention=False):
        """
        Args:
            src: (B, S, d_model) token embeddings.
            key_padding_mask: optional (B, S) bool mask, True = the token is
                ignored as an attention key (PyTorch convention).
            return_attention: also return the (B, nhead, S, S) attention
                weights of each layer (computed without dropout in eval mode).

        Returns:
            (output, attn_weights_list); the list is empty unless
            return_attention is True.
        """
        # PyTorch's attention fails on CUDA when batch * nhead * S^2 reaches
        # 2^31 (seen with torch 2.11 in eval mode: 1,021 spectra of 513
        # tokens). Larger batches are run in parts; the result is the same.
        batch, seq = src.shape[:2]
        limit = max(1, (2 ** 31 - 1) // (self.nhead * seq * seq))
        if batch > limit:
            parts = [self.forward(src[i:i + limit],
                                  None if key_padding_mask is None
                                  else key_padding_mask[i:i + limit],
                                  return_attention)
                     for i in range(0, batch, limit)]
            return (torch.cat([p[0] for p in parts]),
                    [torch.cat(layer) for layer in zip(*[p[1] for p in parts])])

        attn_weights_list = []
        for layer in self.layers:
            if return_attention:
                _, attn = layer.self_attn(src, src, src,
                                          key_padding_mask=key_padding_mask,
                                          need_weights=True,
                                          average_attn_weights=False)
                attn_weights_list.append(attn)
            src = layer(src, src_key_padding_mask=key_padding_mask)
        return src, attn_weights_list
