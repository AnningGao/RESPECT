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
