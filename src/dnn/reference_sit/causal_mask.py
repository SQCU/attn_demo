"""One mathematical packed causal relation for the fixed reference model."""

import torch
from dc_attention import build_layer_mask_mods, create_block_mask


def packed_causal_block_mask(document_ids: torch.Tensor):
    """Construct document-isolated causal attention over one packed sequence."""

    relation = build_layer_mask_mods(
        (None,),
        q_doc_ids=document_ids,
        kv_doc_ids=document_ids,
    )[0]
    row_count = int(document_ids.numel())
    return create_block_mask(
        relation,
        B=None,
        H=None,
        Q_LEN=row_count,
        KV_LEN=row_count,
        device=document_ids.device,
        compute_q_blocks=False,
    )


__all__ = ["packed_causal_block_mask"]
