#!/usr/bin/env python3

import os
import sys

import torch


transformers_site = os.environ.get("NVARCHSIM_TRANSFORMERS_SITE_PACKAGES")
if transformers_site:
    sys.path.append(transformers_site)

from transformers import BertConfig, BertModel  # noqa: E402


SEED = 20260827
BATCH_SIZE = 1
SEQUENCE_LENGTH = 128


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")

    config = BertConfig()
    model = BertModel(config).eval().cuda()
    input_ids = (
        torch.arange(BATCH_SIZE * SEQUENCE_LENGTH, dtype=torch.long)
        .reshape(BATCH_SIZE, SEQUENCE_LENGTH)
        .remainder(config.vocab_size)
        .cuda()
    )
    attention_mask = torch.ones(
        (BATCH_SIZE, SEQUENCE_LENGTH), dtype=torch.long
    ).cuda()
    token_type_ids = torch.zeros(
        (BATCH_SIZE, SEQUENCE_LENGTH), dtype=torch.long
    ).cuda()

    with torch.inference_mode(), torch.cuda.nvtx.range("bert-base-forward"):
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
    torch.cuda.synchronize()

    print("model=BertModel(BertConfig())")
    print("parameters=%d" % sum(parameter.numel() for parameter in model.parameters()))
    print("batch_size=%d" % BATCH_SIZE)
    print("sequence_length=%d" % SEQUENCE_LENGTH)
    print("hidden_state_shape=%s" % (tuple(output.last_hidden_state.shape),))
    print("pooler_shape=%s" % (tuple(output.pooler_output.shape),))
    print("dtype=%s" % output.last_hidden_state.dtype)
    print("float32_matmul_precision=%s" % torch.get_float32_matmul_precision())
    print("seed=%d" % SEED)


if __name__ == "__main__":
    main()
