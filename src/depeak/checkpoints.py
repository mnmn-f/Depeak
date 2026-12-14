"""Load full Hugging Face checkpoints and optionally merge a starting adapter."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def load_checkpoint(path, device, dtype, *, train=False, adapter=None, load_dtype=None):
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="right")
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=DTYPES[load_dtype or dtype], device_map={"": str(device)},
        attn_implementation="eager",
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("The starting tokenizer must define an EOS token.")
    if train and tokenizer.pad_token != "[PAD]":
        added = tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        if added or len(tokenizer) != model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        if added:
            with torch.no_grad():
                for embedding in (model.get_input_embeddings(), model.get_output_embeddings()):
                    weights = embedding.weight
                    weights[-added:] = weights[:-added].mean(0, keepdim=True)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    if train or load_dtype:
        model.to(dtype=DTYPES[dtype])
    if train:
        model.requires_grad_(True)
    model.config.use_cache = not train
    return model.train(train), tokenizer
