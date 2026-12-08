"""Feature and logit extraction from the frozen Qwen2.5 target."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Teacher:
    def __init__(self, model_path, *, attention="sdpa"):
        count = torch.cuda.device_count()
        if not 1 <= count <= 4:
            raise RuntimeError("Use the guarded launcher to expose 1–4 GPUs.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, device_map="balanced", dtype=torch.bfloat16, local_files_only=True,
            max_memory={i: "21GiB" for i in range(count)},
            attn_implementation=attention,
        ).eval()
        self.device = self.model.get_input_embeddings().weight.device
        layers = self.model.model.layers
        self.layer_indices = (len(layers) // 6, len(layers) // 2, 5 * len(layers) // 6)
        self.hidden_size = self.model.config.hidden_size
        self.vocab_size = self.model.config.vocab_size
        self.taps = {}
        self.handles = [layers[i].register_forward_hook(self._hook(i)) for i in self.layer_indices]

    def _hook(self, layer):
        def capture(_module, _inputs, result):
            tensor = result[0] if isinstance(result, tuple) else result
            self.taps[layer] = tensor.detach().to("cpu", dtype=torch.bfloat16)
        return capture

    def encode(self, messages, *, generation=False):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=generation,
        )

    @torch.inference_mode()
    def forward(self, tokens, *, attention_mask=None, positions=None):
        self.taps.clear()
        kwargs = {"input_ids": tokens.to(self.device), "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask.to(self.device)
        if positions is not None:
            kwargs["position_ids"] = positions.to(self.device)
        output = self.model(**kwargs)
        features = torch.cat([self.taps[i] for i in self.layer_indices], dim=-1)
        return output.logits, features

    def close(self):
        for handle in self.handles:
            handle.remove()
