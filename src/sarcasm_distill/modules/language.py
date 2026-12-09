import logging
from typing import Optional

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ..prompts import generation_prompt
from ..settings import LoraSettings

log = logging.getLogger(__name__)

IGNORE_INDEX = -100  
DEFAULT_ADAPTER = "default"


# ------------------------------------------------------------------ loading
def load_tokenizer(checkpoint):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def lora_config(lora: LoraSettings) -> LoraConfig:
    return LoraConfig(
        r=lora.rank,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=list(lora.target_modules),
        bias=lora.bias,
        task_type=TaskType.CAUSAL_LM,
    )


def add_lora(model, lora: LoraSettings, adapter_name):
    """Wrap ``model`` with a freshly initialised LoRA adapter."""
    return get_peft_model(model, lora_config(lora), adapter_name=adapter_name)


def attach_adapter(model, adapter_dir, adapter_name):
    """Load a saved adapter next to the existing ones; its weights stay frozen."""
    return PeftModel.from_pretrained(model, adapter_dir, adapter_name=adapter_name, is_trainable=False)


def merge_adapter(model, adapter_dir, adapter_name):
    """Fold a saved LoRA adapter into the base weights and hand back the plain model."""
    model = attach_adapter(model, adapter_dir, adapter_name)
    model = model.merge_and_unload()
    return prepare_model_for_kbit_training(model)


def load_quantized_model(checkpoint):
    tokenizer = load_tokenizer(checkpoint)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        quantization_config=quantization,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    return prepare_model_for_kbit_training(model), tokenizer


def restrict_grad_to(model, name_fragment):
    for parameter_name, parameter in model.named_parameters():
        parameter.requires_grad = name_fragment in parameter_name.lower()


# -------------------------------------------------------------- text batches
def tokenize(tokenizer, texts, device=None, max_len=512):
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return encoded if device is None else encoded.to(device)


def alignment_batch(tokenizer, prompts, rationales, device):
    sequences = [
        prompt + (rationale if rationale.startswith(" ") else " " + rationale)
        for prompt, rationale in zip(prompts, rationales)
    ]
    prompt_width = tokenize(tokenizer, prompts, device, max_len=400).input_ids.shape[1]
    encoded = tokenize(tokenizer, sequences, device)
    labels = encoded.input_ids.clone()
    labels[:, :prompt_width] = IGNORE_INDEX
    return encoded.input_ids, encoded.attention_mask, labels


def rationale_batch(tokenizer, prompts, labels, rationales, device):
    prefixes, sequences = [], []
    for prompt, label, rationale in zip(prompts, labels, rationales):
        verdict = "Sarcastic" if label == 1 else "Not Sarcastic"
        prefix = f"{prompt}\n\nPrediction: {verdict}\nReasoning:"
        prefixes.append(prefix)
        sequences.append(f"{prefix} {rationale}")

    encoded = tokenize(tokenizer, sequences, device)
    targets = encoded.input_ids.clone()
    prefix_lengths = tokenize(tokenizer, prefixes).attention_mask.sum(dim=1)
    for row, prefix_length in enumerate(prefix_lengths):
        targets[row, :prefix_length] = IGNORE_INDEX
        targets[row][encoded.attention_mask[row] == 0] = IGNORE_INDEX
    return encoded.input_ids, encoded.attention_mask, targets


def last_token_states(hidden_states, attention_mask):
    last_index = attention_mask.sum(dim=1) - 1
    return torch.stack([hidden_states[row, last_index[row], :] for row in range(attention_mask.size(0))])


class Reasoner(nn.Module):
    def __init__(self, model, tokenizer):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.hidden_size = model.config.hidden_size

    @classmethod
    def from_pretrained(cls, checkpoint, lora: Optional[LoraSettings] = None):
        tokenizer = load_tokenizer(checkpoint)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        if lora is not None:
            model = add_lora(model, lora, adapter_name=DEFAULT_ADAPTER)
            model.print_trainable_parameters()
        return cls(model, tokenizer)

    # ------------------------------------------------------------ plumbing
    def embed_with_features(self, input_ids, attention_mask, features):
        token_embeds = self.model.get_input_embeddings()(input_ids)
        features = features.to(device=token_embeds.device, dtype=token_embeds.dtype)
        if features.dim() == 2:
            features = features.unsqueeze(1)
        feature_mask = torch.ones(
            input_ids.size(0), features.size(1),
            device=attention_mask.device, dtype=attention_mask.dtype,
        )
        inputs_embeds = torch.cat([features, token_embeds], dim=1)
        attention_mask = torch.cat([feature_mask, attention_mask], dim=1)
        return inputs_embeds, attention_mask

    def forward(self, features, input_ids, attention_mask, labels=None, **kwargs):
        inputs_embeds, attention_mask = self.embed_with_features(input_ids, attention_mask, features)
        if labels is not None:
            # the feature tokens have no target
            num_features = features.size(1) if features.dim() == 3 else 1
            ignored = torch.full((labels.size(0), num_features), IGNORE_INDEX, dtype=labels.dtype, device=labels.device)
            labels = torch.cat([ignored, labels], dim=1)
        return self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, **kwargs)

    def save_adapter(self, directory, with_tokenizer=True):
        self.model.save_pretrained(directory)
        if with_tokenizer:
            self.tokenizer.save_pretrained(directory)

    def restore_adapter(self, directory, adapter_name):
        base_model = self.model.base_model.model
        self.model = PeftModel.from_pretrained(base_model, directory, adapter_name=adapter_name, is_trainable=True)

    # ------------------------------------------------------------- read-out
    def last_layer_states(self, inputs_embeds, attention_mask):
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        return outputs.hidden_states[-1]

    def states_for_texts(self, features, texts, device, max_len=512):
        encoded = tokenize(self.tokenizer, texts, device, max_len)
        inputs_embeds, attention_mask = self.embed_with_features(encoded.input_ids, encoded.attention_mask, features)
        return last_token_states(self.last_layer_states(inputs_embeds, attention_mask), attention_mask)

    def score_rationale_groups(self, head, features, prompts, preferred, rejected, device, max_len=512):
        groups = [preferred, *rejected]
        texts = [f"{prompt} {rationale}" for group in groups for prompt, rationale in zip(prompts, group)]
        encoded = tokenize(self.tokenizer, texts, device, max_len)
        inputs_embeds, attention_mask = self.embed_with_features(
            encoded.input_ids, encoded.attention_mask, features.repeat(len(groups), 1)
        )
        hidden_states = self.last_layer_states(inputs_embeds, attention_mask)
        states = last_token_states(hidden_states, attention_mask).to(device)
        return head(states).chunk(len(groups))

    @torch.no_grad()
    def generate(self, features, texts, max_new_tokens=150, temperature=0.7, top_p=0.9, do_sample=True):
        """Sample an analysis for every text; only the part after "Analysis:" is returned."""
        self.model.eval()
        encoded = tokenize(self.tokenizer, [generation_prompt(text) for text in texts], features.device, max_len=400)
        inputs_embeds, attention_mask = self.embed_with_features(encoded.input_ids, encoded.attention_mask, features)
        token_ids = self.model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        decoded = self.tokenizer.batch_decode(token_ids, skip_special_tokens=True)
        return [text.split("Analysis:")[-1].strip() if "Analysis:" in text else text for text in decoded]
