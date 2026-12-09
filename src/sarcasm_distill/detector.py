"""The detector: a multimodal perception network, optionally followed by a language model."""
import logging
import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BertConfig, BertModel, BertTokenizer, CLIPModel, CLIPProcessor

from .modules.bridge import ModalityBridge
from .modules.fusion import BertLayerStack, CrossAttentionLayer, ScaledDotAttention, SelfAttentionLayer
from .modules.language import Reasoner
from .modules.vision import build_cnn_encoder
from .paths import BERT_ENCODER, CLIP_ENCODER
from .prompts import label_from_rationale
from .settings import DetectorSettings

log = logging.getLogger(__name__)

WIDTH = 768         # width on which the views are exchanged
HEADS = 8           # attention heads of the fusion blocks
FEEDFORWARD = 2048  # inner width of the fusion blocks


def load_clip_processor():
    return CLIPProcessor.from_pretrained(CLIP_ENCODER)


def build_clip_inputs(processor, batch, max_text_len, device):
    """Tokenised texts and preprocessed images of a batch, placed on ``device``."""
    return processor(
        text=batch[0], images=batch[1],
        padding="max_length", truncation=True, max_length=max_text_len, return_tensors="pt",
    ).to(device)


class PerceptionNetwork(nn.Module):
    """Fuses a CLIP, a BERT and a ResNet view of a post into one vector.

    ``cfg`` needs ``plain_linear``, ``clip_text_dim``, ``fuse_dim``, ``num_classes``,
    ``bert_layers``, ``dropout`` and the ``--cnn*`` / ``--pe_*`` options.
    """

    def __init__(self, cfg):
        super().__init__()
        # feature extractors
        self.clip = CLIPModel.from_pretrained(CLIP_ENCODER)
        bert_config = BertConfig.from_pretrained(BERT_ENCODER)
        bert_config.hidden_size = WIDTH
        bert_config.num_attention_heads = HEADS

        self.bert_stack = BertLayerStack(bert_config, cfg.bert_layers)

        # CLIP vectors are brought onto the fusion width
        if cfg.plain_linear:
            self.clip_text_proj = nn.Linear(cfg.clip_text_dim, cfg.fuse_dim)
            self.clip_image_proj = nn.Linear(cfg.fuse_dim, cfg.fuse_dim)
        else:
            self.clip_text_proj = nn.Sequential(
                nn.Linear(cfg.clip_text_dim, cfg.fuse_dim), nn.Dropout(cfg.dropout), nn.GELU(),
            )
            self.clip_image_proj = nn.Sequential(
                nn.Linear(cfg.fuse_dim, cfg.fuse_dim), nn.Dropout(cfg.dropout), nn.GELU(),
            )
        self.head = nn.Linear(cfg.fuse_dim, cfg.num_classes)
        self.criterion = nn.CrossEntropyLoss()

        # one single-head attention block reused between views
        self.exchange = ScaledDotAttention(WIDTH, dropout=0.1)

        self.bert_tokenizer = BertTokenizer.from_pretrained(BERT_ENCODER)
        self.bert = BertModel.from_pretrained(BERT_ENCODER)

        self.cnn = build_cnn_encoder(cfg)

        # BERT / ResNet branch
        self.bert_pool = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.LayerNorm(WIDTH))
        self.text_mix = nn.Sequential(
            nn.Linear(WIDTH * 2, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH),
        )
        self.image_mix = nn.Sequential(
            nn.Linear(WIDTH * 2, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH),
        )
        self.text_self_attn = SelfAttentionLayer(WIDTH, HEADS, dim_feedforward=FEEDFORWARD)
        self.text_cross_attn = CrossAttentionLayer(WIDTH, HEADS, dim_feedforward=FEEDFORWARD)
        self.image_self_attn = SelfAttentionLayer(WIDTH, HEADS, dim_feedforward=FEEDFORWARD)
        self.image_cross_attn = CrossAttentionLayer(WIDTH, HEADS, dim_feedforward=FEEDFORWARD)
        self.bert_cnn_attn = CrossAttentionLayer(WIDTH, HEADS, dim_feedforward=FEEDFORWARD)

        # gate that balances the CLIP view against the BERT / ResNet view
        self.gate = nn.Sequential(
            nn.Linear(WIDTH * 2, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.Sigmoid(),
        )
        self.gate_value = nn.Sequential(
            nn.Linear(WIDTH * 2, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH),
        )

        self.cnn_proj = nn.Conv2d(FEEDFORWARD, WIDTH, kernel_size=1)
        self.cnn_pool = nn.AdaptiveAvgPool2d((1, 1))

    # ------------------------------------------------------------- features
    def _clip_vectors(self, clip_inputs):
        output = self.clip(**clip_inputs, output_attentions=True)
        text = self.clip_text_proj(output.text_model_output.pooler_output)
        image = self.clip_image_proj(output.vision_model_output.pooler_output)
        return text, image

    def _cnn_vector(self, images, device):
        stage_outputs, _ = self.cnn(images.to(device))
        feature_map, _ = stage_outputs[-1].split()
        pooled = self.cnn_pool(self.cnn_proj(feature_map))
        return pooled.view(pooled.size(0), -1)

    def _bert_vector(self, texts, device):
        encoded = self.bert_tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            pooled = self.bert(**encoded).pooler_output
        return self.bert_pool(pooled)

    def encode(self, clip_inputs, batch):
        """Fused vector of shape ``(batch, fuse_dim)`` for every sample."""
        device = clip_inputs["input_ids"].device
        texts, _, _, _, images = batch[:5]
        clip_text, clip_image = self._clip_vectors(clip_inputs)
        cnn_vector = self._cnn_vector(images, device)
        bert_vector = self._bert_vector(texts, device)

        # BERT and ResNet query each other; both directions share one block
        cnn_aware = self.bert_cnn_attn(tgt=cnn_vector, memory=bert_vector)
        bert_aware = self.bert_cnn_attn(tgt=bert_vector, memory=cnn_vector)

        # text branch
        text_query = self.text_mix(torch.cat([clip_text, bert_aware], dim=-1)).unsqueeze(1)
        text_memory = self.text_self_attn(torch.stack([clip_text, bert_aware], dim=1))
        text_vector = self.text_cross_attn(tgt=text_query, memory=text_memory).squeeze(1)

        # image branch
        image_query = self.image_mix(torch.cat([clip_image, cnn_aware], dim=-1)).unsqueeze(1)
        image_memory = self.image_self_attn(torch.stack([clip_image, cnn_aware], dim=1))
        image_vector = self.image_cross_attn(tgt=image_query, memory=image_memory).squeeze(1)

        # deep view: the two branches look at each other
        text_side = self.exchange(text_vector, image_vector, image_vector)
        image_side = self.exchange(image_vector, text_vector, text_vector)
        deep_view = 0.6 * image_side + 0.4 * text_side

        # shallow view: the raw CLIP vectors look at each other
        clip_text_side = self.exchange(clip_text, clip_image, clip_image)
        clip_image_side = self.exchange(clip_image, clip_text, clip_text)
        shallow_view = 0.7 * clip_text_side + 0.3 * clip_image_side

        gate_input = torch.cat([shallow_view, deep_view], dim=-1)
        value_input = torch.cat([shallow_view, deep_view], dim=-1)
        return 0.5 * shallow_view + 0.5 * (self.gate(gate_input) * self.gate_value(value_input))

    def forward(self, clip_inputs, batch, labels=None):
        logits = self.head(self.encode(clip_inputs, batch))
        scores = F.softmax(logits, dim=-1)
        if labels is None:
            return (scores,)
        return (self.criterion(logits, labels), scores)

    def freeze_extractors(self):
        """BERT and the ResNet keep their weights during stage 1."""
        for module in (self.bert, self.cnn):
            for parameter in module.parameters():
                parameter.requires_grad = False


class ReasoningDetector(PerceptionNetwork):

    def __init__(self, cfg, settings: DetectorSettings, mode):
        super().__init__(cfg)
        if mode not in ("perception", "bridge", "rationale"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.bridge = ModalityBridge(
            in_dim=settings.bridge.in_dim,
            mid_dim=settings.bridge.mid_dim,
            out_dim=settings.bridge.out_dim,
            dropout=settings.bridge.dropout,
        )
        self.reasoner = None
        if mode == "bridge":
            self.reasoner = Reasoner.from_pretrained(settings.lm.checkpoint)
        elif mode == "rationale":
            self.reasoner = Reasoner.from_pretrained(settings.lm.checkpoint, settings.lora)

    # ------------------------------------------------------------- forward
    def bridge_features(self, clip_inputs, batch):
        """Fused multimodal vector mapped into the LM's embedding space."""
        return self.bridge(self.encode(clip_inputs, batch))

    def forward(self, clip_inputs, batch, labels=None, lm_input_ids=None, lm_attention_mask=None, lm_labels=None):
        features = self.bridge_features(clip_inputs, batch)
        if lm_input_ids is None or lm_labels is None:
            generated = self.reasoner.generate(features, batch[0])
            if self.mode == "bridge":
                return generated
            predictions, rationales = [], []
            for text in generated:
                prediction, rationale = label_from_rationale(text)
                predictions.append(prediction)
                rationales.append(rationale)
            return predictions, rationales
        return (self.reasoner(features, lm_input_ids, lm_attention_mask, lm_labels).loss,)

    # ------------------------------------------------------ trainable sets
    def lock_perception(self):
        """No gradients for anything that is neither the bridge nor the LM."""
        for name, parameter in self.named_parameters():
            if not name.startswith(("bridge.", "reasoner.")):
                parameter.requires_grad = False

    def lock_lm_base(self):
        """No gradients for the LM itself; LoRA adapter weights stay trainable."""
        for name, parameter in self.reasoner.named_parameters():
            if "lora" not in name.lower():
                parameter.requires_grad = False

    def unlock_bridge(self):
        for parameter in self.bridge.parameters():
            parameter.requires_grad = True

    def plug_in_quantized_reasoner(self, reasoner):
 
        object.__setattr__(self, "reasoner", reasoner)

    # ---------------------------------------------------------- checkpoints
    def load_perception_weights(self, path):
        """Restore the stage-1 weights (everything but bridge and LM)."""
        if not os.path.exists(path):
            log.warning(f"Perception weights not found: {path}")
            return False
        state = torch.load(path, map_location="cpu")
        known = {name for name, _ in self.named_parameters()} | {name for name, _ in self.named_buffers()}
        state = {name: tensor for name, tensor in state.items() if name in known}
        if not state:
            raise ValueError(f"{path} holds none of this model's parameters")
        self.load_state_dict(state, strict=False)
        log.info(f"Loaded perception weights from {path}")
        return True

    def load_bridge_weights(self, path):
        if os.path.exists(path):
            self.bridge.load_state_dict(torch.load(path, map_location="cpu"))
            log.info(f"Loaded bridge weights from {path}")
