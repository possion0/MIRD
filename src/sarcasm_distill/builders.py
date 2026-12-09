import logging
import os

import torch

from . import paths
from .detector import ReasoningDetector
from .modules.heads import PooledHead
from .modules.language import (
    DEFAULT_ADAPTER, Reasoner, add_lora, attach_adapter, load_quantized_model, lora_config, merge_adapter,
    restrict_grad_to,
)
from .runtime import count_trainable
from .settings import BridgeSettings, DetectorSettings, LMSettings, LoraSettings

log = logging.getLogger(__name__)


def detector_settings(cfg, device, with_lora=True):
    """Settings derived from the command line; ``with_lora=False`` leaves the adapter at its defaults."""
    lora = LoraSettings() if not with_lora else LoraSettings(
        rank=cfg.lora_rank, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout,
    )
    return DetectorSettings(
        lm=LMSettings(checkpoint=cfg.lm_path),
        lora=lora,
        bridge=BridgeSettings(),
        mode="perception",
        device=str(device),
    )


def _start_detector(cfg, settings):
    """Perception network and bridge, both still without weights."""
    return ReasoningDetector(cfg, settings, mode="perception")


def _quantized_lm(cfg, report_missing_adapter):

    log.info(f"Loading the 4-bit language model from {cfg.lm_path} ...")
    model, tokenizer = load_quantized_model(cfg.lm_path)
    if os.path.exists(cfg.rationale_adapter):
        log.info(f"Loading the stage-3a adapter from {cfg.rationale_adapter} and merging it into the base weights ...")
        model = merge_adapter(model, cfg.rationale_adapter, paths.MERGED_ADAPTER)
        log.info("Stage-3a adapter merged; its effect is now part of the base weights.")
    elif report_missing_adapter:
        log.warning(f"Stage-3a adapter not found at {cfg.rationale_adapter}; the plain base model is used.")
    return model, tokenizer


def _finish(detector, cfg, device, model, tokenizer, mode):
    detector.load_perception_weights(cfg.encoder_weights)
    detector.load_bridge_weights(cfg.bridge_weights)
    detector.to(device)
    detector.plug_in_quantized_reasoner(Reasoner(model, tokenizer))
    detector.mode = mode
    return detector


def build_critic_detector(cfg, device):
    log.info("=" * 60)
    log.info("Stage 3b: 4-bit LM with a trainable critic adapter")
    log.info("=" * 60)
    settings = detector_settings(cfg, device)
    detector = _start_detector(cfg, settings)
    model, tokenizer = _quantized_lm(cfg, report_missing_adapter=True)

    log.info("Adding the trainable critic adapter ...")
    model = add_lora(model, settings.lora, DEFAULT_ADAPTER)
    model.gradient_checkpointing_enable()

    restrict_grad_to(model, "lora")
    trainable = count_trainable(model)
    total = sum(parameter.numel() for parameter in model.parameters())
    log.info(f"LM trainable (critic adapter only): {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    detector = _finish(detector, cfg, device, model, tokenizer, mode="critic")
    head = PooledHead(model.config.hidden_size, out_features=1, dropout=0.1)
    head = head.to(device, dtype=torch.bfloat16)
    log.info(f"Critic head initialised (hidden size {model.config.hidden_size})")
    return detector, head


def build_teacher_student_detector(cfg, device):
    log.info("=" * 60)
    log.info("Stage 4: 4-bit LM with a frozen teacher and a trainable student adapter")
    log.info("=" * 60)
    settings = detector_settings(cfg, device)
    detector = _start_detector(cfg, settings)
    model, tokenizer = _quantized_lm(cfg, report_missing_adapter=True)

    if not os.path.exists(cfg.teacher_adapter):
        raise ValueError(f"Teacher adapter (stage 3b) not found at {cfg.teacher_adapter}.")
    log.info(f"Loading the teacher adapter from {cfg.teacher_adapter} ...")
    model = attach_adapter(model, cfg.teacher_adapter, paths.TEACHER_ADAPTER)

    log.info("Initialising the trainable student adapter ...")

    model.add_adapter(paths.STUDENT_ADAPTER, lora_config(settings.lora))
    model.set_adapter(paths.STUDENT_ADAPTER)
    model.gradient_checkpointing_enable()
    restrict_grad_to(model, paths.STUDENT_ADAPTER)

    detector = _finish(detector, cfg, device, model, tokenizer, mode="student")
    log.info(f"Model assembled; adapters present: {list(model.peft_config)}")
    head = PooledHead(model.config.hidden_size, out_features=cfg.num_classes).to(device)
    return detector, head


def build_student_detector(cfg, device):
    """Inference: frozen LM with the student adapter, plus the trained decision head."""
    log.info("=" * 60)
    log.info("Inference model: 4-bit LM with the student adapter")
    log.info("=" * 60)
    settings = detector_settings(cfg, device, with_lora=False)  # no adapter is created here
    detector = _start_detector(cfg, settings)
    model, tokenizer = _quantized_lm(cfg, report_missing_adapter=False)

    if not os.path.exists(cfg.student_adapter):
        raise ValueError(f"Student adapter (stage 4) not found at {cfg.student_adapter}.")
    log.info(f"Loading the student adapter from {cfg.student_adapter} ...")
    model = attach_adapter(model, cfg.student_adapter, paths.STUDENT_ADAPTER)
    model.set_adapter(paths.STUDENT_ADAPTER)
    for parameter in model.parameters():
        parameter.requires_grad = False

    detector = _finish(detector, cfg, device, model, tokenizer, mode="student")

    if not os.path.exists(cfg.decision_head):
        raise ValueError(f"Decision head (stage 4) not found at {cfg.decision_head}.")
    log.info(f"Loading the decision head from {cfg.decision_head} ...")
    head = PooledHead(model.config.hidden_size, out_features=cfg.num_classes).to(device)
    head.load_state_dict(torch.load(cfg.decision_head, map_location=device))

    detector.eval()
    head.eval()
    return detector, head
