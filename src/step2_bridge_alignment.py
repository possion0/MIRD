"""Stage 2 - align the bridge.

The bridge learns to turn the fused perception vector into a soft prompt for
the LM. Perception network and LM stay frozen; the only signal is the
language-modelling loss of a rationale written for each post.
"""
import os

import torch
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from sarcasm_distill import paths
from sarcasm_distill.datasets import RationaleDataset, collate_records
from sarcasm_distill.detector import ReasoningDetector, build_clip_inputs, load_clip_processor
from sarcasm_distill.modules.language import alignment_batch
from sarcasm_distill.options import (
    base_parser, with_cnn_options, with_encoder_options, with_lm_options, with_split_folder,
    with_training_options, with_upstream_weights,
)
from sarcasm_distill.runtime import configure_logging, count_trainable, fix_seed, pick_device, start_run_tracking, stop_run_tracking
from sarcasm_distill.settings import BridgeSettings, DetectorSettings, LMSettings
from sarcasm_distill.training import build_adamw

log = configure_logging(__name__)


def build_parser():
    parser = base_parser("Stage 2: align the bridge between perception network and LM")
    with_split_folder(parser)
    with_encoder_options(parser)
    with_cnn_options(parser)
    with_lm_options(parser)
    with_training_options(
        parser, epochs=5, batch_size=8, grad_accum=2,
        weight_decay=0.01, warmup_ratio=0.1, save_dir=paths.stage_dir(2),
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate of the bridge")
    parser.add_argument("--rationale_file", default=None,
                        help="JSON file with rationales; defaults to {split_dir}/{split}_reasoning.json")
    with_upstream_weights(parser, stage=2)
    return parser


def run(cfg, detector, device, train_set, processor):
    os.makedirs(cfg.save_dir, exist_ok=True)
    loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_records)
    total_steps = int(len(loader) * cfg.epochs / cfg.grad_accum)

    detector.lock_perception()
    detector.lock_lm_base()
    detector.unlock_bridge()
    log.info("Trainable parameters: {:,}".format(count_trainable(detector)))

    optimizer, scheduler = build_adamw(
        [{"params": list(detector.bridge.parameters())}],
        lr=cfg.lr, weight_decay=cfg.weight_decay, warmup_ratio=cfg.warmup_ratio, total_steps=total_steps,
    )

    best_loss = float("inf")
    for epoch in trange(cfg.epochs, desc="Epoch"):
        detector.train()
        optimizer.zero_grad()
        loss_sum = steps = 0
        bar = tqdm(loader, desc="batches")
        for step, batch in enumerate(bar):
            clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
            _, _, _, _, _, rationales, prompts = batch
            input_ids, attention_mask, labels = alignment_batch(
                detector.reasoner.tokenizer, prompts, rationales, device
            )
            loss = detector(
                clip_inputs, batch,
                lm_input_ids=input_ids, lm_attention_mask=attention_mask, lm_labels=labels,
            )[0]

            (loss / cfg.grad_accum).backward()
            loss_sum += loss.item()
            steps += 1
            bar.set_description(f"batches (loss={loss.item():.3f})")

            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(detector.bridge.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        epoch_loss = loss_sum / steps
        wandb.log({"train_loss": epoch_loss, "epoch": epoch})
        log.info(f"Epoch {epoch}: loss = {epoch_loss:.4f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(detector.bridge.state_dict(), os.path.join(cfg.save_dir, paths.BRIDGE_WEIGHTS))
            log.info(f"Saved the best bridge to {os.path.join(cfg.save_dir, paths.BRIDGE_WEIGHTS)}")

        torch.cuda.empty_cache()

    torch.save(detector.bridge.state_dict(), os.path.join(cfg.save_dir, paths.BRIDGE_FINAL))
    log.info(f"Stage 2 finished. Best loss: {best_loss:.4f}")


def main(argv=None):
    cfg = build_parser().parse_args(argv)
    device = pick_device(cfg.gpus)
    fix_seed(cfg.seed)
    start_run_tracking("stage2-bridge", vars(cfg))

    settings = DetectorSettings(
        lm=LMSettings(checkpoint=cfg.lm_path),
        bridge=BridgeSettings(),
        mode="bridge",
        device=str(device),
    )
    train_set = RationaleDataset("train", cfg.split_dir, rationale_file=cfg.rationale_file, limit=cfg.limit)
    log.info(f"Train size: {len(train_set)}, has_rationale: {train_set.has_rationale}")

    processor = load_clip_processor()
    detector = ReasoningDetector(cfg, settings, mode="bridge")
    detector.load_perception_weights(cfg.encoder_weights)
    detector.to(device)

    log.info("Starting stage 2: bridge alignment ...")
    run(cfg, detector, device, train_set, processor)
    stop_run_tracking()


if __name__ == "__main__":
    main()
