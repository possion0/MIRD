"""Stage 3a - tune a LoRA adapter on rationale generation.

Every step trains two things at once: a binary head that classifies from the
LM state of the bare prompt, and a LoRA adapter that generates the rationale
belonging to the true label. The perception network is frozen throughout.
"""
import os
import re

import torch
import torch.nn as nn
import wandb
from sklearn import metrics
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from sarcasm_distill import paths
from sarcasm_distill.builders import detector_settings
from sarcasm_distill.datasets import RationaleDataset, collate_records
from sarcasm_distill.detector import ReasoningDetector, build_clip_inputs, load_clip_processor
from sarcasm_distill.modules.heads import PooledHead
from sarcasm_distill.modules.language import DEFAULT_ADAPTER, rationale_batch
from sarcasm_distill.options import (
    base_parser, with_cnn_options, with_encoder_options, with_lora_options, with_lm_options,
    with_split_folder, with_training_options, with_upstream_weights,
)
from sarcasm_distill.runtime import configure_logging, fix_seed, pick_device, start_run_tracking, stop_run_tracking
from sarcasm_distill.training import build_adamw

log = configure_logging(__name__)

RESUME_PATTERN = re.compile(r"ckpt_epoch_(\d+)\.pt")


def build_parser():
    parser = base_parser("Stage 3a: rationale tuning of a LoRA adapter plus a binary head")
    with_split_folder(parser)
    with_encoder_options(parser)
    with_cnn_options(parser)
    with_lm_options(parser)
    with_lora_options(parser)
    with_training_options(
        parser, epochs=3, batch_size=4, eval_batch_size=8, grad_accum=4,
        weight_decay=0.01, warmup_ratio=0.1, save_dir=paths.stage_dir("3a"),
    )
    parser.add_argument("--bridge_lr", type=float, default=1e-4)
    parser.add_argument("--lora_lr", type=float, default=2e-4)
    parser.add_argument("--head_lr", type=float, default=2e-4)
    parser.add_argument("--gen_loss_weight", type=float, default=0.2,
                        help="weight of the generation loss inside the total loss")
    parser.add_argument("--rationale_file", default=None,
                        help="JSON file with rationales; defaults to {split_dir}/{split}_reasoning.json")
    parser.add_argument("--resume_dir", default=None, help="stage-3a output folder of an interrupted run")
    parser.add_argument("--start_epoch", default=0, type=int, help="epoch to resume from (0-indexed)")
    with_upstream_weights(parser, stage="3a")
    return parser


def evaluate(cfg, detector, head, device, dev_set, processor):
    """Accuracy / macro F1 of the binary head plus one generated sample."""
    loader = DataLoader(dev_set, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collate_records)
    detector.eval()
    head.eval()
    correct = total = 0
    all_labels, all_predictions = [], []
    sample = ""

    with torch.no_grad():
        for index, batch in enumerate(tqdm(loader, desc="Evaluating")):
            clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
            _, _, labels, _, _, _, prompts = batch

            logits = head(detector.reasoner.states_for_texts(
                detector.bridge_features(clip_inputs, batch), prompts, device
            ))
            predictions = (torch.sigmoid(logits).squeeze(1) > 0.5).long().cpu().tolist()
            for prediction, label in zip(predictions, labels):
                all_predictions.append(prediction)
                all_labels.append(label)
                if prediction == label:
                    correct += 1
                total += 1

            # qualitative check on the first sample of the first batch
            if index == 0:
                verdict = "Sarcastic" if predictions[0] == 1 else "Not Sarcastic"
                prefix = f"{prompts[0]}\n\nPrediction: {verdict}\nReasoning:"
                features = detector.bridge_features(clip_inputs, batch)
                generated = detector.reasoner.generate(features[0:1], [prefix])
                sample = f"Pred: {verdict} | GT: {labels[0]} | Gen: {generated[0]}"

    accuracy = correct / total if total > 0 else 0
    f1 = metrics.f1_score(all_labels, all_predictions, average="macro") if all_labels else 0
    return accuracy, f1, sample


def run(cfg, detector, head, device, train_set, dev_set, processor,
        start_epoch=0, best_acc=0.0, optimizer_state=None, scheduler_state=None):
    os.makedirs(cfg.save_dir, exist_ok=True)
    loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_records)
    total_steps = int(len(loader) * cfg.epochs / cfg.grad_accum)

    # the perception network is frozen; bridge, LoRA adapter and head learn
    detector.lock_perception()
    detector.unlock_bridge()
    reasoner = detector.reasoner
    bridge_params = list(detector.bridge.parameters())
    lora_params = [
        parameter for name, parameter in reasoner.named_parameters()
        if "lora" in name.lower() and parameter.requires_grad
    ]
    head_params = list(head.parameters())
    optimizer, scheduler = build_adamw(
        [
            {"params": bridge_params, "lr": cfg.bridge_lr},
            {"params": lora_params, "lr": cfg.lora_lr},
            {"params": head_params, "lr": cfg.head_lr},
        ],
        weight_decay=cfg.weight_decay, warmup_ratio=cfg.warmup_ratio, total_steps=total_steps,
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    if scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)
    if start_epoch > 0:
        log.info(f"Resuming training from epoch {start_epoch}, best_acc={best_acc:.4f}")

    bce = nn.BCEWithLogitsLoss()
    for epoch in trange(start_epoch, cfg.epochs, desc="Epoch"):
        detector.train()
        head.train()
        optimizer.zero_grad()
        loss_sum = cls_loss_sum = gen_loss_sum = 0.0
        steps = 0
        bar = tqdm(loader, desc="batches")

        for step, batch in enumerate(bar):
            clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
            _, _, labels, _, _, rationales, prompts = batch

            # task 1: classify from the LM state of the prompt alone
            logits = head(reasoner.states_for_texts(detector.bridge_features(clip_inputs, batch), prompts, device))
            targets = torch.tensor(labels, dtype=torch.float32, device=device).unsqueeze(1)
            loss_cls = bce(logits.float(), targets)

            # task 2: generate the rationale that follows the true label
            input_ids, attention_mask, lm_labels = rationale_batch(
                reasoner.tokenizer, prompts, labels, rationales, device
            )
            loss_gen = detector(
                clip_inputs, batch,
                lm_input_ids=input_ids, lm_attention_mask=attention_mask, lm_labels=lm_labels,
            )[0]

            loss = (loss_cls + cfg.gen_loss_weight * loss_gen) / cfg.grad_accum
            loss.backward()
            loss_sum += loss.item() * cfg.grad_accum
            cls_loss_sum += loss_cls.item()
            gen_loss_sum += loss_gen.item()
            steps += 1
            bar.set_description(
                f"Loss: {loss.item() * cfg.grad_accum:.3f} "
                f"(Cls: {loss_cls.item():.3f}, Gen: {loss_gen.item():.3f})"
            )

            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(bridge_params + lora_params + head_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        epoch_loss = loss_sum / steps
        epoch_cls = cls_loss_sum / steps
        epoch_gen = gen_loss_sum / steps
        wandb.log({
            "train_loss": epoch_loss, "train_loss_cls": epoch_cls, "train_loss_gen": epoch_gen, "epoch": epoch,
        })
        log.info(f"Epoch {epoch}: loss={epoch_loss:.4f}, cls={epoch_cls:.4f}, gen={epoch_gen:.4f}")

        # classification accuracy decides which checkpoint is kept
        dev_acc, dev_f1, sample = evaluate(cfg, detector, head, device, dev_set, processor)
        wandb.log({"dev_acc": dev_acc, "dev_f1": dev_f1})
        log.info(f"Epoch {epoch}: dev_acc={dev_acc:.4f}, dev_f1={dev_f1:.4f}")
        log.info(f"Generated sample: {sample}")

        if dev_acc > best_acc:
            best_acc = dev_acc
            torch.save(detector.bridge.state_dict(), os.path.join(cfg.save_dir, paths.BRIDGE_TUNED))
            reasoner.save_adapter(os.path.join(cfg.save_dir, paths.RATIONALE_DIR))
            torch.save(head.state_dict(), os.path.join(cfg.save_dir, paths.BINARY_HEAD))
            log.info(f"Saved the best model (acc={best_acc:.4f}) to {cfg.save_dir}")

        # resumable state of this epoch
        torch.save({
            "epoch": epoch,
            "best_acc": best_acc,
            "bridge_state_dict": detector.bridge.state_dict(),
            "head_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch_loss": epoch_loss,
            "dev_acc": dev_acc,
        }, paths.resume_file(cfg.save_dir, epoch))
        reasoner.save_adapter(os.path.join(cfg.save_dir, paths.RATIONALE_EPOCH_DIR.format(epoch)))

        torch.cuda.empty_cache()

    reasoner.save_adapter(os.path.join(cfg.save_dir, paths.RATIONALE_FINAL_DIR), with_tokenizer=False)
    torch.save(head.state_dict(), os.path.join(cfg.save_dir, paths.BINARY_HEAD_FINAL))
    log.info(f"Stage 3a finished. Best dev acc: {best_acc:.4f}")


def restore_run_state(cfg, detector, head):
    """Load the upstream weights; with ``--resume_dir`` continue an interrupted run instead."""
    if cfg.resume_dir is None:
        detector.load_perception_weights(cfg.encoder_weights)
        detector.load_bridge_weights(cfg.bridge_weights)
        return cfg.start_epoch, 0.0, None, None

    log.info(f"Resume mode: loading from {cfg.resume_dir}")
    detector.load_perception_weights(cfg.encoder_weights)

    start_epoch = cfg.start_epoch
    last_epoch = start_epoch - 1 if start_epoch > 0 else -1
    if last_epoch < 0:
        saved = [int(match.group(1)) for name in os.listdir(cfg.resume_dir)
                 if (match := RESUME_PATTERN.fullmatch(name))]
        last_epoch = max(saved) if saved else -1
        if last_epoch >= 0:
            start_epoch = last_epoch + 1

    checkpoint_file = paths.resume_file(cfg.resume_dir, last_epoch)
    if last_epoch < 0 or not os.path.exists(checkpoint_file):
        return 0, 0.0, None, None

    log.info(f"Loading checkpoint of epoch {last_epoch}: {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    detector.bridge.load_state_dict(checkpoint["bridge_state_dict"])
    if "head_state_dict" in checkpoint:
        head.load_state_dict(checkpoint["head_state_dict"])
    adapter_dir = os.path.join(cfg.resume_dir, paths.RATIONALE_EPOCH_DIR.format(last_epoch))
    if os.path.exists(adapter_dir):
        detector.reasoner.restore_adapter(adapter_dir, DEFAULT_ADAPTER)
    return (
        start_epoch,
        checkpoint.get("best_acc", 0.0),
        checkpoint.get("optimizer_state_dict", None),
        checkpoint.get("scheduler_state_dict", None),
    )


def main(argv=None):
    cfg = build_parser().parse_args(argv)
    device = pick_device(cfg.gpus)
    fix_seed(cfg.seed)
    start_run_tracking("stage3a-rationale", vars(cfg))

    train_set = RationaleDataset("train", cfg.split_dir, rationale_file=cfg.rationale_file, limit=cfg.limit)
    dev_set = RationaleDataset("valid", cfg.split_dir)
    log.info(f"Train size: {len(train_set)}")
    log.info(f"Dev size: {len(dev_set)}")

    processor = load_clip_processor()
    detector = ReasoningDetector(cfg, detector_settings(cfg, device), mode="rationale")
    head = PooledHead(detector.reasoner.hidden_size, out_features=1, dropout=0.1)
    log.info(f"Binary head initialised with hidden size {detector.reasoner.hidden_size}")

    start_epoch, best_acc, optimizer_state, scheduler_state = restore_run_state(cfg, detector, head)
    detector.to(device)
    head.to(device, dtype=torch.bfloat16)  # same dtype as the LM

    log.info(f"Starting stage 3a: rationale tuning (generation weight {cfg.gen_loss_weight}) ...")
    run(cfg, detector, head, device, train_set, dev_set, processor,
        start_epoch=start_epoch, best_acc=best_acc,
        optimizer_state=optimizer_state, scheduler_state=scheduler_state)
    stop_run_tracking()


if __name__ == "__main__":
    main()
