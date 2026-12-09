"""Stage 3b - preference distillation.

For every post the LM reads four rationales - the winning one and three
defective ones - and a scalar head scores each. A DPO-style loss teaches the
adapter to prefer the winner; the three negative types are weighted by how
poorly the model currently ranks them.
"""
import os

import torch
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from sarcasm_distill import paths
from sarcasm_distill.builders import build_critic_detector
from sarcasm_distill.datasets import PreferenceDataset, collate_records
from sarcasm_distill.detector import build_clip_inputs, load_clip_processor
from sarcasm_distill.options import (
    base_parser, preference_file, with_cnn_options, with_encoder_options, with_lora_options,
    with_lm_options, with_rationale_adapter, with_split_folder, with_training_options,
    with_upstream_weights,
)
from sarcasm_distill.runtime import configure_logging, fix_seed, pick_device, start_run_tracking, stop_run_tracking
from sarcasm_distill.training import build_adamw

log = configure_logging(__name__)

NEGATIVE_KINDS = ("missing", "distorted", "broken")


def build_parser():
    parser = base_parser("Stage 3b: preference distillation against defective rationales")
    with_split_folder(parser)
    with_encoder_options(parser)
    with_cnn_options(parser)
    with_lm_options(parser)
    with_lora_options(parser)
    with_training_options(
        parser, epochs=5, batch_size=4, eval_batch_size=8, grad_accum=8, workers=4,
        weight_decay=0.01, warmup_ratio=0.1, save_dir=paths.stage_dir("3b"),
    )
    parser.add_argument("--critic_lr", type=float, default=2e-4, help="learning rate of the LoRA adapter")
    parser.add_argument("--head_lr", type=float, default=2e-4, help="learning rate of the scoring head")
    parser.add_argument("--beta", type=float, default=0.1, help="temperature of the preference loss")
    parser.add_argument("--neg_weight_init", type=float, default=1.0, help="initial weight of every negative type")
    parser.add_argument("--train_preference_file", default=preference_file("train"))
    parser.add_argument("--valid_preference_file", default=preference_file("valid"))
    with_upstream_weights(parser, stage="3b")
    with_rationale_adapter(parser)
    return parser


def preference_loss(preferred, rejected, beta):
    """Negative log-sigmoid of the scaled score margin; it vanishes once the winner clearly leads."""
    return -F.logsigmoid(beta * (preferred - rejected)).mean()


def score_preferences(cfg, detector, head, device, batch, processor):
    """Reward scores of the winning rationale (first) and of every negative type."""
    clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
    features = detector.bridge_features(clip_inputs, batch)
    return detector.reasoner.score_rationale_groups(
        head, features, batch[5], batch[6], batch[7:10], device, cfg.lm_max_len
    )


def ranking_log(accuracies, **extra):
    return {**{f"val_acc_{kind}": accuracy for kind, accuracy in zip(NEGATIVE_KINDS, accuracies)}, **extra}


def ranking_accuracy(cfg, detector, head, device, valid_set, processor):
    """How often the winner outscores each negative type, and the weights derived from it."""
    loader = DataLoader(
        valid_set, batch_size=cfg.eval_batch_size, num_workers=cfg.workers,
        collate_fn=collate_records, shuffle=False,
    )
    wins = [0] * len(NEGATIVE_KINDS)
    total = 0
    detector.eval()
    head.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Ranking preferences"):
            preferred, *rejected = score_preferences(cfg, detector, head, device, batch, processor)
            for kind, score in enumerate(rejected):
                wins[kind] += (preferred > score).sum().item()
            total += len(batch[0])

    accuracies = [won / max(total, 1) for won in wins]
    errors = [1.0 - accuracy for accuracy in accuracies]
    weights = [3.0 * error / (sum(errors) + 1e-8) for error in errors]  # they sum to three
    log.info("Dynamic weights: " + ", ".join(
        f"{kind}={weight:.3f} (acc={accuracy:.3f})"
        for kind, weight, accuracy in zip(NEGATIVE_KINDS, weights, accuracies)
    ))
    return weights, accuracies


def run(cfg, detector, head, device, train_set, valid_set, processor):
    os.makedirs(cfg.save_dir, exist_ok=True)
    loader = DataLoader(
        train_set, batch_size=cfg.batch_size, num_workers=cfg.workers, pin_memory=True,
        collate_fn=collate_records, shuffle=True,
    )
    total_steps = int(len(loader) * cfg.epochs / cfg.grad_accum)

    # only the critic adapter and the scoring head learn
    detector.lock_perception()
    for parameter in detector.bridge.parameters():
        parameter.requires_grad = False
    adapter_params = [parameter for _, parameter in detector.reasoner.named_parameters() if parameter.requires_grad]
    head_params = list(head.parameters())
    log.info("Trainable parameters: {:,}".format(sum(parameter.numel() for parameter in adapter_params + head_params)))

    optimizer, scheduler = build_adamw(
        [{"params": adapter_params, "lr": cfg.critic_lr}, {"params": head_params, "lr": cfg.head_lr}],
        weight_decay=cfg.weight_decay, warmup_ratio=cfg.warmup_ratio, total_steps=total_steps,
    )
    weights = [cfg.neg_weight_init] * len(NEGATIVE_KINDS)
    best_avg_acc = 0.0

    for epoch in trange(cfg.epochs, desc="Epoch"):
        if epoch > 0:
            weights, accuracies = ranking_accuracy(cfg, detector, head, device, valid_set, processor)
            wandb.log(ranking_log(
                accuracies, epoch=epoch,
                **{f"lambda_{kind}": weight for kind, weight in zip(NEGATIVE_KINDS, weights)},
            ))

        detector.train()
        head.train()
        optimizer.zero_grad()
        loss_sum = steps = 0
        bar = tqdm(loader, desc="batches")
        for step, batch in enumerate(bar):
            preferred, *rejected = score_preferences(cfg, detector, head, device, batch, processor)

            total_loss = torch.tensor(0.0, device=device)
            for weight, score in zip(weights, rejected):
                total_loss = total_loss + weight * preference_loss(preferred, score, cfg.beta)

            loss = total_loss / cfg.grad_accum
            loss.backward()
            loss_sum += loss.item() * cfg.grad_accum
            steps += 1
            bar.set_description(f"Loss: {loss.item() * cfg.grad_accum:.4f}")

            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(adapter_params + head_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        epoch_loss = loss_sum / max(steps, 1)
        wandb.log({"train_dpo_loss": epoch_loss, "epoch": epoch})
        log.info(f"Epoch {epoch}: preference loss = {epoch_loss:.4f}")

        weights, accuracies = ranking_accuracy(cfg, detector, head, device, valid_set, processor)
        avg_acc = sum(accuracies) / 3.0
        wandb.log(ranking_log(accuracies, val_avg_acc=avg_acc, epoch=epoch))
        log.info(
            f"Epoch {epoch}: val avg_acc={avg_acc:.4f}, "
            f"accs=[{accuracies[0]:.4f}, {accuracies[1]:.4f}, {accuracies[2]:.4f}]"
        )

        if avg_acc > best_avg_acc:
            best_avg_acc = avg_acc
            detector.reasoner.save_adapter(os.path.join(cfg.save_dir, paths.CRITIC_DIR))
            torch.save(head.state_dict(), os.path.join(cfg.save_dir, paths.CRITIC_HEAD))
            torch.save(detector.bridge.state_dict(), os.path.join(cfg.save_dir, paths.BRIDGE_FROZEN))
            log.info(f"Saved the best model (avg_acc={best_avg_acc:.4f}) to {cfg.save_dir}")

        # resumable state of this epoch
        torch.save({
            "epoch": epoch,
            "best_avg_acc": best_avg_acc,
            "head_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "weights": weights,
            "accuracies": accuracies,
            "epoch_loss": epoch_loss,
        }, paths.resume_file(cfg.save_dir, epoch))
        detector.reasoner.model.save_pretrained(os.path.join(cfg.save_dir, paths.CRITIC_EPOCH_DIR.format(epoch)))

        torch.cuda.empty_cache()

    log.info(f"Stage 3b finished. Best val avg_acc: {best_avg_acc:.4f}")


def main(argv=None):
    cfg = build_parser().parse_args(argv)
    device = pick_device(cfg.gpus)
    log.info(f"Using GPU(s): {cfg.gpus.split(',')} (the LM is spread over them with device_map='auto')")
    fix_seed(cfg.seed)
    start_run_tracking("stage3b-preference", vars(cfg))

    train_set = PreferenceDataset("train", cfg.split_dir, preference_file=cfg.train_preference_file, limit=cfg.limit)
    valid_set = PreferenceDataset("valid", cfg.split_dir, preference_file=cfg.valid_preference_file, limit=cfg.limit)
    log.info(f"Train size: {len(train_set)}")
    log.info(f"Val size:   {len(valid_set)}")

    detector, head = build_critic_detector(cfg, device)
    processor = load_clip_processor()

    log.info("Starting stage 3b: preference distillation ...")
    run(cfg, detector, head, device, train_set, valid_set, processor)
    stop_run_tracking()


if __name__ == "__main__":
    main()
