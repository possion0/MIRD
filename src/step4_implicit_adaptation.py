"""Stage 4 - implicit-reasoning adaptation.

Two adapters sit on the same frozen LM. The teacher (the stage-3b adapter)
reads prompt + rationale, the student (a new adapter) reads the prompt only.
The student's last-token state is pulled towards the teacher's state and
feeds a class head, so at test time nothing has to be generated.
"""
import os
import warnings

import torch
import torch.nn.functional as F
import wandb
from peft import get_peft_model_state_dict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from sarcasm_distill import paths
from sarcasm_distill.builders import build_teacher_student_detector
from sarcasm_distill.datasets import PreferenceDataset, collate_records
from sarcasm_distill.detector import build_clip_inputs, load_clip_processor
from sarcasm_distill.options import (
    base_parser, preference_file, with_cnn_options, with_encoder_options, with_lora_options,
    with_lm_options, with_rationale_adapter, with_split_folder, with_training_options,
    with_upstream_weights,
)
from sarcasm_distill.runtime import configure_logging, fix_seed, pick_device, start_run_tracking, stop_run_tracking
from sarcasm_distill.training import build_adamw

warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io.image")

log = configure_logging(__name__)


def build_parser():
    parser = base_parser("Stage 4: implicit-reasoning adaptation of the student adapter")
    with_split_folder(parser)
    with_encoder_options(parser)
    with_cnn_options(parser)
    with_lm_options(parser)
    with_lora_options(parser)
    with_training_options(
        parser, epochs=5, batch_size=4, eval_batch_size=8, grad_accum=8, workers=4,
        weight_decay=0.01, warmup_ratio=0.1, save_dir=paths.stage_dir(4),
    )
    parser.add_argument("--student_lr", type=float, default=2e-4, help="learning rate of the LoRA adapter")
    parser.add_argument("--head_lr", type=float, default=2e-4, help="learning rate of the class head")
    parser.add_argument("--align_weight", type=float, default=1.0, help="weight of the state alignment loss")
    parser.add_argument("--train_preference_file", default=preference_file("train"))
    parser.add_argument("--valid_preference_file", default=preference_file("valid"))
    with_upstream_weights(parser, stage=4)
    with_rationale_adapter(parser)
    parser.add_argument("--teacher_adapter", default=paths.default_artifact("3b", paths.CRITIC_DIR),
                        help="frozen LoRA adapter trained in stage 3b")
    return parser


def teacher_student_states(detector, features, batch, device, max_len):
    """Last-token LM states of the teacher (prompt + rationale) and of the student (prompt only)."""
    reasoner = detector.reasoner
    reasoner.model.set_adapter(paths.TEACHER_ADAPTER)
    with torch.no_grad():
        teacher_texts = [f"{prompt} {rationale}" for prompt, rationale in zip(batch[5], batch[6])]
        teacher_states = reasoner.states_for_texts(features, teacher_texts, device, max_len)
    reasoner.model.set_adapter(paths.STUDENT_ADAPTER)
    student_states = reasoner.states_for_texts(features, batch[5], device, max_len)
    return (
        teacher_states.to(device, dtype=torch.float32),
        student_states.to(device, dtype=torch.float32),
    )


@torch.no_grad()
def evaluate(cfg, detector, head, device, valid_set, processor):
    detector.eval()
    head.eval()
    reasoner = detector.reasoner
    reasoner.model.set_adapter(paths.STUDENT_ADAPTER)  # inference goes through the student only

    loader = DataLoader(
        valid_set, batch_size=cfg.eval_batch_size, num_workers=cfg.workers,
        collate_fn=collate_records, shuffle=False,
    )
    all_predictions, all_labels = [], []
    for batch in tqdm(loader, desc="Validating"):
        clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
        features = detector.bridge_features(clip_inputs, batch)
        states = reasoner.states_for_texts(features, batch[5], device, cfg.lm_max_len)
        predictions = head(states.to(device, dtype=torch.float32)).argmax(dim=1)
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(batch[2])

    return (
        accuracy_score(all_labels, all_predictions),
        f1_score(all_labels, all_predictions, zero_division=0),
        precision_score(all_labels, all_predictions, zero_division=0),
        recall_score(all_labels, all_predictions, zero_division=0),
    )


def save_student(detector, head, save_dir):
    """Adapter weights and config of the student plus the class head."""
    reasoner = detector.reasoner
    adapter_dir = os.path.join(save_dir, paths.STUDENT_DIR)
    os.makedirs(adapter_dir, exist_ok=True)
    adapter_state = get_peft_model_state_dict(reasoner.model, adapter_name=paths.STUDENT_ADAPTER)
    torch.save(adapter_state, os.path.join(adapter_dir, "adapter_model.bin"))
    reasoner.model.peft_config[paths.STUDENT_ADAPTER].save_pretrained(adapter_dir)
    reasoner.tokenizer.save_pretrained(adapter_dir)
    torch.save(head.state_dict(), os.path.join(save_dir, paths.DECISION_HEAD))


def run(cfg, detector, head, device, train_set, valid_set, processor):
    os.makedirs(cfg.save_dir, exist_ok=True)
    loader = DataLoader(
        train_set, batch_size=cfg.batch_size, num_workers=cfg.workers, pin_memory=True,
        collate_fn=collate_records, shuffle=True,
    )
    total_steps = int(len(loader) * cfg.epochs / cfg.grad_accum)

    # perception network and bridge are frozen; only the student adapter and the head learn
    detector.lock_perception()
    for parameter in detector.bridge.parameters():
        parameter.requires_grad = False
    reasoner = detector.reasoner
    reasoner.model.set_adapter(paths.STUDENT_ADAPTER)
    student_params = [parameter for _, parameter in reasoner.named_parameters() if parameter.requires_grad]
    head_params = list(head.parameters())
    log.info("Trainable parameters (student adapter + head): {:,}".format(
        sum(parameter.numel() for parameter in student_params + head_params)))

    optimizer, scheduler = build_adamw(
        [{"params": student_params, "lr": cfg.student_lr}, {"params": head_params, "lr": cfg.head_lr}],
        weight_decay=cfg.weight_decay, warmup_ratio=cfg.warmup_ratio, total_steps=total_steps,
    )
    best_f1 = 0.0

    for epoch in trange(cfg.epochs, desc="Epoch"):
        detector.train()
        head.train()
        optimizer.zero_grad()
        loss_sum = accuracy_sum = 0.0
        steps = 0
        bar = tqdm(loader, desc="batches")

        for step, batch in enumerate(bar):
            targets = torch.tensor(batch[2]).to(device)
            clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)

            with torch.no_grad():
                features = detector.bridge_features(clip_inputs, batch)
            teacher_states, student_states = teacher_student_states(
                detector, features, batch, device, cfg.lm_max_len
            )

            logits = head(student_states)
            loss_cls = F.cross_entropy(logits, targets)
            # pull the student's state towards the teacher's (target similarity +1)
            target_sign = torch.ones(student_states.size(0), device=device)
            loss_align = F.cosine_embedding_loss(student_states, teacher_states, target_sign)

            loss = (loss_cls + cfg.align_weight * loss_align) / cfg.grad_accum
            loss.backward()
            loss_sum += loss.item() * cfg.grad_accum
            accuracy_sum += (logits.argmax(dim=1) == targets).float().mean().item()
            steps += 1
            bar.set_description(
                f"L: {loss.item() * cfg.grad_accum:.3f} "
                f"(Cls:{loss_cls.item():.3f}, Ali:{loss_align.item():.3f})"
            )

            if (step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(student_params + head_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        epoch_loss = loss_sum / max(steps, 1)
        epoch_accuracy = accuracy_sum / max(steps, 1)
        log.info(f"Epoch {epoch}: train loss = {epoch_loss:.4f}, train acc = {epoch_accuracy:.4f}")

        val_acc, val_f1, val_precision, val_recall = evaluate(cfg, detector, head, device, valid_set, processor)
        log.info(
            f"Epoch {epoch} validation: acc={val_acc:.4f}, F1={val_f1:.4f}, "
            f"prec={val_precision:.4f}, rec={val_recall:.4f}"
        )
        wandb.log({
            "train_loss": epoch_loss, "train_acc": epoch_accuracy,
            "val_acc": val_acc, "val_f1": val_f1, "val_prec": val_precision, "val_rec": val_recall,
            "epoch": epoch,
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_student(detector, head, cfg.save_dir)
            log.info(f"Saved the best model (F1={best_f1:.4f}) to {cfg.save_dir}")

        torch.cuda.empty_cache()

    log.info(f"Stage 4 finished. Best val F1: {best_f1:.4f}")


def main(argv=None):
    cfg = build_parser().parse_args(argv)
    fix_seed(cfg.seed)
    device = pick_device(cfg.gpus)
    start_run_tracking(f"stage4-implicit-align{cfg.align_weight}", vars(cfg))
    log.info(f"Training on device (isolated): {device} (physical GPU {cfg.gpus})")

    detector, head = build_teacher_student_detector(cfg, device)
    processor = load_clip_processor()

    log.info("Loading training data (the winning rationales are the teacher's input) ...")
    train_set = PreferenceDataset("train", cfg.split_dir, preference_file=cfg.train_preference_file, limit=cfg.limit)
    log.info("Loading validation data ...")
    valid_set = PreferenceDataset("valid", cfg.split_dir, preference_file=cfg.valid_preference_file, limit=cfg.limit)

    run(cfg, detector, head, device, train_set, valid_set, processor)
    stop_run_tracking()


if __name__ == "__main__":
    main()
