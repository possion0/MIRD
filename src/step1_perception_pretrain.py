"""Stage 1 - pre-train the perception network with a plain classification loss.

CLIP, BERT and a ResNet view of every post are fused into one vector that a
linear head classifies. BERT and the ResNet keep their weights; CLIP is
fine-tuned with a very small learning rate.
"""
import os

import torch
import wandb
from sklearn import metrics
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from sarcasm_distill import paths
from sarcasm_distill.datasets import LabelDataset, collate_records
from sarcasm_distill.detector import PerceptionNetwork, build_clip_inputs, load_clip_processor
from sarcasm_distill.options import base_parser, with_cnn_options, with_encoder_options, with_split_folder, with_training_options
from sarcasm_distill.runtime import configure_logging, fix_seed, pick_device, start_run_tracking, stop_run_tracking
from sarcasm_distill.training import build_adamw

log = configure_logging(__name__)


def build_parser():
    parser = base_parser("Stage 1: pre-train the multimodal perception network")
    with_split_folder(parser)
    with_encoder_options(parser)
    with_cnn_options(parser)
    with_training_options(
        parser, epochs=10, batch_size=32, eval_batch_size=32,
        weight_decay=0.05, warmup_ratio=0.2, save_dir=paths.stage_dir(1),
    )
    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate of the fusion blocks")
    parser.add_argument("--clip_lr", type=float, default=1e-6, help="learning rate of CLIP")
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    return parser


def build_optimizer(cfg, detector, total_steps):
    """Two learning rates: a tiny one for CLIP, ``--lr`` for every fusion block."""
    detector.freeze_extractors()
    extractors = (detector.clip, detector.bert, detector.cnn)
    extractor_ids = {id(parameter) for module in extractors for parameter in module.parameters()}
    fusion = [parameter for parameter in detector.parameters() if id(parameter) not in extractor_ids]
    return build_adamw(
        [{"params": fusion}, {"params": list(detector.clip.parameters()), "lr": cfg.clip_lr}],
        lr=cfg.lr, weight_decay=cfg.weight_decay, warmup_ratio=cfg.warmup_ratio, total_steps=total_steps,
    )


def evaluate(cfg, detector, device, dataset, processor):
    """Accuracy and macro-averaged F1 / precision / recall on one split."""
    loader = DataLoader(dataset, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collate_records)
    detector.eval()
    correct = total = 0
    all_targets = all_predictions = None
    with torch.no_grad():
        for batch in loader:
            clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
            targets = torch.tensor(batch[2]).to(device)
            _, scores = detector(clip_inputs, batch, labels=targets)
            predictions = torch.argmax(scores, -1)

            correct += (predictions == targets).sum().item()
            total += len(predictions)
            all_targets = targets if all_targets is None else torch.cat((all_targets, targets), dim=0)
            all_predictions = predictions if all_predictions is None else torch.cat((all_predictions, predictions), dim=0)

    accuracy = correct / total
    f1 = metrics.f1_score(all_targets.cpu(), all_predictions.cpu(), average="macro")
    precision = metrics.precision_score(all_targets.cpu(), all_predictions.cpu(), average="macro")
    recall = metrics.recall_score(all_targets.cpu(), all_predictions.cpu(), average="macro")
    return accuracy, f1, precision, recall


def run(cfg, detector, device, train_set, dev_set, test_set, processor):
    os.makedirs(cfg.save_dir, exist_ok=True)
    loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_records)
    optimizer, scheduler = build_optimizer(cfg, detector, int(len(loader) * cfg.epochs))

    best_acc, best_epoch = 0.0, 0
    for epoch in trange(cfg.epochs, desc="Epoch"):
        detector.train()
        loss_sum = steps = 0
        bar = tqdm(loader, desc="batches")
        for batch in bar:
            clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
            targets = torch.tensor(batch[2]).to(device)
            loss, _ = detector(clip_inputs, batch, labels=targets)

            loss_sum += loss.item()
            steps += 1
            bar.set_description(f"batches (loss={loss.item():.3f})")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(detector.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        train_loss = loss_sum / steps
        wandb.log({"train_loss": train_loss, "epoch": epoch})
        log.info(f"Epoch {epoch}: train_loss = {train_loss:.4f}")

        dev_acc, dev_f1, dev_precision, dev_recall = evaluate(cfg, detector, device, dev_set, processor)
        wandb.log({"dev_acc": dev_acc, "dev_f1": dev_f1, "dev_precision": dev_precision, "dev_recall": dev_recall})
        log.info(f"Epoch {epoch}: dev_acc={dev_acc:.4f}, dev_f1={dev_f1:.4f}")

        if dev_acc > best_acc:
            best_acc, best_epoch = dev_acc, epoch
            torch.save(detector.state_dict(), os.path.join(cfg.save_dir, paths.ENCODER_WEIGHTS))
            log.info(f"Saved the best encoder to {os.path.join(cfg.save_dir, paths.ENCODER_WEIGHTS)}")

            test_acc, test_f1, test_precision, test_recall = evaluate(cfg, detector, device, test_set, processor)
            wandb.log({"test_acc": test_acc, "test_f1": test_f1, "test_precision": test_precision, "test_recall": test_recall})
            log.info(f"Epoch {epoch}: test_acc={test_acc:.4f}, test_f1={test_f1:.4f}")

        torch.cuda.empty_cache()

    log.info(f"Stage 1 finished. Best epoch: {best_epoch}, best dev acc: {best_acc:.4f}")


def main(argv=None):
    cfg = build_parser().parse_args(argv)
    device = pick_device(cfg.gpus)
    fix_seed(cfg.seed)
    start_run_tracking("stage1-perception", vars(cfg))

    train_set = LabelDataset("train", cfg.split_dir, limit=cfg.limit)
    dev_set = LabelDataset("valid", cfg.split_dir)
    test_set = LabelDataset("test", cfg.split_dir)
    log.info(f"Train size: {len(train_set)}, dev size: {len(dev_set)}, test size: {len(test_set)}")

    processor = load_clip_processor()
    detector = PerceptionNetwork(cfg).to(device)

    log.info("Starting stage 1: perception pre-training ...")
    run(cfg, detector, device, train_set, dev_set, test_set, processor)
    stop_run_tracking()


if __name__ == "__main__":
    main()
