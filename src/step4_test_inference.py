"""Test-time inference of the stage-4 detector.

The student adapter reads the prompt only and the decision head classifies
from its last-token state - no rationale is generated.
"""
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from sarcasm_distill import paths
from sarcasm_distill.builders import build_student_detector
from sarcasm_distill.datasets import InferenceDataset, collate_records
from sarcasm_distill.detector import build_clip_inputs, load_clip_processor
from sarcasm_distill.options import (
    base_parser, test_file, with_cnn_options, with_encoder_options, with_lm_options,
    with_rationale_adapter, with_upstream_weights,
)
from sarcasm_distill.runtime import configure_logging, pick_device

log = configure_logging(__name__)


def build_parser():
    parser = base_parser("Inference: evaluate the stage-4 detector on a test split", with_seed=False)
    with_encoder_options(parser)
    with_cnn_options(parser)
    with_lm_options(parser)
    with_upstream_weights(parser, stage="test")
    with_rationale_adapter(parser)
    parser.add_argument("--student_adapter", default=paths.default_artifact(4, paths.STUDENT_DIR),
                        help="LoRA adapter trained in stage 4")
    parser.add_argument("--decision_head", default=paths.default_artifact(4, paths.DECISION_HEAD),
                        help="class head trained in stage 4")
    parser.add_argument("--test_file", default=test_file())
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    return parser


@torch.no_grad()
def predict(cfg, detector, head, device, test_set, processor):
    loader = DataLoader(
        test_set, batch_size=cfg.batch_size, num_workers=cfg.workers,
        collate_fn=collate_records, shuffle=False,
    )
    all_predictions, all_labels = [], []

    log.info("Starting prediction ...")
    for batch in tqdm(loader, desc="Predicting"):
        clip_inputs = build_clip_inputs(processor, batch, cfg.clip_text_len, device)
        features = detector.bridge_features(clip_inputs, batch)
        states = detector.reasoner.states_for_texts(features, batch[5], device, cfg.lm_max_len)
        predictions = head(states.to(device, dtype=torch.float32)).argmax(dim=1)
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(batch[2])

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, zero_division=0)
    recall = recall_score(all_labels, all_predictions, zero_division=0)
    f1 = f1_score(all_labels, all_predictions, zero_division=0)

    log.info("====================================")
    log.info("Results on the test set:")
    log.info(f"Accuracy:  {accuracy:.4f}")
    log.info(f"Precision: {precision:.4f}")
    log.info(f"Recall:    {recall:.4f}")
    log.info(f"F1 score:  {f1:.4f}")
    log.info("====================================")


def main(argv=None):
    cfg = build_parser().parse_args(argv)
    device = pick_device(cfg.gpus)
    log.info(f"Running inference on device (isolated): {device} (physical GPU {cfg.gpus})")

    detector, head = build_student_detector(cfg, device)
    processor = load_clip_processor()

    log.info(f"Loading the test set from {cfg.test_file} ...")
    test_set = InferenceDataset(cfg.test_file, limit=cfg.limit)

    predict(cfg, detector, head, device, test_set, processor)


if __name__ == "__main__":
    main()
