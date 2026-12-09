"""Command line options, assembled from groups shared by the entry scripts."""
import argparse

from . import paths

SPLIT_FOLDER = "text_json_final"


def str2bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in ("1", "true", "t", "yes", "y"):
        return True
    if normalized in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def base_parser(description, with_seed=True):
    """``--gpus`` for every script; ``--seed`` only where the run is seeded (not inference)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--gpus", default="0", help='GPU id(s) to expose, e.g. "0" or "0,1,2,3"')
    if with_seed:
        parser.add_argument("--seed", type=int, default=42)
    return parser


def with_split_folder(parser):
    parser.add_argument("--split_dir", default=SPLIT_FOLDER, help="folder holding the split JSON files")
    return parser


def with_encoder_options(parser):
    """Shape of the perception network."""
    parser.add_argument("--plain_linear", type=str2bool, default=False,
                        help="plain linear layers instead of linear + dropout + GELU after CLIP")
    parser.add_argument("--clip_text_dim", type=int, default=512)
    parser.add_argument("--fuse_dim", type=int, default=768)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--bert_layers", type=int, default=3)
    parser.add_argument("--clip_text_len", type=int, default=77)
    parser.add_argument("--dropout", type=float, default=0.1)
    return parser


def with_cnn_options(parser):
    """ResNet backbone and its position encodings."""
    parser.add_argument("--cnn", default="resnet50", help="torchvision ResNet variant")
    parser.add_argument("--cnn_lr", type=float, default=1e-5, help="non-zero values unfreeze the last three stages")
    parser.add_argument("--cnn_dilated", action="store_true", help="dilated convolutions in the last stage")
    parser.add_argument("--pe_kind", default="sine", choices=["sine", "v2", "learned", "v3"])
    parser.add_argument("--pe_dim", type=int, default=256, help="width of the position encodings")
    parser.add_argument("--pe_all_stages", action="store_true", help="return every ResNet stage, not only the last")
    return parser


def with_lm_options(parser):
    parser.add_argument("--lm_path", default="", help="local Qwen2.5 checkpoint")
    parser.add_argument("--lm_max_len", type=int, default=512)
    return parser


def with_lora_options(parser):
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    return parser


def with_training_options(parser, *, epochs, batch_size, weight_decay, warmup_ratio, save_dir,
                          eval_batch_size=None, grad_accum=None, workers=None):
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch_size", type=int, default=batch_size)
    if eval_batch_size is not None:
        parser.add_argument("--eval_batch_size", type=int, default=eval_batch_size)
    if grad_accum is not None:
        parser.add_argument("--grad_accum", type=int, default=grad_accum)
    if workers is not None:
        parser.add_argument("--workers", type=int, default=workers)
    parser.add_argument("--weight_decay", type=float, default=weight_decay)
    parser.add_argument("--warmup_ratio", type=float, default=warmup_ratio)
    parser.add_argument("--save_dir", default=save_dir)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training samples")
    return parser


def with_upstream_weights(parser, stage):
    """Weights produced by stage 1 and, from stage 3a on, by stage 2 as well."""
    parser.add_argument("--encoder_weights", default=paths.default_artifact(1, paths.ENCODER_WEIGHTS))
    if stage in ("3a", "3b", 4, "test"):
        parser.add_argument("--bridge_weights", default=paths.default_artifact(2, paths.BRIDGE_WEIGHTS))
    return parser


def with_rationale_adapter(parser):
    parser.add_argument("--rationale_adapter", default=paths.default_artifact("3a", paths.RATIONALE_DIR),
                        help="LoRA adapter trained in stage 3a")
    return parser


def preference_file(split):
    """Default location of the preference data of a split."""
    return f"{paths.DATASET_ROOT}/{SPLIT_FOLDER}/{split}_reasoning_with_negatives.json"


def test_file():
    """Default location of the test annotations."""
    return f"{paths.DATASET_ROOT}/{SPLIT_FOLDER}/test.json"
