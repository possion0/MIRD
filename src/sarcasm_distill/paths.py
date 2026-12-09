import os

# ------------------------------------------------------------------ inputs
DATASET_ROOT = "./MMSD2.0dataset/data"
IMAGE_FOLDER = "dataset_image"
CLIP_ENCODER = "./MMSD2.0-main/openai/clip-vit-base-patch32"
BERT_ENCODER = "./MMSD2.0-main/bert-base-uncased"


def image_path(image_id):
    """Picture belonging to one sample (``{id}.jpg``)."""
    return os.path.join(DATASET_ROOT, IMAGE_FOLDER, f"{image_id}.jpg")


MERGED_ADAPTER = "merged"      # stage-3a adapter, folded into the base weights
TEACHER_ADAPTER = "teacher"    # frozen stage-3b adapter in stage 4
STUDENT_ADAPTER = "student"    # trained in stage 4, the only one kept for inference

# --------------------------------------------------------------- artifacts
OUTPUT_ROOT = "../output_dir"
STAGE_FOLDERS = {
    1: "step1_perception",
    2: "step2_bridge",
    "3a": "step3a_rationale",
    "3b": "step3b_preference",
    4: "step4_implicit",
}

# stage 1
ENCODER_WEIGHTS = "encoder_best.pth"
# stage 2
BRIDGE_WEIGHTS = "bridge_best.pth"
BRIDGE_FINAL = "bridge_final.pth"
# stage 3a
BRIDGE_TUNED = "bridge_tuned.pth"
RATIONALE_DIR = "rationale_adapter"
RATIONALE_FINAL_DIR = "rationale_adapter_final"
RATIONALE_EPOCH_DIR = "rationale_adapter_epoch_{}"
BINARY_HEAD = "binary_head_best.pth"
BINARY_HEAD_FINAL = "binary_head_final.pth"
# stage 3b
CRITIC_DIR = "critic_adapter_best"
CRITIC_EPOCH_DIR = "critic_adapter_epoch_{}"
CRITIC_HEAD = "critic_head_best.pth"
BRIDGE_FROZEN = "bridge_frozen.pth"
# stage 4
STUDENT_DIR = "student_adapter_best"
DECISION_HEAD = "decision_head_best.pth"
# resumable state written after every epoch of stage 3a / 3b
RESUME_FILE = "ckpt_epoch_{}.pt"


def stage_dir(stage):
    """Default output folder of a stage."""
    return os.path.join(OUTPUT_ROOT, STAGE_FOLDERS[stage])


def default_artifact(stage, name):
    """Default location of an artifact produced by a stage."""
    return os.path.join(stage_dir(stage), name)


def resume_file(save_dir, epoch):
    return os.path.join(save_dir, RESUME_FILE.format(epoch))
