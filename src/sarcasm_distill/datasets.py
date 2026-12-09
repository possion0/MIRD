"""Datasets over the MMSD style JSON splits and the batch collation they share."""
import json
import logging
import os

from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

from .paths import DATASET_ROOT, image_path
from .packing import pad_image_batch
from .prompts import fallback_rationale, rationale_prompt, test_prompt

# A few pictures of the benchmark are stored slightly malformed; decode them anyway.
ImageFile.LOAD_TRUNCATED_IMAGES = True

log = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ResNet input pipeline. Every image becomes a square, so batching never pads in practice.
CNN_PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def collate_records(records):

    if not records:
        return {}
    texts, images, labels, ids, *rest = (list(column) for column in zip(*records))
    tensors = pad_image_batch([CNN_PREPROCESS(image) for image in images])
    return (texts, images, labels, ids, tensors, *rest)


class JsonSplitDataset(Dataset):

    def __init__(self):
        self.records = {}
        self.ids = []

    def _store(self, records):
        self.records = records
        self.ids = list(records)
        for image_id, record in records.items():
            record["image_path"] = image_path(image_id)
        return self

    def _annotation_file(self, split_dir, split):
        return os.path.join(DATASET_ROOT, split_dir, f"{split}.json")

    @staticmethod
    def _has_image(image_id):
        return os.path.isfile(image_path(image_id))

    def _load_image(self, image_id, rgb=False):
        image = Image.open(self.records[image_id]["image_path"])
        return image.convert("RGB") if rgb else image

    def __len__(self):
        return len(self.ids)


class LabelDataset(JsonSplitDataset):

    def __init__(self, split, split_dir="text_json_final", limit=None):
        super().__init__()
        self._store(self._read(split, split_dir, limit))

    def _read(self, split, split_dir, limit):
        records, kept = {}, 0
        for annotation in read_json(self._annotation_file(split_dir, split)):
            if split == "train" and limit is not None and kept >= limit:
                break
            image_id = annotation["image_id"]
            if not self._has_image(image_id):
                continue
            records[int(image_id)] = {"text": annotation["text"], "label": annotation["label"]}
            kept += 1
        return records

    def __getitem__(self, index):
        image_id = self.ids[index]
        record = self.records[image_id]
        return record["text"], self._load_image(image_id, rgb=True), record["label"], image_id


class RationaleDataset(JsonSplitDataset):


    def __init__(self, split, split_dir="text_json_final", rationale_file=None, limit=None):
        super().__init__()
        self.split = split
        self.split_dir = split_dir
        self.has_rationale = False
        self._store(self._read(split, split_dir, rationale_file, limit))

    def _select_file(self, split, split_dir, rationale_file):
        if rationale_file and os.path.exists(rationale_file):
            log.info(f"Loading rationale data from: {rationale_file}")
            return rationale_file, True
        default = os.path.join(DATASET_ROOT, split_dir, f"{split}_reasoning.json")
        if os.path.exists(default):
            log.info(f"Loading rationale data from: {default}")
            return default, True
        plain = os.path.join(DATASET_ROOT, split_dir, f"{split}.json")
        log.info(f"Rationale file not found, falling back to the plain split: {plain}")
        return plain, False

    def _read(self, split, split_dir, rationale_file, limit):
        source, self.has_rationale = self._select_file(split, split_dir, rationale_file)
        records, kept = {}, 0
        for annotation in read_json(source):
            if limit is not None and kept >= limit:
                break
            image_id = annotation["image_id"]
            if not self._has_image(image_id):
                continue
            record = {"text": annotation["text"], "label": annotation["label"]}
            if "reasoning" in annotation:
                record["rationale"] = annotation["reasoning"]
            elif "qwen_target_str" in annotation:
                record["rationale"] = annotation["qwen_target_str"]
            if "prompt" in annotation:
                record["prompt"] = annotation["prompt"]
            elif "qwen_input_ids" in annotation:
                record["prompt"] = annotation["qwen_input_ids"]
            records[int(image_id)] = record
            kept += 1
        log.info(f"Loaded {len(records)} samples, has_rationale={self.has_rationale}")
        return records

    def __getitem__(self, index):
        image_id = self.ids[index]
        record = self.records[image_id]
        text, label = record["text"], record["label"]
        rationale = record["rationale"] if "rationale" in record else fallback_rationale(label)
        prompt = record["prompt"] if "prompt" in record else rationale_prompt(text)
        return text, self._load_image(image_id), label, image_id, rationale, prompt


class PreferenceDataset(JsonSplitDataset):


    NEGATIVE_FIELDS = ("negative_reasoning_1", "negative_reasoning_2", "negative_reasoning_3")

    def __init__(self, split, split_dir="text_json_final", preference_file=None, limit=None):
        super().__init__()
        self._store(self._read(split, split_dir, preference_file, limit))

    def _read(self, split, split_dir, preference_file, limit):
        if preference_file and os.path.exists(preference_file):
            source = preference_file
        else:
            source = os.path.join(DATASET_ROOT, split_dir, f"{split}_reasoning_with_negatives.json")
        log.info(f"[preference data] loading from: {source}")

        records, kept = {}, 0
        for annotation in read_json(source):
            if limit is not None and kept >= limit:
                break
            image_id = annotation["image_id"]
            if not self._has_image(image_id):
                continue
            rationales = [annotation.get(field) for field in ("reasoning",) + self.NEGATIVE_FIELDS]
            if any(item is None for item in rationales):
                log.warning(f"Skipping {image_id}: missing reasoning fields.")
                continue
            text = annotation["text"]
            records[str(image_id)] = {
                "text": text,
                "label": annotation["label"],
                "prompt": annotation.get("prompt", test_prompt(text)),
                "rationale": rationales[0],
                "negatives": rationales[1:],
            }
            kept += 1
        log.info(f"[preference data] loaded {len(records)} samples with a winning and 3 defective rationales.")
        return records

    def __getitem__(self, index):
        image_id = self.ids[index]
        record = self.records[image_id]
        return (
            record["text"], self._load_image(image_id), record["label"], image_id,
            record["prompt"], record["rationale"], *record["negatives"],
        )


class InferenceDataset(JsonSplitDataset):
 
    def __init__(self, json_path, limit=None):
        super().__init__()
        self._store(self._read(json_path, limit))

    def _read(self, json_path, limit):
        records, kept = {}, 0
        for annotation in read_json(json_path):
            if limit is not None and kept >= limit:
                break
            image_id = annotation["image_id"]
            if not self._has_image(image_id):
                continue
            text = annotation["text"]
            records[str(image_id)] = {
                "text": text,
                "label": annotation["label"],
                "prompt": test_prompt(text),
            }
            kept += 1
        return records

    def __getitem__(self, index):
        image_id = self.ids[index]
        record = self.records[image_id]
        return record["text"], self._load_image(image_id, rgb=True), record["label"], image_id, record["prompt"]
