from datasets import Dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)

from dataclasses import dataclass
from typing import Any, Dict, List, Union

import evaluate
import pandas as pd
import torch
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# =========================
# LOAD METADATA
# =========================

df = pd.read_csv("metadata.csv")

df = df.dropna()

df["audio_path"] = df["audio_path"].astype(str)
df["text"] = df["text"].astype(str)

print("\nDataset Loaded")
print(f"Total Samples: {len(df)}")


# =========================
# CREATE DATASET
# =========================

dataset = Dataset.from_dict({
    "audio": df["audio_path"].tolist(),
    "text": df["text"].tolist()
})

dataset = dataset.cast_column(
    "audio",
    Audio(sampling_rate=16000)
)


# =========================
# TRAIN / VAL SPLIT
# =========================

split = dataset.train_test_split(
    test_size=0.1,
    seed=42
)

train_ds = split["train"]
val_ds   = split["test"]

print(f"Train Size: {len(train_ds)}")
print(f"Val Size  : {len(val_ds)}")


# =========================
# LOAD MODEL
# =========================

MODEL_ID = "openai/whisper-small"

processor = WhisperProcessor.from_pretrained(
    MODEL_ID
)

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_ID
)

model.config.forced_decoder_ids = None
model.config.suppress_tokens = []

print("\nModel Loaded")


# =========================
# PREPROCESSING
# =========================

def prepare_dataset(batch):

    audio = batch["audio"]

    input_features = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    labels = processor.tokenizer(
        batch["text"]
    ).input_ids

    return {
        "input_features": input_features,
        "labels": labels
    }


print("\nProcessing Training Set...")

train_ds = train_ds.map(
    prepare_dataset,
    remove_columns=train_ds.column_names
)

print("\nProcessing Validation Set...")

val_ds = val_ds.map(
    prepare_dataset,
    remove_columns=val_ds.column_names
)


# =========================
# DATA COLLATOR
# =========================

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:

    processor: Any

    def __call__(
        self,
        features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:

        input_features = [
            {
                "input_features":
                torch.tensor(f["input_features"])
            }
            for f in features
        ]

        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt"
        )

        label_features = [
            {"input_ids": f["labels"]}
            for f in features
        ]

        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1),
            -100
        )

        if (
            labels[:, 0]
            ==
            self.processor.tokenizer.bos_token_id
        ).all().cpu().item():

            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor
)


# =========================
# WER METRIC
# =========================

wer_metric = evaluate.load("wer")


def compute_metrics(pred):

    pred_ids  = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = (
        processor.tokenizer.pad_token_id
    )

    pred_str = processor.tokenizer.batch_decode(
        pred_ids,
        skip_special_tokens=True
    )

    label_str = processor.tokenizer.batch_decode(
        label_ids,
        skip_special_tokens=True
    )

    wer = 100 * wer_metric.compute(
        predictions=pred_str,
        references=label_str
    )

    return {
        "wer": round(wer, 2)
    }


# =========================
# TRAINING ARGS
# =========================

training_args = Seq2SeqTrainingArguments(

    output_dir="./checkpoints",

    num_train_epochs=3,

    per_device_train_batch_size=2,

    per_device_eval_batch_size=2,

    gradient_accumulation_steps=2,

    learning_rate=1e-5,

    warmup_steps=100,

    fp16=True,

    evaluation_strategy="steps",

    eval_steps=100,

    save_steps=100,

    logging_steps=25,

    save_total_limit=3,

    predict_with_generate=True,

    generation_max_length=128,

    load_best_model_at_end=True,

    metric_for_best_model="wer",

    greater_is_better=False,

    report_to="none"
)


# =========================
# TRAINER
# =========================

trainer = Seq2SeqTrainer(

    model=model,

    args=training_args,

    train_dataset=train_ds,

    eval_dataset=val_ds,

    data_collator=data_collator,

    compute_metrics=compute_metrics,

    tokenizer=processor.feature_extractor
)


# =========================
# START TRAINING
# =========================

print("\nStarting Training...\n")

trainer.train()


# =========================
# SAVE MODEL
# =========================

model.save_pretrained(
    "./final_model"
)

processor.save_pretrained(
    "./final_model"
)

print("\nTraining Complete!")