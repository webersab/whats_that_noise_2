import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.model_selection import train_test_split

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

import shutil
from pathlib import Path

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = preds.reshape(-1, 2)

    # Inverse scale
    preds_orig = scaler.inverse_transform(preds)
    labels_orig = scaler.inverse_transform(labels)

    return {
        "fleiss_mae": mean_absolute_error(labels_orig[:,0], preds_orig[:,0]),
        "kripp_mae": mean_absolute_error(labels_orig[:,1], preds_orig[:,1]),
        "fleiss_r2": r2_score(labels_orig[:,0], preds_orig[:,0]),
        "kripp_r2": r2_score(labels_orig[:,1], preds_orig[:,1]),
    }


if __name__ == "__main__":
    df = pd.read_csv("crowd-enVent_with_fleiss_kappa_and_alpha.csv")

    #remove lines with duplicate text_id (keep the first occurrence)
    df = df.drop_duplicates(subset='text_id', keep='first').reset_index(drop=True)

    texts = df["hidden_emo_text"].astype(str).tolist()

    targets = df[["fleiss_kappa", "krippendorff_alpha"]].values

    scaler = StandardScaler()
    targets_scaled = scaler.fit_transform(targets)

    train_texts, val_texts, y_train, y_val = train_test_split(
    texts,
    targets_scaled,
    test_size=0.2,
    random_state=42
    )
    train_dataset = Dataset.from_dict({
        "text": train_texts,
        "labels": y_train.tolist()
    })

    val_dataset = Dataset.from_dict({
        "text": val_texts,
        "labels": y_val.tolist()
    })

    model_name = "microsoft/deberta-v3-base"

    cache_dir = "./hf_cache_clean"
    corrupt_model_dir = Path(cache_dir) / "models--microsoft--deberta-v3-base"

    # Remove corrupted cached files, then download clean tokenizer files
    if corrupt_model_dir.exists():
        shutil.rmtree(corrupt_model_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        force_download=True,
        cache_dir=cache_dir
    )

    train_dataset = train_dataset.map(tokenize, batched=True)
    val_dataset = val_dataset.map(tokenize, batched=True)

    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    val_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    problem_type="regression"
    )

    training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss"
    )

    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
    )

    trainer.train()

    results = trainer.evaluate()
    print(results)

    preds = trainer.predict(val_dataset)
    pred_scores_scaled = preds.predictions

    # Convert back to real agreement values
    pred_scores = scaler.inverse_transform(pred_scores_scaled)

    pred_scores[:5]

    fleiss_pred = pred_scores[:,0]
    kripp_pred = pred_scores[:,1]

    choose_kripp = kripp_pred > fleiss_pred

    true_labels = scaler.inverse_transform(y_val)

    true_choose_kripp = true_labels[:,1] > true_labels[:,0]

    accuracy = (choose_kripp == true_choose_kripp).mean()

    print("Schema selection accuracy:", accuracy)



