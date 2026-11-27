import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    BartTokenizer,
    BartForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
import re
import html

# cleans format constraints
def clean_job_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"#URL_[a-zA-Z0-9]+#", "[URL]", text)
    text = re.sub(r"#EMAIL_[a-zA-Z0-9]+#", "[EMAIL]", text)
    text = re.sub(r"#PHONE_[a-zA-Z0-9]+#", "[PHONE]", text)
    text = html.unescape(text)
    return re.sub(r'\s+', ' ', text).strip()

# Load + build text/label
df = pd.read_csv("./dataset/150x150_dataset.csv")
cols = ["title", "company_profile", "description", "requirements", "benefits"]

df["text"]  = df[cols].fillna("").agg(" ".join, axis=1)
df["text"] = df["text"].apply(clean_job_text)

df["label"] = df["fraudulent"].astype(int)
df = df[["text", "label"]]

train_df, val_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)

train_ds = Dataset.from_pandas(train_df, preserve_index=False)
val_ds   = Dataset.from_pandas(val_df, preserve_index=False)

# tokenizer
tok = BartTokenizer.from_pretrained("facebook/bart-base")

def tokenize(x):
    return tok(
        x["text"],
        padding="max_length",
        truncation=True,
        max_length=512,
    )

train_ds = train_ds.map(tokenize, batched=True)
val_ds   = val_ds.map(tokenize, batched=True)

# Drop only the string column; keep input_ids, attention_mask, label
train_ds = train_ds.remove_columns(["text"])
val_ds   = val_ds.remove_columns(["text"])

print("Train features:", train_ds.features)  # must include input_ids

# Model — explicit id2label so config is consistent
id2label = {0: "real", 1: "fraudulent"}
label2id = {"real": 0, "fraudulent": 1}

model = BartForSequenceClassification.from_pretrained(
    "facebook/bart-base",
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# ---Explicitly set the labels AFTER loading ---
model.config.id2label = {0: "real", 1: "fraudulent"}
model.config.label2id = {"real": 0, "fraudulent": 1}

# --- Turn on Gradient Checkpointing to save VRAM ---
model.gradient_checkpointing_enable()

# training
args = TrainingArguments(
    output_dir="model",
    num_train_epochs=20,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=2,
    fp16=True,
    optim="paged_adamw_8bit",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)

collator = DataCollatorWithPadding(tokenizer=tok)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3
        )
    ]
)

trainer.train()
trainer.save_model("model")
tok.save_pretrained("model")