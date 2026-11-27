
import pandas as pd
import torch
import gc

from transformers import (
    pipeline,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)

INPUT_CSV = "./dataset/test_cases_60.csv"
OUTPUT_CSV = "./dataset/test_case_60_results.csv"

# LOAD TEST DATASET

df = pd.read_csv(INPUT_CSV)

required_columns = ["job_id", "job_text", "label"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

# Add the two new columns
df["bartscore"] = None
df["explanation"] = None

print(f"Loaded {len(df)} test cases.")

# BART CLASSIFICATION

print("\nLoading BART...")

bart_clf = pipeline(
    "text-classification",
    model="model",
    tokenizer="model",
    device=0 if torch.cuda.is_available() else -1
)

print("\nRunning BART predictions...")

for index, row in df.iterrows():

    job_text = str(row["job_text"])

    if pd.isna(row["job_text"]) or not job_text.strip():
        print(f"Skipping empty job: {row['job_id']}")
        continue

    # Get scores for BOTH classes
    predictions = bart_clf(
        job_text,
        top_k=None,
        truncation=True,
        max_length=512
    )

    tokens = bart_clf.tokenizer(
        job_text,
        truncation=False
    )

    print(
        f"Job {row['job_id']}: "
        f"{len(tokens['input_ids'])} tokens before truncation"
    )

    # Handle possible nested output
    if predictions and isinstance(predictions[0], list):
        predictions = predictions[0]

    # Find the fraudulent class probability
    fraud_result = next(
        (
            result for result in predictions
            if "fraud" in result["label"].lower()
        ),
        None
    )

    if fraud_result is None:
        raise ValueError(
            f"Could not find fraudulent label for job {row['job_id']}. "
            f"Model returned: {predictions}"
        )

    fraud_score = fraud_result["score"]

    df.at[index, "bartscore"] = fraud_score

    print(
        f"Job {row['job_id']}: "
        f"Fraud probability = {fraud_score:.4f}"
    )

# Free BART GPU memory
del bart_clf
gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Save BART results before loading Qwen
df.to_csv(OUTPUT_CSV, index=False)

print("\nBART predictions completed.")

# LOAD QWEN

print("\nLoading Qwen...")

llm_name = "Qwen/Qwen2.5-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

llm = AutoModelForCausalLM.from_pretrained(
    llm_name,
    quantization_config=bnb_config,
    device_map="auto"
)

llm_tok = AutoTokenizer.from_pretrained(llm_name)
llm_tok.padding_side = "left"

if llm_tok.pad_token is None:
    llm_tok.pad_token = llm_tok.eos_token

# QWEN EXPLANATIONS

print("\nGenerating Qwen explanations...")

for index, row in df.iterrows():

    job_text = str(row["job_text"])

    if pd.isna(row["job_text"]) or not job_text.strip():
        continue

    fraud_score = float(row["bartscore"])

    if pd.isna(row["bartscore"]):
        continue

    bart_prediction = (
        "fraudulent" if fraud_score >= 0.50 else "real"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a job posting analysis assistant. "
                "Analyze only evidence explicitly present in the supplied "
                "job posting. Never invent details, quotes, salaries, "
                "requirements, or missing information. "
                "Do not claim to know BART's internal reasoning. "
                "If there are no clear warning signs, say so. "
                "Be factual and concise."
            )
        },
        {
            "role": "user",
            "content": (
                f"BART classified this job posting as: {bart_prediction}.\n"
                f"BART fraud probability: {fraud_score:.2%}.\n\n"
                f"Job posting:\n{job_text}\n\n"
                "Write a 3-4 sentence explanation analyzing the posting. "
                "Identify potential fraud indicators only when supported "
                "by the text. Also mention relevant legitimate details "
                "when present. Do not assume that BART's prediction is "
                "necessarily correct. Do not invent evidence."
            )
        }
    ]

    prompt = llm_tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = llm_tok(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to("cuda" if torch.cuda.is_available() else llm.device)

    with torch.no_grad():

        output = llm.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=llm_tok.pad_token_id
        )

    # Decode only newly generated tokens
    new_tokens = output[0][inputs["input_ids"].shape[1]:]

    explanation = llm_tok.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()

    df.at[index, "explanation"] = explanation

    # Save after every job in case the process is interrupted
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nJob {row['job_id']} completed.")
    print(explanation)
    print("-" * 60)

    del inputs, output, new_tokens

df.to_csv(OUTPUT_CSV, index=False)

print("\n------------------------------------------")
print("ALL TEST CASES COMPLETED")
print("------------------------------------------")
print(f"Results saved to: {OUTPUT_CSV}")
print(f"Total test cases: {len(df)}")
