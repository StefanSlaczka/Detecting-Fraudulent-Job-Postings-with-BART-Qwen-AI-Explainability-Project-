import pandas as pd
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

#Load + build text/label
df1 = pd.read_csv("./dataset/150x150_dataset.csv")
df2 = pd.read_csv("./dataset/orginal_full_fake_job_postings.csv")

print("df1 shape:", df1.shape)
print("df2 shape:", df2.shape)

# Which job_ids are already used in training?
used_ids = set(df1["job_id"].astype(str))

# Rows in df2 that are NOT in df1
df2_unseen = df2[~df2["job_id"].astype(str).isin(used_ids)]
print("df2 rows unseen by df1:", len(df2_unseen))

# Sample 30 fraudulent + 30 legit from the unseen pool
fraud_pool  = df2_unseen[df2_unseen["fraudulent"] == 1]
legit_pool  = df2_unseen[df2_unseen["fraudulent"] == 0]
print("unseen fraud pool:", len(fraud_pool), "| unsee`n legit pool:", len(legit_pool))

assert len(fraud_pool) >= 30, "Not enough unseen fraudulent rows"
assert len(legit_pool) >= 30, "Not enough unseen legitimate rows"

fraud_sample = fraud_pool.sample(30, random_state=42)
legit_sample = legit_pool.sample(30, random_state=42)

test_df = pd.concat([fraud_sample, legit_sample]).sample(frac=1, random_state=42).reset_index(drop=True)

# Build job_text from the same columns used at train time
cols = ["title", "company_profile", "description", "requirements", "benefits"]
test_df["job_text"] = test_df[cols].fillna("").agg(" ".join, axis=1)
test_df["job_text"] = test_df["job_text"].apply(clean_job_text)
test_df["label"]    = test_df["fraudulent"].astype(int)

# Keep only what explain.py needs, plus job_id for traceability
out = test_df[["job_id", "job_text", "label"]]
out.to_csv("./dataset/test_cases_60.csv", index=False)

print(f"✅ Saved {len(out)} rows → ./dataset/test_60.csv")
print(out["label"].value_counts())