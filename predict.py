from transformers import pipeline

clf = pipeline("text-classification", model="model", tokenizer="model", device=0)

text = "Work from home. Earn $5000/week. No experience. Send bank details."
print(clf(text))
