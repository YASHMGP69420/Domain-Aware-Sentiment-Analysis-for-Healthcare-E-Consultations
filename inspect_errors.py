import torch
import pandas as pd
from pathlib import Path
from transformers import BertTokenizer, AutoModelForSequenceClassification

model_path = "artifacts/models/uci_drug_review_biobert"
data_path = "data/processed/uci_drug_review/val.parquet"

labels = {0: "Negative", 1: "Neutral", 2: "Positive"}

tokenizer = BertTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(
    model_path, local_files_only=True
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

df = pd.read_parquet(data_path)
texts = df["text"].fillna("").astype(str).tolist()
actual = df["label"].astype(int).tolist()

predictions = []
confidences = []

for start in range(0, len(texts), 16):
    batch = texts[start:start + 16]
    inputs = tokenizer(
        batch, padding=True, truncation=True,
        max_length=128, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)

    predictions.extend(probabilities.argmax(dim=1).cpu().tolist())
    confidences.extend(probabilities.max(dim=1).values.cpu().tolist())

df["actual_sentiment"] = [labels[x] for x in actual]
df["predicted_sentiment"] = [labels[x] for x in predictions]
df["confidence"] = confidences

errors = df[df["label"] != predictions]
neutral_errors = errors[errors["label"] == 1]

output = Path("artifacts/reports/uci_drug_review_biobert")
errors.to_csv(output / "misclassified_reviews.csv", index=False)
neutral_errors.to_csv(output / "neutral_mistakes.csv", index=False)

print("Total incorrect predictions:", len(errors))
print("Incorrect neutral predictions:", len(neutral_errors))
print("\nExamples of incorrectly classified neutral reviews:")
print(neutral_errors[["text", "predicted_sentiment", "confidence"]].head(10).to_string(index=False))
print("\nSaved reports in:", output)
