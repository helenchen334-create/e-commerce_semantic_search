from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "sohan-ai/sentiment-analysis-model-amazon-reviews"
TOKENIZER_NAME = "distilbert-base-uncased"

print("Downloading tokenizer (distilbert-base-uncased)...")
tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

print(f"Downloading model ({MODEL_NAME})...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

print("✅ Model + tokenizer downloaded and cached.")
