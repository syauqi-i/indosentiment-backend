
import os
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)
CORS(app)

MODEL_ID = os.environ.get(
    "MODEL_ID",
    "afiiwoi/indosentiment-model"
)

LABELS = {
    0: "Negatif",
    1: "Netral",
    2: "Positif"
}

torch.set_num_threads(1)
device = torch.device("cpu")

print("Memuat model IndoBERT:", MODEL_ID)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

model.to(device)
model.eval()


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "application": "IndoSentiment AI",
        "model": "IndoBERT",
        "status": "online"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify({"error": "Teks tidak boleh kosong"}), 400

    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )

        with torch.inference_mode():
            outputs = model(**inputs)
            probabilities = torch.softmax(
                outputs.logits, dim=-1
            )[0]

        prediction = int(probabilities.argmax().item())

        return jsonify({
            "text": text,
            "sentiment": LABELS[prediction],
            "confidence": round(
                probabilities[prediction].item() * 100, 2
            ),
            "scores": {
                LABELS[i]: round(
                    probabilities[i].item() * 100, 2
                )
                for i in range(3)
            }
        })

    except Exception:
        app.logger.exception("Prediction error")
        return jsonify({
            "error": "Gagal melakukan prediksi"
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000))
    )
