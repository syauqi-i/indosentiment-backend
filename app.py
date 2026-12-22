from pathlib import Path
import io
import json

import pandas as pd
import torch
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)
app.secret_key = "ganti-dengan-secret-key-acak"
MODEL_DIR = Path("models/indobert-sentiment")
RESULTS_DIR = Path("results")
LABELS = {0: "Negatif", 1: "Netral", 2: "Positif"}
COLORS = {"Negatif": "#ef4444", "Netral": "#94a3b8", "Positif": "#22c55e"}

tokenizer = None
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_sentiment_model():
    global tokenizer, model
    if not (MODEL_DIR / "config.json").exists():
        return False
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()
    return True


MODEL_READY = load_sentiment_model()


def predict_sentiment(text):
    if not MODEL_READY or model is None:
        raise RuntimeError("Model belum tersedia. Jalankan train_model.py terlebih dahulu.")
    inputs = tokenizer(
        str(text), return_tensors="pt", truncation=True,
        max_length=128, padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    pred_id = int(torch.argmax(probs).item())
    return {
        "label": LABELS[pred_id],
        "confidence": round(float(probs[pred_id]) * 100, 2),
        "scores": {LABELS[i]: round(float(probs[i]) * 100, 2) for i in range(3)}
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    input_text = ""
    if request.method == "POST":
        input_text = request.form.get("text", "").strip()
        if not input_text:
            flash("Masukkan komentar terlebih dahulu.", "warning")
        elif not MODEL_READY:
            flash("Model belum dilatih. Jalankan train_model.py terlebih dahulu.", "warning")
        else:
            try:
                result = predict_sentiment(input_text)
            except Exception as exc:
                flash(f"Gagal melakukan prediksi: {exc}", "danger")
    return render_template(
        "index.html", result=result, input_text=input_text,
        model_ready=MODEL_READY, device=str(device)
    )


@app.route("/bulk", methods=["GET", "POST"])
def bulk():
    table = None
    summary = None
    if request.method == "POST":
        file = request.files.get("file")
        if not file or not file.filename:
            flash("Pilih file CSV terlebih dahulu.", "warning")
        elif not MODEL_READY:
            flash("Model belum dilatih. Jalankan train_model.py terlebih dahulu.", "warning")
        else:
            try:
                df = pd.read_csv(file)
                text_col = request.form.get("column") or (
                    "text" if "text" in df.columns else
                    "comment" if "comment" in df.columns else
                    "review" if "review" in df.columns else df.columns[0]
                )
                if text_col not in df.columns:
                    raise ValueError(f"Kolom '{text_col}' tidak ditemukan.")
                texts = df[text_col].fillna("").astype(str).tolist()
                outputs = [predict_sentiment(t) if t.strip() else
                           {"label": "Kosong", "confidence": 0, "scores": {}} for t in texts]
                df["predicted_sentiment"] = [x["label"] for x in outputs]
                df["confidence_percent"] = [x["confidence"] for x in outputs]
                RESULTS_DIR.mkdir(exist_ok=True)
                df.to_csv(RESULTS_DIR / "latest_bulk_predictions.csv", index=False)
                summary = df["predicted_sentiment"].value_counts().to_dict()
                table = df.head(100).to_html(classes="data-table", index=False, border=0)
            except Exception as exc:
                flash(f"Gagal memproses CSV: {exc}", "danger")
    return render_template("bulk.html", table=table, summary=summary, model_ready=MODEL_READY)


@app.route("/download")
def download():
    path = RESULTS_DIR / "latest_bulk_predictions.csv"
    if not path.exists():
        flash("Belum ada hasil analisis massal.", "warning")
        return redirect(url_for("bulk"))
    return send_file(path, as_attachment=True, download_name="hasil_analisis_sentimen.csv")


@app.route("/about")
def about():
    return render_template("about.html", model_ready=MODEL_READY)


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False
    )