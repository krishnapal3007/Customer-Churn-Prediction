"""Flask web server for ChurnGuard AI (Customer Churn Prediction)."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from churn_engine import ChurnEngine


app = Flask(__name__)
engine = ChurnEngine(base_dir=".")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/info", methods=["GET"])
def info():
    return jsonify(engine.get_info())


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(engine.predict(data))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002, debug=True, use_reloader=False)
