
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
import pandas as pd
import io
import os
from modeling import prepare_and_train, predict_and_format_results

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "dev-secret-key")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        flash("No file part", "danger")
        return redirect(url_for("index"))
    file = request.files["file"]
    if file.filename == "":
        flash("No selected file", "danger")
        return redirect(url_for("index"))
    try:
        data = pd.read_csv(file)
    except Exception as e:
        flash(f"Could not read CSV file: {e}", "danger")
        return redirect(url_for("index"))

    # Prepare, train model, and get predictions
    try:
        model, X_val, y_val = prepare_and_train(data, target_type="high_rating", retrain=True)
        results_df = predict_and_format_results(model, data)
    except Exception as e:
        flash(f"Error during training/prediction: {e}", "danger")
        return redirect(url_for("index"))

    # Show results page
    # Convert top 5 to dict for display
    top5 = results_df.sort_values("prob_high_rating", ascending=False).head(5)
    return render_template("results.html", tables=[results_df.head(200).to_html(classes='table table-striped', index=False, justify='left')], top5=top5.to_dict(orient='records'))

@app.route('/download-sample')
def download_sample():
    sample_path = os.path.join(os.path.dirname(__file__), 'sample_data', 'sample_head.csv')
    if os.path.exists(sample_path):
        return send_file(sample_path, as_attachment=True)
    else:
        flash("Sample file not found.", "warning")
        return redirect(url_for("index"))

if __name__ == '__main__':
    # For simple local use
    app.run(host='0.0.0.0', port=5000, debug=True)
