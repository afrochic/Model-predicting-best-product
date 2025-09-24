
# Flask Amazon High-Rating Predictor (Train on Upload)

This Flask app trains a Gradient Boosting classifier on every CSV upload and predicts whether a product will have **rating >= 4.0** (i.e., "perform well").

## Features
- Upload CSV (expects columns like `salePrice`, `rating`, `reviewCount`, `name`, `brandName`)
- Lightweight cleaning and numeric extraction for price/rating/review counts
- Trains on upload (fresh model each time)
- Shows top predictions and a results table
- Simple, clean Bootstrap UI

## Run locally
```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate       # Windows PowerShell
pip install -r requirements.txt
python3 app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Notes & next steps
- The model currently uses `salePrice` and `reviewCount` as features. Improve by adding brand/category, text embeddings, or image signals.
- If your CSV uses different column names, rename or adapt `modeling.py`.
- For production, persist models instead of retraining on each request, and use a proper WSGI server.
