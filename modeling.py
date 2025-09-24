
import pandas as pd
import numpy as np
import re
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def parse_price(x):
    if pd.isna(x):
        return np.nan
    s = str(x)
    # try to extract numeric value
    m = re.search(r'[-+]?[0-9]*\.?[0-9]+', s.replace(',',''))
    if m:
        try:
            return float(m.group(0))
        except:
            return np.nan
    return np.nan

def parse_float(x):
    try:
        return float(x)
    except:
        try:
            s = str(x)
            m = re.search(r'[-+]?[0-9]*\.?[0-9]+', s.replace(',',''))
            if m:
                return float(m.group(0))
        except:
            return np.nan
    return np.nan

def clean_dataframe(df):
    df = df.copy()
    # Ensure columns expected exist
    for col in ['salePrice', 'rating', 'reviewCount', 'name', 'brandName', 'nodeName']:
        if col not in df.columns:
            df[col] = np.nan

    df['salePrice_clean'] = df['salePrice'].apply(parse_price)
    df['rating_clean'] = df['rating'].apply(parse_float)
    df['reviewCount_clean'] = df['reviewCount'].apply(parse_float)

    # Basic text cleanup for names
    df['name_clean'] = df['name'].astype(str).str.strip().replace({'nan': None})
    df['brandName'] = df['brandName'].astype('string').str.strip().replace({'nan': None})

    return df

def prepare_and_train(df, target_type='high_rating', retrain=True):
    """Cleans dataframe, creates target and trains a GradientBoostingClassifier.
    target_type: 'high_rating' (rating >= 4.0) currently supported.
    Returns trained model and validation split for metrics if needed.
    """
    dfc = clean_dataframe(df)
    # define target for high rating
    if target_type == 'high_rating':
        # threshold can be adjusted; default 4.0
        dfc['target'] = (dfc['rating_clean'] >= 4.0).astype(int)
    else:
        raise ValueError('Unsupported target_type: ' + str(target_type))

    # select features - basic ones to keep training fast
    feature_cols = ['salePrice_clean', 'reviewCount_clean']
    X = dfc[feature_cols].copy()
    y = dfc['target'].copy()

    # simple imputation: replace NaN with median per column
    for c in X.columns:
        if X[c].isnull().all():
            X[c] = 0.0
        else:
            X[c] = X[c].fillna(X[c].median())

    # split for validation but we still train on full data per user's request (train every time)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if y.nunique()>1 else None)

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('gb', GradientBoostingClassifier(random_state=42))
    ])

    model.fit(X_train, y_train)
    return model, X_val, y_val

def predict_and_format_results(model, original_df):
    dfc = clean_dataframe(original_df)
    feature_cols = ['salePrice_clean', 'reviewCount_clean']
    X = dfc[feature_cols].copy()
    for c in X.columns:
        if X[c].isnull().all():
            X[c] = 0.0
        else:
            X[c] = X[c].fillna(X[c].median())

    probs = model.predict_proba(X)[:,1] if hasattr(model, 'predict_proba') else model.predict(X)
    dfc['prob_high_rating'] = probs
    dfc['pred_high_rating'] = (dfc['prob_high_rating'] >= 0.5).astype(int)
    # Keep useful columns to display
    out = dfc[['name_clean', 'brandName', 'nodeName', 'salePrice_clean', 'rating_clean', 'reviewCount_clean', 'prob_high_rating', 'pred_high_rating']].copy()
    out = out.rename(columns={
        'name_clean': 'name',
        'salePrice_clean': 'sale_price',
        'rating_clean': 'rating',
        'reviewCount_clean': 'review_count'
    })
    # sort by probability descending for UI
    out = out.sort_values('prob_high_rating', ascending=False).reset_index(drop=True)
    # limit and round
    out['prob_high_rating'] = out['prob_high_rating'].round(3)
    return out
