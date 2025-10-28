import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from preprocess import (
    load_csv, create_lag_features, create_rolling_features,
    define_outbreak, build_preprocessor, cluster_regions
)

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else None
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    if y_proba is not None:
        auc = roc_auc_score(y_test, y_proba)
        print(f"AUC-ROC: {auc:.4f}")

def main(args):
    df = load_csv(args.data_path)
    # Ensure you have a 'date' column parseable; adjust as necessary
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    # Example columns - adjust for your dataset:
    group_col = args.group_col  # e.g., 'region'
    cases_col = args.cases_col  # e.g., 'cases'
    numeric_cols = args.numeric_cols.split(',') if args.numeric_cols else []
    categorical_cols = args.categorical_cols.split(',') if args.categorical_cols else []
    # Feature engineering
    df = create_lag_features(df, group_col, cases_col, lags=(1,2,3))
    for col in args.rolling_cols.split(',') if args.rolling_cols else []:
        df = create_rolling_features(df, group_col, col, window=int(args.rolling_window))
    df = define_outbreak(df, group_col, cases_col=cases_col, percentile=float(args.percentile))
    # Drop rows with NA from lagging
    df = df.dropna().reset_index(drop=True)
    # Clustering as extra feature
    cluster_features = args.cluster_features.split(',') if args.cluster_features else numeric_cols
    labels, kmeans, scaler = cluster_regions(df, cluster_features, n_clusters=int(args.n_clusters))
    df['cluster'] = labels.astype(str)  # treat as categorical
    categorical_cols = list(set(categorical_cols + ['cluster']))
    # Prepare X, y
    y = df['outbreak']
    X = df[numeric_cols + categorical_cols]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=float(args.test_size), random_state=42, stratify=y)
    # Baseline model
    pipe_lr = Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    pipe_lr.fit(X_train, y_train)
    print("\n=== Logistic Regression (Baseline) ===")
    evaluate_model(pipe_lr, X_test, y_test)
    # Advanced model with GridSearch
    pipe_rf = Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(random_state=42))
    ])
    param_grid = {
        'clf__n_estimators': [100, 200],
        'clf__max_depth': [5, 10, None],
        'clf__min_samples_split': [2, 5]
    }
    gs = GridSearchCV(pipe_rf, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    print("\n=== Random Forest (Best) ===")
    print("Best params:", gs.best_params_)
    best = gs.best_estimator_
    evaluate_model(best, X_test, y_test)
    # Save model and preprocessing objects
    joblib.dump(best, args.model_out)
    joblib.dump(kmeans, args.kmeans_out)
    joblib.dump(scaler, args.scaler_out)
    print(f"Saved model to {args.model_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', required=True, help='CSV dataset path')
    parser.add_argument('--group_col', default='region', help='Column for grouping/region')
    parser.add_argument('--cases_col', default='cases', help='Column with case counts')
    parser.add_argument('--numeric_cols', default='temperature,precipitation,pop_density', help='Comma-separated numeric features')
    parser.add_argument('--categorical_cols', default='region', help='Comma-separated categorical features')
    parser.add_argument('--rolling_cols', default='temperature', help='Comma-separated cols for rolling averages')
    parser.add_argument('--rolling_window', default=4, help='Rolling window size')
    parser.add_argument('--percentile', default=90, help='Percentile threshold for outbreak definition')
    parser.add_argument('--test_size', default=0.2, help='Test set fraction')
    parser.add_argument('--cluster_features', default='', help='Comma-separated features to use for clustering')
    parser.add_argument('--n_clusters', default=4, help='Number of clusters')
    parser.add_argument('--model_out', default='model.joblib', help='Output path for trained model')
    parser.add_argument('--kmeans_out', default='kmeans.joblib', help='Saved kmeans')
    parser.add_argument('--scaler_out', default='scaler.joblib', help='Saved scaler used for clustering')
    args = parser.parse_args()
    main(args)