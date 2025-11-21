import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
from preprocess import load_dataset, add_effectiveness, encode_features

def train_model():
    print("📌 Loading dataset...")
    df = load_dataset("study_break_effectiveness_dataset.csv")
    
    print("📌 Adding effectiveness column...")
    df = add_effectiveness(df)
    
    print("📌 Encoding categorical columns...")
    df_encoded = encode_features(df)

    X = df_encoded.drop("effectiveness", axis=1)
    y = df_encoded["effectiveness"]

    print("📌 Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("📌 Training RandomForest model...")
    model = RandomForestRegressor(n_estimators=250, random_state=42)
    model.fit(X_train, y_train)

    print("📌 Evaluating model...")
    mse = mean_squared_error(y_test, model.predict(X_test))
    print("🔹 Model MSE:", mse)

    print("📌 Saving model to model.pkl...")
    joblib.dump((model, X.columns.tolist()), "model.pkl")

    print("✅ Model training complete! model.pkl created.")

if __name__ == "__main__":
    train_model()
