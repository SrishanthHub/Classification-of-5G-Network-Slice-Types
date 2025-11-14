# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

st.set_page_config(page_title="DeepSlice Classifier", layout="wide")
st.title("🧠 DeepSlice Classification Dashboard")
st.write("A safe and leak-free Decision Tree classifier with explainability and prediction features.")

RANDOM_STATE = 42

# Initialize session state
if "model" not in st.session_state:
    st.session_state.model = None
if "encoders" not in st.session_state:
    st.session_state.encoders = None
if "target_encoder" not in st.session_state:
    st.session_state.target_encoder = None
if "feature_columns" not in st.session_state:
    st.session_state.feature_columns = None
if "categorical_cols" not in st.session_state:
    st.session_state.categorical_cols = None

# ---------------------------------
# Upload Dataset
# ---------------------------------
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV)", type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"✅ File uploaded! Shape: {df.shape}")
    st.dataframe(df.head())

    # Drop unwanted column
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        st.info("Dropped 'Unnamed: 0' column")

    # Check target
    if 'slice Type' not in df.columns:
        st.error("❌ Missing required column: 'slice Type'")
        st.stop()

    # ---------------------------------
    # Remove perfect predictors
    # ---------------------------------
    def perfect_predictors(df, target='slice Type'):
        perfect = []
        for col in df.columns:
            if col == target:
                continue
            if df.groupby(col)[target].nunique().max() == 1:
                perfect.append(col)
        return perfect

    perfect_cols = perfect_predictors(df)
    if perfect_cols:
        st.warning(f"⚠️ Removed perfect predictors: {perfect_cols}")
        df = df.drop(columns=perfect_cols)

    # ---------------------------------
    # Encode categorical features
    # ---------------------------------
    categorical_cols = [
        col for col in df.select_dtypes(include=['object', 'category']).columns
        if col != 'slice Type'
    ]

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    target_le = LabelEncoder()
    df['slice Type'] = target_le.fit_transform(df['slice Type'])
    label_encoders['slice Type'] = target_le

    # ---------------------------------
    # Prepare features and target
    # ---------------------------------
    remove_cols = ['Packet delay', 'Packet Loss Rate', 'GBR', 'Unnamed: 0']
    remove_cols = [c for c in remove_cols if c in df.columns]

    X = df.drop(columns=['slice Type'] + remove_cols)
    y = df['slice Type']

    # ---------------------------------
    # Train-Test Split
    # ---------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # ---------------------------------
    # Train Model
    # ---------------------------------
    if st.button("🚀 Train Decision Tree Model"):
        clf = DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            max_depth=5,
            min_samples_split=15,
            min_samples_leaf=8
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        st.metric("Accuracy", f"{acc:.4f}")

        st.subheader("📊 Classification Report")
        st.text(classification_report(y_test, y_pred, zero_division=0))

        st.subheader("📈 Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        st.dataframe(pd.DataFrame(
            cm,
            index=[f"True {c}" for c in target_le.classes_],
            columns=[f"Pred {c}" for c in target_le.classes_]
        ))

        st.subheader("🔥 Feature Importances")
        fi = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
        st.bar_chart(fi.head(10))

        st.subheader("🌳 Decision Tree Visualization")
        fig, ax = plt.subplots(figsize=(16, 8))
        plot_tree(clf, feature_names=X.columns,
                  class_names=[str(c) for c in target_le.classes_],
                  filled=True, rounded=True, fontsize=8, ax=ax)
        st.pyplot(fig)

        # Save to session state
        st.session_state.model = clf
        st.session_state.encoders = label_encoders
        st.session_state.target_encoder = target_le
        st.session_state.feature_columns = X.columns.tolist()
        st.session_state.categorical_cols = categorical_cols

        st.success("✅ Model trained and stored in memory!")

# ---------------------------------
# 🔮 Slice Type Prediction Section
# ---------------------------------
if st.session_state.model is not None:
    st.header("🔮 Slice Type Prediction")

    st.write("Predict new slice types using the trained model.")
    pred_option = st.radio("Choose prediction method:", ["Manual Input", "Upload CSV"])

    clf = st.session_state.model
    encoders = st.session_state.encoders
    target_le = st.session_state.target_encoder
    feature_columns = st.session_state.feature_columns
    categorical_cols = st.session_state.categorical_cols

    # --- Manual Input ---
    if pred_option == "Manual Input":
        st.subheader("🧾 Enter Feature Values")

        user_input = {}
        for col in feature_columns:
            if col in categorical_cols:
                opts = encoders[col].classes_
                val = st.selectbox(f"{col}", options=opts)
                user_input[col] = encoders[col].transform([val])[0]
            else:
                val = st.number_input(f"{col}", value=0.0)
                user_input[col] = val

        if st.button("🔍 Predict Slice Type"):
            input_df = pd.DataFrame([user_input])
            input_df = input_df[feature_columns]
            pred = clf.predict(input_df)[0]
            prob = clf.predict_proba(input_df)[0]
            predicted_label = target_le.inverse_transform([pred])[0]
            st.success(f"🎯 Predicted Slice Type: **{predicted_label}**")
            st.write("Class Probabilities:")
            st.bar_chart(pd.Series(prob, index=target_le.classes_))

    # --- CSV Upload ---
    elif pred_option == "Upload CSV":
        pred_file = st.file_uploader("📂 Upload new data for prediction", type=['csv'])
        if pred_file is not None:
            new_df = pd.read_csv(pred_file)
            st.write("### Uploaded Data Preview:")
            st.dataframe(new_df.head())

            # Apply encoders
            for col in categorical_cols:
                if col in new_df.columns:
                    new_df[col] = new_df[col].astype(str)
                    new_df[col] = new_df[col].apply(
                        lambda x: encoders[col].transform([x])[0]
                        if x in encoders[col].classes_ else np.nan
                    )
                    new_df[col] = new_df[col].fillna(new_df[col].mode()[0])

            new_df = new_df[feature_columns]
            preds = clf.predict(new_df)
            new_df['Predicted Slice Type'] = target_le.inverse_transform(preds)

            st.success("✅ Prediction Complete!")
            st.dataframe(new_df.head())

            csv = new_df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Predictions", csv, "slice_type_predictions.csv", "text/csv")
else:
    st.info("👆 Train a model first to enable prediction.")
