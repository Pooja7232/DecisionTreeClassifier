import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.datasets import load_iris

# ---------------- Page Config ----------------
st.set_page_config(page_title="Decision Tree Classifier", layout="wide")
st.title("🌳 Decision Tree Classifier – Streamlit Frontend")

# ---------------- Sidebar ----------------
st.sidebar.header("Model Parameters")
max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy"])
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.25)

# ---------------- Dataset ----------------
st.header("Step 1: Load Dataset")
option = st.radio("Choose Dataset", ["Iris Dataset", "Upload CSV"])

df = None

if option == "Iris Dataset":
    iris = load_iris(as_frame=True)
    df = iris.frame
    st.success("Iris dataset loaded")

if option == "Upload CSV":
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        df = pd.read_csv(file)
        st.success("CSV uploaded")

if df is None:
    st.stop()

# ---------------- Overview ----------------
st.header("Step 2: Dataset Overview")
st.dataframe(df.head())
st.write("Shape:", df.shape)

# ---------------- Target ----------------
st.header("Step 3: Select Target Column")
target = st.selectbox("Target Column", df.columns)

y = df[target]
X = df.drop(columns=[target])
X = X.select_dtypes(include=np.number)

# ---------------- Split ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=test_size,
    random_state=42,
    stratify=y
)

# ---------------- Train ----------------
st.header("Step 4: Train Decision Tree Classifier")

model = DecisionTreeClassifier(
    max_depth=max_depth,
    criterion=criterion,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------- Metrics ----------------
st.subheader("Model Performance")
st.success(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# ---------------- Prediction ----------------
st.header("Step 5: Predict New Sample")

input_data = []
for col in X.columns:
    input_data.append(st.number_input(col, value=0.0))

if st.button("Predict"):
    input_scaled = scaler.transform([input_data])
    result = model.predict(input_scaled)
    st.success(f"Predicted Class: {result[0]}")
