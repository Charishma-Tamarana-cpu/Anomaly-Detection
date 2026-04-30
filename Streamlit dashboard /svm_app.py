import streamlit as st
import pandas as pd
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load and preprocess datasets
@st.cache_data
def load_data(train_file, test_file):
    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)
    return train_data, test_data

# App UI
st.markdown(
    """
    <style>
        body {
            background-color: #f4f4f4;
        }
        .title {
            text-align: center;
            color: #4CAF50;
            font-family: 'Arial', sans-serif;
        }
        .subtitle {
            text-align: center;
            color: #FFC107;
            font-family: 'Arial', sans-serif;
        }
    </style>
    """, 
    unsafe_allow_html=True
)

st.markdown("<h1 class='title'>🌟 One-Class SVM Binary Classification 🌟</h1>", unsafe_allow_html=True)
st.markdown("<h4 class='subtitle'>Detect anomalies using a trained SVM model.</h4>", unsafe_allow_html=True)

# Sidebar file uploads
st.sidebar.header("Upload Your Dataset")
train_file = st.sidebar.file_uploader("Upload Training Dataset (CSV)", type="csv")
test_file = st.sidebar.file_uploader("Upload Testing Dataset (CSV)", type="csv")

if train_file and test_file:
    # Load datasets
    train_data, test_data = load_data(train_file, test_file)

    # Features and label
    features = [
        'Src Port', 'Flow Duration', 'TotLen Bwd Pkts', 'Flow Byts/s',
        'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
        'Bwd IAT Tot', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max',
        'Bwd IAT Min', 'Subflow Bwd Byts', 'Init Bwd Win Byts'
    ]
    label = 'Label'

    # Preprocess data
    train_data_cleaned = train_data[features + [label]].dropna()
    train_data_cleaned['True_Label'] = train_data_cleaned[label].apply(lambda x: 1 if x == 'NORMAL' else -1)
    X_train = train_data_cleaned[features]
    y_train = train_data_cleaned['True_Label']

    test_data_cleaned = test_data[features + [label]].dropna()
    test_data_cleaned['True_Label'] = test_data_cleaned[label].apply(lambda x: 1 if x == 'NORMAL' else -1)
    X_test = test_data_cleaned[features]
    y_test = test_data_cleaned['True_Label']

    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train the One-Class SVM
    st.sidebar.header("Model Parameters")
    nu = st.sidebar.slider("Nu (Anomaly Proportion)", 0.01, 0.5, 0.45)
    gamma = st.sidebar.slider("Gamma (Kernel Coefficient)", 0.001, 1.0, 0.007)

    model = OneClassSVM(kernel='rbf', nu=nu, gamma=gamma)
    model.fit(X_train_scaled[y_train == 1])  # Train only on normal data

    # Predict on the test set
    test_predictions = model.predict(X_test_scaled)

    # Results DataFrame
    test_results = pd.DataFrame(X_test, columns=features)
    test_results['True_Label'] = y_test.values
    test_results['Predicted_Label'] = test_predictions
    test_results['Prediction'] = test_results['Predicted_Label'].apply(lambda x: 'Normal' if x == 1 else 'Anomalous')

    # Metrics
    accuracy = accuracy_score(y_test, test_predictions)
    report = classification_report(y_test, test_predictions, target_names=['Anomalous', 'Normal'], output_dict=True)
    cm = confusion_matrix(y_test, test_predictions)

    # Display metrics
    st.markdown("<h2 class='title'>Model Performance</h2>", unsafe_allow_html=True)
    st.success(f"Model Accuracy: **{accuracy:.2%}**")

    st.markdown("<h3 class='subtitle'>Classification Report</h3>", unsafe_allow_html=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)

    # Confusion Matrix
    st.markdown("<h3 class='subtitle'>Confusion Matrix</h3>", unsafe_allow_html=True)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Anomalous', 'Normal'], yticklabels=['Anomalous', 'Normal'])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig)

    # Sample Results
    st.markdown("<h3 class='subtitle'>Sample Test Results</h3>", unsafe_allow_html=True)
    st.dataframe(test_results.head(10))

    # Feature Distributions
    if st.checkbox("📊 Show Feature Distributions for Anomalous and Normal Data"):
        st.markdown("<h3 class='subtitle'>Feature Distributions</h3>", unsafe_allow_html=True)
        for feature in features:
            fig, ax = plt.subplots()
            sns.kdeplot(
                train_data_cleaned[train_data_cleaned['True_Label'] == 1][feature],
                label='Normal',
                shade=True,
                color="#4CAF50"
            )
            sns.kdeplot(
                train_data_cleaned[train_data_cleaned['True_Label'] == -1][feature],
                label='Anomalous',
                shade=True,
                color="#FF5722"
            )
            plt.title(f"Distribution of {feature}")
            plt.legend()
            st.pyplot(fig)

else:
    st.warning("Please upload both training and testing datasets to proceed.")
