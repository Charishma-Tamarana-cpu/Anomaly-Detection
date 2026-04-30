
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
train_df = pd.read_csv('train_merged_cleaned.csv')

# Define label mapping for easy understanding
label_mapping = {
    "m_sp_na_1_DoS": "Manual_DoS_Attack",
    "NORMAL": "Normal_Traffic",
    "c_sc_na_1": "Secure_Connection_Traffic",
    "c_se_na_1_DoS": "Session_Establishment_DoS_Attack",
    "c_rd_na_1": "Resource_Distribution_Traffic",
    "c_rd_na_1_DoS": "Resource_Distribution_DoS_Attack",
    "c_rp_na_1": "Remote_Procedure_Traffic",
    "c_sc_na_1_DoS": "Secure_Connection_DoS_Attack",
    "c_rp_na_1_DoS": "Remote_Procedure_DoS_Attack",
    "c_ci_na_1_DoS": "Client_Interaction_DoS_Attack",
    "c_se_na_1": "Session_Establishment_Traffic",
    "c_ci_na_1": "Client_Interaction_Traffic"
}

# Map labels in the dataset
train_df['Label'] = train_df['Label'].map(label_mapping)

# Selected features
selected_features = ['Src Port', 'Flow Duration', 'TotLen Bwd Pkts', 'Flow Byts/s',
                     'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
                     'Bwd IAT Tot', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max',
                     'Bwd IAT Min', 'Subflow Bwd Byts', 'Init Bwd Win Byts']

# Prepare features and target
X_train = train_df[selected_features]
y_train = train_df['Label']

# Encode target labels
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train KNN model
knn_model = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance')
knn_model.fit(X_train_scaled, y_train_encoded)

# Streamlit UI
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
        .sidebar-title {
            color: #673AB7;
            font-family: 'Arial', sans-serif;
        }
        .prediction-result {
            color: #4CAF50;
            font-weight: bold;
        }
        .chart-title {
            color: #03A9F4;
        }
    </style>
    """, 
    unsafe_allow_html=True
)

st.markdown("<h1 class='title'>🌟 KNN Prediction Application 🌟</h1>", unsafe_allow_html=True)
st.markdown("<h4 class='subtitle'>Predict classes using a trained KNN model.</h4>", unsafe_allow_html=True)

# Sidebar for user inputs
st.sidebar.markdown("<h2 class='sidebar-title'>Input Features</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Provide feature values below:")
user_input = {}
for feature in selected_features:
    user_input[feature] = st.sidebar.number_input(f"{feature}:", value=0.0)

# Predict button
if st.sidebar.button("Predict"):
    # Prepare input data
    input_df = pd.DataFrame([user_input])
    input_scaled = scaler.transform(input_df)
    
    # Predict using trained model
    prediction = knn_model.predict(input_scaled)
    predicted_label = label_encoder.inverse_transform(prediction)[0]
    
    # Get prediction probabilities
    probabilities = knn_model.predict_proba(input_scaled)
    prob_df = pd.DataFrame(probabilities, columns=label_encoder.classes_)

    # Map predicted label to its description
    predicted_description = {v: k for k, v in label_mapping.items()}[predicted_label]

    # Display prediction
    st.markdown("<h2 class='prediction-result'>Prediction</h2>", unsafe_allow_html=True)
    st.success(f"### Predicted Class: **{predicted_label}**")
    st.info(f"**Description:** {predicted_description}")

    # Display probabilities
    st.markdown("<h2 class='chart-title'>Prediction Probabilities</h2>", unsafe_allow_html=True)
    st.dataframe(
        prob_df.T.sort_values(by=0, ascending=False).rename(columns={0: "Confidence Score"})
    )

    # Optional: Add a chart for probabilities
    st.markdown("<h3 class='chart-title'>Probability Distribution</h3>", unsafe_allow_html=True)
    prob_df = prob_df.T.sort_values(by=0, ascending=False).rename(columns={0: "Confidence Score"})
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=prob_df.index, y=prob_df["Confidence Score"], palette="viridis", ax=ax)
    plt.xticks(rotation=45)
    plt.title("Class Probabilities", fontsize=14, color="#4CAF50")
    st.pyplot(fig)

# Optional: Show statistics for "Normal_Traffic" class
with st.expander("📊 View 'Normal_Traffic' Class Statistics"):
    normal_class = train_df[train_df['Label'] == 'Normal_Traffic']
    normal_stats = normal_class[selected_features].describe()
    st.dataframe(normal_stats)

# Optional: Add feature distribution plots
if st.checkbox("📈 Show Feature Distributions for 'Normal_Traffic' Class"):
    st.markdown("<h3 class='chart-title'>Feature Distributions</h3>", unsafe_allow_html=True)
    for feature in selected_features:
        plt.figure(figsize=(10, 5))
        sns.kdeplot(train_df[train_df['Label'] == 'Normal_Traffic'][feature], label='Normal_Traffic', shade=True, color="#FF9800")
        plt.title(f"Distribution of {feature} (Normal_Traffic Class)", fontsize=14, color="#4CAF50")
        plt.legend()
        st.pyplot(plt)

