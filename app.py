import streamlit as st
import pandas as pd
import pickle
import tensorflow as tf

# Load model
model = tf.keras.models.load_model('model.h5')

# Load encoders and scaler
with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder_gender = pickle.load(f)

with open('onehotencoder.pkl', 'rb') as f:
    onehotencoder_geo = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Streamlit UI
st.title("Customer Churn Prediction")

# Inputs
geography = st.selectbox(
    "Geography",
    onehotencoder_geo.categories_[0]
)

gender = st.selectbox(
    "Gender",
    label_encoder_gender.classes_
)

age = st.slider(
    "Age",
    min_value=18,
    max_value=92,
    value=35
)

credit_score = st.slider(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=650
)

tenure = st.slider(
    "Tenure",
    min_value=0,
    max_value=10,
    value=5
)

balance = st.number_input(
    "Balance",
    min_value=0.0,
    value=50000.0
)

num_of_products = st.slider(
    "Number of Products",
    min_value=1,
    max_value=4,
    value=2
)

has_cr_card = st.selectbox(
    "Has Credit Card",
    [0, 1]
)

is_active_member = st.selectbox(
    "Is Active Member",
    [0, 1]
)

estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=50000.0
)

if st.button("Predict"):

    # Encode gender
    gender_encoded = label_encoder_gender.transform([gender])[0]

    # Base input dataframe
    input_df = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [gender_encoded],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })

    # Encode geography
    geo_encoded = onehotencoder_geo.transform([[geography]]).toarray()

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=onehotencoder_geo.get_feature_names_out(['Geography'])
    )

    # Combine features
    input_df = pd.concat(
        [input_df, geo_encoded_df],
        axis=1
    )

    # Match training feature order
    input_df = input_df.reindex(
        columns=scaler.feature_names_in_,
        fill_value=0
    )

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled, verbose=0)

    prediction_proba = prediction[0][0]

    st.subheader("Prediction Result")
    st.write(f"Churn Probability: {prediction_proba:.2%}")

    if prediction_proba > 0.5:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is likely to stay.")