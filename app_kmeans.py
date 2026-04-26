import pickle
import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# load model
model = pickle.load(open('kmeans_model.pkl', 'rb'))
# title
st.title('Customer Segmentation using KMeans')

# input variables
# age annual_income purchase_amount loyalty_score purchase_frequency region
age = st.number_input('Age', min_value=10, max_value=100, value=30)
annual_income = st.number_input('Annual Income', min_value=0, max_value=1000000, value=50000)
purchase_amount = st.number_input('Purchase Amount', min_value=0, max_value=100000, value=250)
loyalty_score = st.number_input('Loyalty Score', min_value=0.0, max_value=10.0, value=5.0)
purchase_frequency = st.number_input('Purchase Frequency', min_value=0, max_value=1000, value=12)
region = st.selectbox('Region', ('East', 'North', 'South', 'West'))

# encoding
# region one-hot encoding
region_East = 1 if region == 'East' else 0
region_North = 1 if region == 'North' else 0
region_South = 1 if region == 'South' else 0
region_West = 1 if region == 'West' else 0

# create a dataframe
input_features = pd.DataFrame({
    'age': [age],
    'annual_income': [annual_income],
    'purchase_amount': [purchase_amount],
    'loyalty_score': [loyalty_score],
    'purchase_frequency': [purchase_frequency],
    'region_East': [region_East],
    'region_North': [region_North],
    'region_South': [region_South],
    'region_West': [region_West]
})

# scaling (same approach as notebook: per-feature standardization)
reference_data = pd.read_csv('Customer Purchasing Behaviors.csv')
scaler = StandardScaler()
for col in ['age', 'annual_income', 'purchase_amount']:
    scaler.fit(reference_data[[col]])
    input_features[[col]] = scaler.transform(input_features[[col]])

if st.button('Predict Cluster'):
    prediction = model.predict(input_features)[0]
    st.success(f'Customer belongs to Cluster: {prediction}')
