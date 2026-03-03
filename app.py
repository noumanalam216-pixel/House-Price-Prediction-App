import streamlit as st
import pandas as pd
import numpy as np
import joblib

#-=---page_config------

st.set_page_config(
    page_title = "Housing Price Predictor",
    page_icon = "🏠",
    layout = "wide"
)

#----------load_model----------

model = joblib.load("house_price_model.pkl")


#--------custom_css--------

st.markdown("""
<style>
.section-card {
    background-color: #1e1e1e;
    padding: 25px;
    border-radius: 12px;
    margin-bottom: 20px;
}
.result-box {
    background-color: #262730;
    padding: 30px;
    border-radius: 12px;
    text-align: center;
}
.big-font {
    font-size:28px !important;
    font-weight: bold;
    color: #00ffae;
}
</style>
""", unsafe_allow_html=True)

#----------Title-----------

st.title(" 🏠House Price Prediction App")
st.markdown("Predict house prices using Machine Learning")

#----------Input_Section-----------

st.markdown("""
<hr style="border:1px solid #444; margin-top:20px; margin-bottom:20px;">
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area (sq ft)", min_value=500, max_value=20000, value=5000)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
    stories = st.number_input("Stories", min_value=1, max_value=5, value=2)
    parking = st.number_input("Parking Spaces", min_value=0, max_value=5, value=1)

with col2:
    mainroad = st.selectbox("Main Road Access", ["yes", "no"])
    guestroom = st.selectbox("Guest Room", ["yes", "no"])
    basement = st.selectbox("Basement", ["yes", "no"])
    hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])
    airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
    prefarea = st.selectbox("Preferred Area", ["yes", "no"])
    furnishingstatus = st.selectbox("Furnishing Status",
                                     ["furnished", "semi-furnished", "unfurnished"])

st.markdown('</div>', unsafe_allow_html=True)

# Predict Button
# -----------------------------
if st.button("🔍 Predict Price"):


    #create_Dataframe
    
    input_data = pd.DataFrame({
        "area" : [area],
        "bedrooms" : [bedrooms],
        "bathrooms" : [bathrooms],
        "stories" : [stories],
        "mainroad" : [mainroad],
        "guestroom" : [guestroom],
        "basement" : [basement],
        "hotwaterheating" : [hotwaterheating],
        "airconditioning" : [airconditioning],
        "parking" : [parking],
        "prefarea" : [prefarea],
        "furnishingstatus" : [furnishingstatus]
    })

    #predict log-price
    log_prediction = model.predict(input_data)

    #convert_back_to_orignal_pirce
    price = np.expm1(log_prediction)[0]

    #confidence_range
    lower = price * 0.9
    upper = price * 1.1


 # Display Result
    # -----------------------------
    st.markdown("""
<hr style="border:1px solid #444; margin-top:20px; margin-bottom:20px;">
""", unsafe_allow_html=True)
    st.markdown('<p class="big-font">Estimated Price</p>', unsafe_allow_html=True)
    st.markdown(f"<p class='big-font'>₹ {price:,.0f}</p>", unsafe_allow_html=True)
    st.markdown(f"Estimated Range: ₹ {lower:,.0f} - ₹ {upper:,.0f}")
    st.markdown('</div>', unsafe_allow_html=True)



  # Model Explanation
    # -----------------------------
    st.markdown("### 🧠 How This Prediction Works")
    st.write("""
    - The model uses Gradient Boosting Regression.
    - Price was log-transformed for better accuracy.
    - Multiple house features influence the result.
    - Model R² score ≈ 0.66 (moderate predictive strength).
    """)