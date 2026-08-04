import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# Set page configuration
st.set_page_config(page_title="Customer Retention Analysis", layout="wide")

# Monochromatic Black and White Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #000000;
        background-color: #FFFFFF;
    }
    .main {
        background-color: #FFFFFF;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #000000 !important;
        font-weight: 600;
        margin-top: 0;
        padding-top: 0;
    }
    a {
        color: #000000 !important;
        text-decoration: underline !important;
        font-weight: 600 !important;
    }
    a:hover {
        color: #555555 !important;
    }
    hr {
        border-top: 1px solid #000000;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: auto !important;
        margin-right: 16px !important;
        padding: 20px 24px !important;
        white-space: pre-wrap;
        background-color: #FFFFFF;
        border-radius: 0px;
        color: #000000;
        font-weight: 600;
        text-transform: uppercase;
        border: 2px solid #FFFFFF !important;
        box-sizing: border-box !important;
    }
    .stTabs [data-baseweb="tab"] > div {
        padding: 0px !important;
        width: 100% !important;
        text-align: center !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #000000 !important;
        color: #FFFFFF !important;
        border: 2px solid #000000 !important;
        padding: 20px 24px !important;
    }
    .stButton>button, .stDownloadButton>button {
        background-color: #000000;
        color: #FFFFFF;
        border-radius: 0px;
        border: 2px solid #000000;
        height: 45px;
        width: 100%;
        font-size: 16px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.2s ease;
        margin-top: 16px;
    }
    .stButton>button:hover, .stDownloadButton>button:hover {
        background-color: #000000;
        color: #FFFFFF;
        border: 2px solid #000000;
        opacity: 0.8;
    }
    .metric-container {
        background-color: #FFFFFF;
        padding: 15px 15px;
        border-radius: 0px;
        text-align: center;
        border: none;
        margin-top: 16px;
        height: 100%;
    }
    .kpi-container {
        background-color: #FFFFFF;
        padding: 15px;
        border-radius: 0px;
        text-align: center;
        border: 2px solid #DDDDDD;
        margin-bottom: 16px;
    }
    .kpi-value {
        font-size: 28px !important;
        font-weight: 800;
        margin: 0;
        color: #000000;
    }
    .prediction-title {
        font-size: 14px !important;
        font-weight: 700;
        margin-bottom: 8px;
        margin-top: 0;
        color: #000000;
        text-transform: uppercase;
    }
    .probability-text {
        font-size: 14px;
        color: #000000;
        margin-bottom: 0;
        font-weight: 500;
    }
    .stSelectbox label, .stSlider label, .stNumberInput label, .stMarkdown p {
        color: #000000 !important;
        font-weight: 600;
    }
    .stSelectbox div[data-baseweb="select"] > div {
        border: 1px solid #000000;
        border-radius: 0px;
        background-color: #FFFFFF;
        color: #000000;
    }
    .stNumberInput input {
        border: none !important;
        border-radius: 0px;
        background-color: #FFFFFF;
        color: #000000;
    }
    .stNumberInput div[data-baseweb="input"] {
        border: none !important;
    }
    div[data-testid="stDataFrame"] th, th {
        background-color: #000000 !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: 1px solid #333333 !important;
    }
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 95% !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='margin-bottom: 8px; font-size: 2.5rem;'>CUSTOMER CHURN PREDICTION</h1>", unsafe_allow_html=True)

# Load artifacts
@st.cache_resource
def load_models():
    model = joblib.load('models/rf_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    features = joblib.load('models/feature_columns.pkl')
    return model, scaler, features

@st.cache_data
def load_raw_data():
    df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    return df

rf_model, scaler, feature_columns = load_models()
df_raw = load_raw_data()

tab1, tab2, tab3 = st.tabs(["PREDICTION ENGINE", "HISTORICAL DASHBOARD", "DATASET EXPLORER"])

with tab1:
    left_column, right_column = st.columns([2.5, 1.5], gap="large")

    with left_column:
        st.markdown("### CUSTOMER PROFILE PARAMETERS")
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with col_b:
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

        with col_c:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=12)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0)

    with right_column:
        st.markdown("### PREDICTION RESULT")
        predict_clicked = st.button("GENERATE PREDICTION", use_container_width=True)
        
        result_placeholder = st.empty()
        
        if predict_clicked:
            input_data = pd.DataFrame({
                'gender': [gender],
                'SeniorCitizen': [1 if senior == "Yes" else 0],
                'Partner': [partner],
                'Dependents': [dependents],
                'tenure': [tenure],
                'PhoneService': ['Yes'], 
                'MultipleLines': [multiple_lines],
                'InternetService': [internet],
                'OnlineSecurity': [online_security],
                'OnlineBackup': ['No'], 
                'DeviceProtection': ['No'], 
                'TechSupport': [tech_support],
                'StreamingTV': ['No'], 
                'StreamingMovies': ['No'], 
                'Contract': [contract],
                'PaperlessBilling': ['Yes'], 
                'PaymentMethod': [payment],
                'MonthlyCharges': [monthly_charges],
                'TotalCharges': [monthly_charges * tenure]
            })
            
            input_encoded = pd.get_dummies(input_data)
            input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)
            input_scaled = scaler.transform(input_encoded)
            
            prob = rf_model.predict_proba(input_scaled)[0][1] * 100
            prediction = "HIGH RISK OF CHURN" if prob > 50 else "LIKELY TO RETAIN"
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob,
                number = {'suffix': "%", 'font': {'color': 'black', 'size': 30}},
                domain = {'x': [0, 1], 'y': [0, 1]},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "black"},
                    'bar': {'color': "black"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "black",
                    'steps': [
                        {'range': [0, 50], 'color': "#F0F0F0"},
                        {'range': [50, 100], 'color': "#D0D0D0"}],
                }
            ))
            fig.update_layout(
                margin=dict(l=10, r=10, t=10, b=10), 
                paper_bgcolor="white", 
                font={'color': "black", 'family': "Inter"},
                height=200
            )
            
            with result_placeholder.container():
                st.markdown(f"""
                <div class='metric-container' style='margin-bottom: 32px;'>
                    <div class='prediction-title'>{prediction}</div>
                </div>
                """, unsafe_allow_html=True)
                st.plotly_chart(fig, use_container_width=True)

with tab2:
    # KPIs
    total_customers = len(df_raw)
    churn_rate = (df_raw['Churn'] == 'Yes').mean() * 100
    revenue_at_risk = df_raw[df_raw['Churn'] == 'Yes']['TotalCharges'].sum()
    
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f"<div class='kpi-container'><p class='probability-text'>TOTAL CUSTOMERS</p><h2 class='kpi-value'>{total_customers:,}</h2></div>", unsafe_allow_html=True)
    with k2:
        st.markdown(f"<div class='kpi-container'><p class='probability-text'>CHURN RATE</p><h2 class='kpi-value'>{churn_rate:.1f}%</h2></div>", unsafe_allow_html=True)
    with k3:
        st.markdown(f"<div class='kpi-container'><p class='probability-text'>REVENUE AT RISK</p><h2 class='kpi-value'>${revenue_at_risk:,.0f}</h2></div>", unsafe_allow_html=True)
        
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown("<div style='font-size: 14px; font-weight: 700; margin-bottom: 8px; color: black; text-transform: uppercase;'>CHURN BY CONTRACT TYPE</div>", unsafe_allow_html=True)
        contract_churn = df_raw.groupby(['Contract', 'Churn']).size().reset_index(name='Count')
        fig1 = px.bar(contract_churn, x='Contract', y='Count', color='Churn', barmode='group',
                      color_discrete_map={'Yes': '#000000', 'No': '#AAAAAA'}, height=240)
        fig1.update_layout(plot_bgcolor='white', paper_bgcolor='white', font={'color': 'black', 'family': 'Inter'}, margin=dict(l=10, r=10, t=10, b=40))
        fig1.update_xaxes(showgrid=False, linecolor='black', title='')
        fig1.update_yaxes(showgrid=False, linecolor='black', title='')
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        st.markdown("<div style='font-size: 14px; font-weight: 700; margin-bottom: 8px; color: black; text-transform: uppercase;'>INTERNET SERVICE BREAKDOWN</div>", unsafe_allow_html=True)
        fig2 = px.pie(df_raw, names='InternetService', hole=0.5,
                      color_discrete_sequence=['#000000', '#666666', '#CCCCCC'], height=240)
        fig2.update_layout(plot_bgcolor='white', paper_bgcolor='white', font={'color': 'black', 'family': 'Inter'}, margin=dict(l=10, r=10, t=10, b=40))
        st.plotly_chart(fig2, use_container_width=True)

    st.write("")
    st.write("")
    
    c3, c4 = st.columns(2)
    
    with c3:
        st.markdown("<div style='font-size: 14px; font-weight: 700; margin-bottom: 8px; color: black; text-transform: uppercase;'>MONTHLY CHARGES DISTRIBUTION</div>", unsafe_allow_html=True)
        fig3 = px.histogram(df_raw, x='MonthlyCharges', color='Churn', barmode='group',
                            color_discrete_map={'Yes': '#000000', 'No': '#AAAAAA'}, height=240, nbins=15)
        fig3.update_layout(plot_bgcolor='white', paper_bgcolor='white', font={'color': 'black', 'family': 'Inter'}, margin=dict(l=10, r=10, t=10, b=40))
        fig3.update_xaxes(showgrid=False, linecolor='black', title='')
        fig3.update_yaxes(showgrid=False, linecolor='black', title='')
        st.plotly_chart(fig3, use_container_width=True)
        
    with c4:
        st.markdown("<div style='font-size: 14px; font-weight: 700; margin-bottom: 8px; color: black; text-transform: uppercase;'>CHURN RATE BY TENURE COHORT</div>", unsafe_allow_html=True)
        
        df_temp = df_raw[['tenure', 'Churn']].copy()
        bins = [0, 6, 12, 24, 48, 72]
        labels = ['0-6 Mos', '7-12 Mos', '13-24 Mos', '25-48 Mos', '49-72 Mos']
        df_temp['TenureCohort'] = pd.cut(df_temp['tenure'], bins=bins, labels=labels)
        
        cohort_churn = df_temp.groupby('TenureCohort', observed=True)['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index(name='ChurnRate')
        
        fig4 = px.bar(cohort_churn, x='TenureCohort', y='ChurnRate', height=240, color_discrete_sequence=['#000000'])
        fig4.update_layout(plot_bgcolor='white', paper_bgcolor='white', font={'color': 'black', 'family': 'Inter'}, margin=dict(l=10, r=10, t=10, b=40))
        fig4.update_xaxes(showgrid=False, linecolor='black', title='')
        fig4.update_yaxes(showgrid=False, linecolor='black', title='', ticksuffix='%')
        st.plotly_chart(fig4, use_container_width=True)

with tab3:
    st.markdown("### IBM TELCO CUSTOMER CHURN DATASET")
    st.markdown("""
    This application is powered by the **IBM Telco Customer Churn Dataset**, a publicly available benchmark dataset heavily utilized for enterprise customer retention analysis and predictive modeling.
    
    * **Official Kaggle Repository:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
    * **Loaded Records:** 7,032 validated customer profiles (missing charges cleaned)
    * **Usage:** Scroll and sort through the interactive table below to audit raw features, or export the data directly.
    """)
    
    st.write("")
    
    col_f1, col_f2, col_f3 = st.columns([1, 1, 2])
    with col_f1:
        churn_filter = st.selectbox("Filter by Churn Status", ["All Customers", "Churned (Yes)", "Retained (No)"], key="dataset_filter")
        
    filtered_df = df_raw.copy()
    if churn_filter == "Churned (Yes)":
        filtered_df = filtered_df[filtered_df['Churn'] == 'Yes']
    elif churn_filter == "Retained (No)":
        filtered_df = filtered_df[filtered_df['Churn'] == 'No']
        
    st.write(f"Displaying **{len(filtered_df):,}** records:")
    
    fig_table = go.Figure(data=[go.Table(
        header=dict(
            values=[f"<b>{col.upper()}</b>" for col in filtered_df.columns],
            fill_color='#000000',
            font=dict(color='#FFFFFF', size=13, family="Inter"),
            align='left',
            height=38,
            line_color='#333333',
            line_width=1
        ),
        cells=dict(
            values=[filtered_df[col] for col in filtered_df.columns],
            fill_color='#FFFFFF',
            font=dict(color='#000000', size=12, family="Inter"),
            align='left',
            height=28,
            line_color='#E0E0E0',
            line_width=1
        )
    )])
    fig_table.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=450,
        paper_bgcolor="white"
    )
    st.plotly_chart(fig_table, use_container_width=True)
    
    st.write("")
    dl_c1, dl_c2, dl_c3 = st.columns([1, 1, 2])
    with dl_c1:
        csv_export = df_raw.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="DOWNLOAD DATASET (CSV)",
            data=csv_export,
            file_name="telco_customer_churn_clean.csv",
            mime="text/csv",
            use_container_width=True
        )
