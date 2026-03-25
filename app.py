import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import base64
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(page_title="Smart Agriculture Yield Prediction", page_icon="🌾", layout="wide")

def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"png"};base64,{encoded_string.decode()});
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    .block-container {{
        background-color: rgba(255, 255, 255, 0.65);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.5);
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        padding: 3rem;
        margin-top: 2rem;
        margin-bottom: 2rem;
    }}
    </style>
    """,
    unsafe_allow_html=True
    )

bg_path = r"C:\Users\admin\.gemini\antigravity\brain\0c6ee0fc-ddda-4fda-9903-4386695f15e0\agriculture_field_bg_1774454883440.png"
if os.path.exists(bg_path):
    add_bg_from_local(bg_path)

# Custom UI styles 
st.markdown("""
<style>
    .main-bg {
        background-color: transparent;
    }
    h1 {
        color: #065f46;
        font-family: 'Inter', sans-serif;
        text-align: center;
        padding-bottom: 20px;
    }
    .stButton>button {
        background-color: #10b981;
        color: white;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-size: 1.1rem;
        font-weight: bold;
        border: none;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #059669;
        transform: translateY(-2px);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .prediction-box {
        background: linear-gradient(135deg, #10b981 0%, #047857 100%);
        padding: 2.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 20px -5px rgba(0, 0, 0, 0.2);
        margin-top: 2rem;
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .value-highlight {
        font-size: 2.5rem;
        font-weight: 800;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

st.title("🌾 Smart Agriculture Yield Prediction")
st.markdown("<p style='text-align: center; font-size: 1.2rem; color: #4b5563;'>Grow More Than Crops—Grow Hope</b></p>", unsafe_allow_html=True)

st.divider()

# Load specific trained models
@st.cache_resource
def load_models():
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    try:
        gb_model = joblib.load(os.path.join(models_dir, 'gradient_boosting.pkl'))
        xgb_model = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
        return gb_model, xgb_model
    except Exception as e:
        return None, None

gb_model, xgb_model = load_models()

if gb_model is None or xgb_model is None:
    st.error("🚀 **Models not found!** Please run `python src/train.py` from the terminal to train and generate the models before using this application.")
    st.stop()

# Layout
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.subheader("📊 Input Features")
    st.markdown("Provide the local agricultural conditions:")
    
    # Typical synthetic dataset inputs
    states = ['Maharashtra', 'Punjab', 'Uttar Pradesh', 'Karnataka', 'Gujarat','Telangana','Andhrapradesh','Tamil Nadu']
    crops = ['Rice', 'Wheat', 'Sugarcane', 'Cotton', 'Maize']
    seasons = ['Kharif', 'Rabi', 'Whole Year']
    
    state = st.selectbox("State Name", states)
    crop = st.selectbox("Crop Type", crops)
    season = st.selectbox("Season", seasons)
    
    rainfall = st.slider("Rainfall (mm)", min_value=100.0, max_value=2500.0, value=800.0, step=10.0)
    temp = st.slider("Temperature (°C)", min_value=10.0, max_value=45.0, value=25.0, step=0.5)
    soil_ph = st.slider("Soil pH", min_value=4.0, max_value=9.0, value=6.5, step=0.1)
    fertilizer = st.slider("Fertilizer Usage (kg/ha)", min_value=0.0, max_value=500.0, value=150.0, step=5.0)
    
    predict_btn = st.button("Predict Yield")

with col2:
    st.subheader("📝 Selected Input Profile")
    input_df = pd.DataFrame({
        'State_Name': [state],
        'Crop_Type': [crop],
        'Season': [season],
        'Rainfall_mm': [rainfall],
        'Temperature_C': [temp],
        'Soil_pH': [soil_ph],
        'Fertilizer_Usage_kg_per_ha': [fertilizer]
    })
    
    # Styled dataframe
    st.dataframe(input_df, use_container_width=True, hide_index=True)
    
    if predict_btn:
        with st.spinner('Running AI predictions...'):
            gb_pred = gb_model.predict(input_df)[0]
            xgb_pred = xgb_model.predict(input_df)[0]
            
            st.markdown(f"""
            <div class="prediction-box">
                <h2>📈 Estimated Crop Yield Forecast</h2>
                <hr style="border-top: dotted 1px; opacity: 0.5;">
                <div style="display: flex; justify-content: space-around; margin-top: 20px;">
                    <div>
                        <p style="margin-bottom: 0px; font-size: 1.1rem; opacity: 0.9;">Gradient Boosting</p>
                        <span class="value-highlight">{gb_pred:.2f} t/ha</span>
                    </div>
                    <div>
                        <p style="margin-bottom: 0px; font-size: 1.1rem; opacity: 0.9;">XGBoost</p>
                        <span class="value-highlight">{xgb_pred:.2f} t/ha</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.success("✅ Prediction calculated successfully!")
            
            st.divider()
            
            # --- Visualizations ---
            st.subheader("📊 Yield Analysis & Insights")
            
            chart_col1, chart_col2 = st.columns(2)
            
            with chart_col1:
                # 1. Model Comparison Bar Chart
                fig_compare = go.Figure(data=[
                    go.Bar(name='Gradient Boosting', x=['Gradient Boosting'], y=[gb_pred], marker_color='#10b981'),
                    go.Bar(name='XGBoost', x=['XGBoost'], y=[xgb_pred], marker_color='#047857')
                ])
                fig_compare.update_layout(
                    title='Model Prediction Comparison',
                    yaxis_title='Predicted Yield (t/ha)',
                    plot_bgcolor='rgba(255,255,255,0.2)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#065f46')
                )
                st.plotly_chart(fig_compare, use_container_width=True)
                
            with chart_col2:
                # 2. Rainfall Sensitivity Analysis (using XGBoost)
                # Generate a range of rainfall values
                rainfall_range = np.linspace(max(100, rainfall - 400), min(2500, rainfall + 400), 20)
                sim_df = pd.DataFrame({
                    'State_Name': [state] * 20,
                    'Crop_Type': [crop] * 20,
                    'Season': [season] * 20,
                    'Rainfall_mm': rainfall_range,
                    'Temperature_C': [temp] * 20,
                    'Soil_pH': [soil_ph] * 20,
                    'Fertilizer_Usage_kg_per_ha': [fertilizer] * 20
                })
                xgb_sim_preds = xgb_model.predict(sim_df)
                
                fig_sensitivity = px.line(
                    x=rainfall_range, y=xgb_sim_preds,
                    labels={'x': 'Rainfall (mm)', 'y': 'Predicted Yield (t/ha)'},
                    title=f'Yield Sensitivity to Rainfall',
                    color_discrete_sequence=['#10b981']
                )
                fig_sensitivity.add_vline(x=rainfall, line_dash="dash", line_color="#ef4444", annotation_text="Current Input")
                fig_sensitivity.update_layout(
                    plot_bgcolor='rgba(255,255,255,0.2)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#065f46')
                )
                st.plotly_chart(fig_sensitivity, use_container_width=True)

            # Second row of charts
            chart_col3, chart_col4 = st.columns(2)
            
            with chart_col3:
                # 3. Temperature Sensitivity Analysis
                temp_range = np.linspace(max(10.0, temp - 15.0), min(45.0, temp + 15.0), 20)
                sim_df_temp = pd.DataFrame({
                    'State_Name': [state] * 20,
                    'Crop_Type': [crop] * 20,
                    'Season': [season] * 20,
                    'Rainfall_mm': [rainfall] * 20,
                    'Temperature_C': temp_range,
                    'Soil_pH': [soil_ph] * 20,
                    'Fertilizer_Usage_kg_per_ha': [fertilizer] * 20
                })
                xgb_sim_preds_temp = xgb_model.predict(sim_df_temp)
                
                fig_temp = px.line(
                    x=temp_range, y=xgb_sim_preds_temp,
                    labels={'x': 'Temperature (°C)', 'y': 'Predicted Yield (t/ha)'},
                    title=f'Yield Sensitivity to Temperature',
                    color_discrete_sequence=['#f59e0b']
                )
                fig_temp.add_vline(x=temp, line_dash="dash", line_color="#ef4444", annotation_text="Current Input")
                fig_temp.update_layout(
                    plot_bgcolor='rgba(255,255,255,0.2)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#065f46')
                )
                st.plotly_chart(fig_temp, use_container_width=True)

            with chart_col4:
                # 4. Fertilizer Sensitivity Analysis
                fert_range = np.linspace(max(0.0, fertilizer - 100.0), min(500.0, fertilizer + 100.0), 20)
                sim_df_fert = pd.DataFrame({
                    'State_Name': [state] * 20,
                    'Crop_Type': [crop] * 20,
                    'Season': [season] * 20,
                    'Rainfall_mm': [rainfall] * 20,
                    'Temperature_C': [temp] * 20,
                    'Soil_pH': [soil_ph] * 20,
                    'Fertilizer_Usage_kg_per_ha': fert_range
                })
                xgb_sim_preds_fert = xgb_model.predict(sim_df_fert)
                
                fig_fert = px.line(
                    x=fert_range, y=xgb_sim_preds_fert,
                    labels={'x': 'Fertilizer Usage (kg/ha)', 'y': 'Predicted Yield (t/ha)'},
                    title=f'Yield Sensitivity to Fertilizer',
                    color_discrete_sequence=['#8b5cf6']
                )
                fig_fert.add_vline(x=fertilizer, line_dash="dash", line_color="#ef4444", annotation_text="Current Input")
                fig_fert.update_layout(
                    plot_bgcolor='rgba(255,255,255,0.2)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#065f46')
                )
                st.plotly_chart(fig_fert, use_container_width=True)
