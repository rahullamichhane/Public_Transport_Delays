import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Page config
st.set_page_config(
    page_title="TTC Delay Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
DATA_PATH = Path("data/processed/ttc_real_2024.csv")
MODEL_PATH = Path("output/models/random_forest.pkl")
PREPROCESSOR_PATH = Path("output/models/preprocessor.pkl")
METRICS_PATH = Path("output/tables/model_comparison.csv")
ABLATION_PATH = Path("output/tables/ablation.csv")
CHRONO_PATH = Path("output/tables/chronological_evaluation.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
    df['delay_label'] = (df['delay_minutes'] > 0).astype(int)
    return df

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_preprocessor():
    return joblib.load(PREPROCESSOR_PATH)

@st.cache_data
def load_metrics():
    return pd.read_csv(METRICS_PATH, index_col=0)

@st.cache_data
def load_ablation():
    return pd.read_csv(ABLATION_PATH)

@st.cache_data
def load_chrono():
    return pd.read_csv(CHRONO_PATH, index_col=0)

# Load everything
df = load_data()
model = load_model()
preprocessor = load_preprocessor()
metrics_df = load_metrics()
ablation_df = load_ablation()
chrono_df = load_chrono()

# Sidebar
st.sidebar.title(" TTC Delay Predictor")
st.sidebar.markdown("Real TTC 2024 operational data — 100,316 records")

page = st.sidebar.radio(
    "Navigate",
    [" Prediction", "Model Performance", " Ablation Study", " Chronological Evaluation", "s Data Explorer"]
)

# ============================================================
# PAGE 1: PREDICTION
# ============================================================
if page == " Prediction":
    st.title(" Delay Prediction")
    st.markdown("Enter trip details to predict delay probability using the best model (Random Forest).")

    col1, col2 = st.columns(2)
    
    with col1:
        route_type = st.selectbox("Route Type", sorted(df['route_type'].unique()))
        
        # Filter routes by type
        route_options = sorted(df[df['route_type'] == route_type]['route_id'].unique())
        route_id = st.selectbox("Route ID", route_options)
        
        direction = st.selectbox("Direction", sorted(df['direction'].unique()))
        
        # Location - show top 50 most common for the route
        loc_options = df[df['route_id'] == route_id]['location'].value_counts().head(50).index.tolist()
        location = st.selectbox("Location (top 50)", loc_options)
        
        incident = st.selectbox("Incident Type", sorted(df['incident'].unique()))
    
    with col2:
        hour = st.slider("Hour of Day", 0, 23, 8)
        day_of_week = st.selectbox("Day of Week", 
            options=list(range(7)),
            format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x])
        month = st.slider("Month", 1, 12, 1)
        
        is_weekend = 1 if day_of_week >= 5 else 0
        is_peak_hour = 1 if hour in [7,8,9,16,17,18,19] else 0
        st.info(f"Weekend: {'Yes' if is_weekend else 'No'} | Peak Hour: {'Yes' if is_peak_hour else 'No'}")
        
        # Weather
        temp = st.slider("Temperature (°C)", -30, 35, 15)
        precip = st.slider("Precipitation (mm)", 0.0, 50.0, 0.0, 0.5)
        weather_cond = st.selectbox("Weather", sorted(df['weather_condition'].unique()))
        
        # Event
        event_type = st.selectbox("Event Type", sorted(df['event_type'].unique()))
    
    # Create input dataframe
    input_df = pd.DataFrame([{
        'temperature': temp,
        'precipitation': precip,
        'weather_condition': weather_cond,
        'event_type': event_type,
        'hour': hour,
        'day_of_week': day_of_week,
        'month': month,
        'is_weekend': is_weekend,
        'is_peak_hour': is_peak_hour,
        'route_type': route_type,
        'direction': direction,
        'route_id': route_id,
        'location': location,
        'incident': incident
    }])
    
    if st.button(" Predict Delay", type="primary", use_container_width=True):
        with st.spinner("Predicting..."):
            try:
                # Predict
                proba = model.predict_proba(input_df)[0, 1]
                pred = model.predict(input_df)[0]
                
                # Display result
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Delay Probability", f"{proba:.1%}")
                with col2:
                    st.metric("Prediction", " DELAYED" if pred == 1 else " ON TIME")
                with col3:
                    confidence = "High" if abs(proba - 0.5) > 0.3 else "Medium" if abs(proba - 0.5) > 0.15 else "Low"
                    st.metric("Confidence", confidence)
                
                # Visual gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=proba * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Delay Probability (%)"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkred" if proba > 0.5 else "darkgreen"},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgreen"},
                            {'range': [50, 100], 'color': "lightcoral"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Prediction error: {e}")

# ============================================================
# PAGE 2: MODEL PERFORMANCE
# ============================================================
elif page == " Model Performance":
    st.title(" Model Performance Comparison")
    st.markdown("All models evaluated on chronological holdout test set (last 20% of 2024 data).")
    
    # Metrics table
    st.subheader("Holdout Test Set Results")
    display_metrics = metrics_df.round(4)
    st.dataframe(display_metrics, use_container_width=True)
    
    # Bar charts
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            metrics_df.reset_index(),
            x='index', y='balanced_accuracy',
            title="Balanced Accuracy",
            color='balanced_accuracy',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(
            metrics_df.reset_index(),
            x='index', y='macro_f1',
            title="Macro F1-Score",
            color='macro_f1',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        fig = px.bar(
            metrics_df.reset_index(),
            x='index', y='roc_auc',
            title="ROC-AUC",
            color='roc_auc',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col4:
        fig = px.bar(
            metrics_df.reset_index(),
            x='index', y='pr_auc',
            title="PR-AUC",
            color='pr_auc',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Specificity vs Recall
    st.subheader("Specificity vs Recall Trade-off")
    fig = px.scatter(
        metrics_df.reset_index(),
        x='recall', y='specificity',
        text='index', size='balanced_accuracy',
        color='macro_f1',
        title="Recall vs Specificity (size = Balanced Accuracy)",
        hover_data=['precision', 'f1', 'roc_auc']
    )
    fig.update_traces(textposition="top center")
    fig.add_shape(type="line", x0=0, y0=1, x1=1, y1=0, line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 3: ABLATION STUDY
# ============================================================
elif page == "🔬 Ablation Study":
    st.title("🔬 Ablation Study (XGBoost)")
    st.markdown("Feature group importance measured by removing each group and measuring performance drop.")
    
    # Ablation table
    st.subheader("Results")
    display_ablation = ablation_df[['config', 'removed_group', 'n_features', 'balanced_accuracy', 'macro_f1', 'roc_auc', 'delta_macro_f1', 'delta_balanced_accuracy']].round(4)
    st.dataframe(display_ablation, use_container_width=True)
    
    # Visualization
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            ablation_df,
            x='removed_group', y='delta_macro_f1',
            title="Δ Macro F1 (negative = important)",
            color='delta_macro_f1',
            color_continuous_scale='RdBu',
            color_continuous_midpoint=0
        )
        fig.update_layout(xaxis_title="Removed Feature Group", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(
            ablation_df,
            x='removed_group', y='delta_balanced_accuracy',
            title="Δ Balanced Accuracy",
            color='delta_balanced_accuracy',
            color_continuous_scale='RdBu',
            color_continuous_midpoint=0
        )
        fig.update_layout(xaxis_title="Removed Feature Group", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    **Key Finding:** Time features (hour, day_of_week, month, is_weekend, is_peak_hour) are most important — 
    removing them drops macro F1 by 0.82 pp. Weather and event features at daily granularity add negligible value.
    """)

# ============================================================
# PAGE 4: CHRONOLOGICAL EVALUATION
# ============================================================
elif page == " Chronological Evaluation":
    st.title(" Chronological Evaluation (TimeSeriesSplit, 5 Folds)")
    st.markdown("Models trained on past data, tested on future data — simulating real deployment.")
    
    st.subheader("Average Metrics Across 5 Time-Ordered Folds")
    display_chrono = chrono_df.round(4)
    st.dataframe(display_chrono, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            chrono_df.reset_index(),
            x='index', y='balanced_accuracy',
            title="Balanced Accuracy (Chronological)",
            color='balanced_accuracy',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(
            chrono_df.reset_index(),
            x='index', y='macro_f1',
            title="Macro F1 (Chronological)",
            color='macro_f1',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    **Key Finding:** Minimal degradation vs holdout (Δmacro F1 ≤ 1.5%) confirms models generalize to future periods. 
    Logistic Regression shows best chronological stability.
    """)

# ============================================================
# PAGE 5: DATA EXPLORER
# ============================================================
elif page == " Data Explorer":
    st.title(" Data Explorer")
    st.markdown("Explore the real TTC 2024 dataset (100,316 records).")
    
    # Summary stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Delayed", f"{df['delay_label'].sum():,} ({df['delay_label'].mean():.1%})")
    with col3:
        st.metric("Date Range", "Jan–Dec 2024")
    with col4:
        st.metric("Routes", df['route_id'].nunique())
    
    # Delay rate by mode
    st.subheader("Delay Rate by Mode")
    mode_stats = df.groupby('route_type').agg(
        records=('delay_label', 'count'),
        delayed=('delay_label', 'sum'),
        delay_rate=('delay_label', 'mean')
    ).reset_index()
    
    fig = px.bar(mode_stats, x='route_type', y='delay_rate', 
                 text='delay_rate', color='delay_rate',
                 color_continuous_scale='RdYlGn_r')
    fig.update_traces(texttemplate='%{text:.1%}')
    st.plotly_chart(fig, use_container_width=True)
    
    # Delay by hour
    st.subheader("Delay Rate by Hour of Day")
    hour_stats = df.groupby('hour')['delay_label'].mean().reset_index()
    fig = px.line(hour_stats, x='hour', y='delay_label', markers=True,
                  labels={'delay_label': 'Delay Rate', 'hour': 'Hour'})
    fig.update_layout(xaxis=dict(tickmode='linear', dtick=1))
    st.plotly_chart(fig, use_container_width=True)
    
    # Delay by month
    st.subheader("Delay Rate by Month")
    month_stats = df.groupby('month')['delay_label'].mean().reset_index()
    fig = px.bar(month_stats, x='month', y='delay_label',
                 labels={'delay_label': 'Delay Rate', 'month': 'Month'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Top incident types
    st.subheader("Top 15 Incident Types")
    incident_stats = df['incident'].value_counts().head(15).reset_index()
    incident_stats.columns = ['incident', 'count']
    fig = px.bar(incident_stats, x='count', y='incident', orientation='h')
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Raw data sample
    st.subheader("Sample Records")
    st.dataframe(df.sample(10)[['timestamp', 'route_type', 'route_id', 'direction', 'location', 'incident', 'delay_minutes', 'delay_label']].sort_values('timestamp'), use_container_width=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**Data Source:** TTC Open Data + Environment Canada")
st.sidebar.markdown("**Best Model:** Random Forest (Balanced Acc: 84.66%, Macro F1: 84.59%)")