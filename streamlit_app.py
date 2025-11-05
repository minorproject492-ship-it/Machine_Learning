import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI Food Wastage Predictor",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
    }
    .prediction-result {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
        border: 2px solid #4CAF50;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        color: white;
    }
    .prediction-result h1 {
        color: #FFD700 !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin: 1rem 0;
    }
    .prediction-result h2 {
        color: #FFFFFF !important;
        margin-bottom: 1rem;
    }
    .prediction-result h3 {
        color: #E8F5E8 !important;
        margin: 0.5rem 0;
    }
    .prediction-result p {
        color: #FFFFFF !important;
        font-size: 1.1rem;
        margin: 0.5rem 0;
    }
    .sidebar-info {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)

# App title
st.markdown('<h1 class="main-header">🍽️ AI Food Wastage Detection & Reduction</h1>', unsafe_allow_html=True)
st.markdown("### Predict and reduce food wastage using machine learning")

# Sidebar for navigation
st.sidebar.title("🔧 Navigation")
page = st.sidebar.selectbox("Choose a page:", [
    "🏠 Home & Prediction", 
    "📊 Data Analysis", 
    "🤖 Model Performance", 
    "📈 Feature Importance",
    "ℹ️ About"
])

@st.cache_data
def load_and_prepare_data():
    """Load and prepare the dataset"""
    try:
        df = pd.read_csv('food_wastage_data.csv')
        
        # Create encoded dataset
        df_encoded = df.copy()
        categorical_columns = ['Type_of_Food', 'Event_Type', 'Storage_Conditions', 
                              'Purchase_History', 'Seasonality', 'Pricing']
        
        label_encoders = {}
        for column in categorical_columns:
            le = LabelEncoder()
            df_encoded[f'{column}_encoded'] = le.fit_transform(df_encoded[column])
            label_encoders[column] = le
        
        # Remove outliers
        numerical_features = ['Number_of_Guests', 'Quantity_of_Food']
        df_clean = df_encoded.copy()
        
        for col in numerical_features:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        
        # Scale features
        scaler = RobustScaler()
        scaled_features = ['Number_of_Guests', 'Quantity_of_Food'] + [f'{col}_encoded' for col in categorical_columns]
        
        df_scaled = df_clean.copy()
        df_scaled[scaled_features] = scaler.fit_transform(df_clean[scaled_features])
        
        return df, df_scaled, label_encoders, scaler, scaled_features, categorical_columns
        
    except FileNotFoundError:
        st.error("❌ Dataset file 'food_wastage_data.csv' not found. Please ensure the file is in the correct directory.")
        return None, None, None, None, None, None

@st.cache_resource
def train_model(df_scaled, scaled_features):
    """Train the Random Forest model"""
    X = df_scaled[scaled_features]
    y = df_scaled['Wastage_Food_Amount']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    return model, {'r2': r2, 'mse': mse, 'mae': mae, 'rmse': np.sqrt(mse)}, X_test, y_test, y_pred

# Load data and train model
df, df_scaled, label_encoders, scaler, scaled_features, categorical_columns = load_and_prepare_data()

if df is not None:
    model, metrics, X_test, y_test, y_pred = train_model(df_scaled, scaled_features)
    
    # HOME & PREDICTION PAGE
    if page == "🏠 Home & Prediction":
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("🎯 Make a Prediction")
            
            with st.form("prediction_form"):
                st.markdown("##### Event Details")
                
                # Input fields
                col_a, col_b = st.columns(2)
                
                with col_a:
                    type_of_food = st.selectbox("🥗 Type of Food", 
                                              options=['Meat', 'Vegetables', 'Fruits', 'Baked Goods', 'Dairy Products'])
                    
                    event_type = st.selectbox("🎉 Event Type", 
                                            options=['Corporate', 'Birthday', 'Wedding', 'Social Gathering'])
                    
                    storage_conditions = st.selectbox("🌡️ Storage Conditions", 
                                                    options=['Refrigerated', 'Room Temperature'])
                
                with col_b:
                    purchase_history = st.selectbox("🛒 Purchase History", 
                                                  options=['Regular', 'Occasional'])
                    
                    seasonality = st.selectbox("🌍 Seasonality", 
                                             options=['All Seasons', 'Winter', 'Summer'])
                    
                    pricing = st.selectbox("💰 Pricing", 
                                         options=['Low', 'Moderate', 'High'])
                
                st.markdown("##### Quantity Details")
                col_c, col_d = st.columns(2)
                
                with col_c:
                    num_guests = st.slider("👥 Number of Guests", 
                                         min_value=50, max_value=500, value=300, step=10)
                
                with col_d:
                    quantity_food = st.slider("🍽️ Quantity of Food (units)", 
                                            min_value=100, max_value=600, value=400, step=10)
                
                submitted = st.form_submit_button("🔮 Predict Food Wastage", use_container_width=True)
                
                if submitted:
                    # Prepare input data
                    input_data = {
                        'Number_of_Guests': num_guests,
                        'Quantity_of_Food': quantity_food,
                        'Type_of_Food_encoded': label_encoders['Type_of_Food'].transform([type_of_food])[0],
                        'Event_Type_encoded': label_encoders['Event_Type'].transform([event_type])[0],
                        'Storage_Conditions_encoded': label_encoders['Storage_Conditions'].transform([storage_conditions])[0],
                        'Purchase_History_encoded': label_encoders['Purchase_History'].transform([purchase_history])[0],
                        'Seasonality_encoded': label_encoders['Seasonality'].transform([seasonality])[0],
                        'Pricing_encoded': label_encoders['Pricing'].transform([pricing])[0]
                    }
                    
                    # Scale the input
                    input_df = pd.DataFrame([input_data])
                    input_scaled = scaler.transform(input_df)
                    
                    # Make prediction
                    prediction = model.predict(input_scaled)[0]
                    
                    # Calculate wastage percentage
                    wastage_percentage = (prediction / quantity_food) * 100
                    
                    st.markdown(f"""
                    <div class="prediction-result">
                        <h2>🎯 Prediction Results</h2>
                        <h1 style="color: #d73502; font-size: 3rem;">{prediction:.1f} units</h1>
                        <h3>Expected Food Wastage</h3>
                        <p><strong>Wastage Percentage:</strong> {wastage_percentage:.1f}%</p>
                        <p><strong>Food Saved:</strong> {quantity_food - prediction:.1f} units</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Recommendations
                    st.subheader("💡 Recommendations to Reduce Wastage")
                    
                    recommendations = []
                    if wastage_percentage > 15:
                        recommendations.append("⚠️ High wastage predicted! Consider reducing food quantity.")
                    if pricing == 'Low':
                        recommendations.append("💰 Consider moderate pricing to reduce wastage.")
                    if storage_conditions == 'Room Temperature':
                        recommendations.append("🌡️ Use refrigerated storage to minimize spoilage.")
                    if num_guests > 400:
                        recommendations.append("👥 Large events need better portion planning.")
                    
                    if not recommendations:
                        recommendations.append("✅ Great planning! Low wastage expected.")
                    
                    for rec in recommendations:
                        st.success(rec)
        
        with col2:
            st.subheader("📊 Model Insights")
            
            # Display model metrics
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("🎯 Model Accuracy (R²)", f"{metrics['r2']:.3f}")
                st.metric("📉 Mean Abs Error", f"{metrics['mae']:.2f}")
            
            with col_m2:
                st.metric("🔍 RMSE", f"{metrics['rmse']:.2f}")
                st.metric("📊 MSE", f"{metrics['mse']:.2f}")
            
            # Feature importance chart
            feature_importance = pd.DataFrame({
                'feature': scaled_features,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=True)
            
            # Clean feature names for display
            feature_importance['clean_feature'] = feature_importance['feature'].str.replace('_encoded', '')
            
            fig = px.bar(feature_importance, 
                        x='importance', 
                        y='clean_feature', 
                        title="🔍 Feature Importance",
                        labels={'importance': 'Importance Score', 'clean_feature': 'Features'},
                        color='importance',
                        color_continuous_scale='Viridis')
            
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    # DATA ANALYSIS PAGE
    elif page == "📊 Data Analysis":
        st.subheader("📊 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📋 Total Records", len(df))
        with col2:
            st.metric("📊 Features", len(df.columns)-1)
        with col3:
            st.metric("🎯 Avg Wastage", f"{df['Wastage_Food_Amount'].mean():.1f}")
        with col4:
            st.metric("📈 Max Wastage", f"{df['Wastage_Food_Amount'].max():.0f}")
        
        # Data visualization tabs
        tab1, tab2, tab3 = st.tabs(["📈 Distributions", "🔗 Correlations", "📊 Categorical Analysis"])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                # Wastage distribution
                fig1 = px.histogram(df, x='Wastage_Food_Amount', 
                                  title="Distribution of Food Wastage",
                                  nbins=30, color_discrete_sequence=['#2E8B57'])
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                # Number of guests vs wastage
                fig2 = px.scatter(df, x='Number_of_Guests', y='Wastage_Food_Amount',
                                title="Guests vs Food Wastage",
                                color='Pricing', size='Quantity_of_Food')
                st.plotly_chart(fig2, use_container_width=True)
        
        with tab2:
            # Correlation heatmap
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            correlation_matrix = df[numeric_cols].corr()
            
            fig3 = px.imshow(correlation_matrix, 
                           title="Feature Correlation Matrix",
                           color_continuous_scale='RdBu_r',
                           aspect="auto")
            st.plotly_chart(fig3, use_container_width=True)
        
        with tab3:
            # Categorical analysis
            col1, col2 = st.columns(2)
            
            with col1:
                # Wastage by food type
                wastage_by_type = df.groupby('Type_of_Food')['Wastage_Food_Amount'].mean().reset_index()
                fig4 = px.bar(wastage_by_type, x='Type_of_Food', y='Wastage_Food_Amount',
                            title="Average Wastage by Food Type",
                            color='Wastage_Food_Amount', color_continuous_scale='Reds')
                st.plotly_chart(fig4, use_container_width=True)
            
            with col2:
                # Wastage by pricing
                fig5 = px.box(df, x='Pricing', y='Wastage_Food_Amount',
                            title="Wastage Distribution by Pricing",
                            color='Pricing')
                st.plotly_chart(fig5, use_container_width=True)
    
    # MODEL PERFORMANCE PAGE
    elif page == "🤖 Model Performance":
        st.subheader("🤖 Model Performance Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Actual vs Predicted
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(x=y_test, y=y_pred, mode='markers',
                                    name='Predictions', marker=dict(color='blue', opacity=0.6)))
            fig1.add_trace(go.Scatter(x=[y_test.min(), y_test.max()], 
                                    y=[y_test.min(), y_test.max()],
                                    mode='lines', name='Perfect Prediction',
                                    line=dict(color='red', dash='dash')))
            fig1.update_layout(title="Actual vs Predicted Values",
                             xaxis_title="Actual Wastage",
                             yaxis_title="Predicted Wastage")
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Residuals plot
            residuals = y_test - y_pred
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=y_pred, y=residuals, mode='markers',
                                    marker=dict(color='green', opacity=0.6)))
            fig2.add_hline(y=0, line_dash="dash", line_color="red")
            fig2.update_layout(title="Residuals Plot",
                             xaxis_title="Predicted Wastage",
                             yaxis_title="Residuals")
            st.plotly_chart(fig2, use_container_width=True)
        
        # Performance metrics
        st.subheader("📊 Detailed Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🎯 R² Score", f"{metrics['r2']:.4f}")
        with col2:
            st.metric("📉 MAE", f"{metrics['mae']:.4f}")
        with col3:
            st.metric("🔍 RMSE", f"{metrics['rmse']:.4f}")
        with col4:
            st.metric("📊 MSE", f"{metrics['mse']:.4f}")
        
        # Error distribution
        fig3 = px.histogram(residuals, title="Distribution of Prediction Errors",
                          nbins=30, color_discrete_sequence=['#FFA500'])
        st.plotly_chart(fig3, use_container_width=True)
    
    # FEATURE IMPORTANCE PAGE
    elif page == "📈 Feature Importance":
        st.subheader("📈 Feature Importance Analysis")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': [f.replace('_encoded', '') for f in scaled_features],
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig1 = px.bar(feature_importance, x='importance', y='feature',
                        title="Feature Importance Ranking",
                        color='importance', color_continuous_scale='Viridis',
                        orientation='h')
            fig1.update_layout(height=500)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            st.subheader("🔍 Key Insights")
            for idx, row in feature_importance.head(5).iterrows():
                st.markdown(f"""
                <div class="metric-card">
                    <h4>{row['feature']}</h4>
                    <p><strong>{row['importance']:.3f}</strong></p>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
        
        # Feature correlations with target
        st.subheader("🔗 Feature Correlations with Wastage")
        
        correlation_with_target = df_scaled[scaled_features + ['Wastage_Food_Amount']].corr()['Wastage_Food_Amount'].drop('Wastage_Food_Amount')
        correlation_df = pd.DataFrame({
            'feature': [f.replace('_encoded', '') for f in correlation_with_target.index],
            'correlation': correlation_with_target.values
        }).sort_values('correlation', key=abs, ascending=False)
        
        fig2 = px.bar(correlation_df, x='correlation', y='feature',
                    title="Feature Correlation with Food Wastage",
                    color='correlation', color_continuous_scale='RdBu_r',
                    orientation='h')
        st.plotly_chart(fig2, use_container_width=True)
    
    # ABOUT PAGE
    elif page == "ℹ️ About":
        st.subheader("ℹ️ About This Application")
        
        st.markdown("""
        ### 🍽️ AI Food Wastage Detection & Reduction System
        
        This interactive application uses machine learning to predict food wastage and provide actionable insights for reduction strategies.
        
        #### 🎯 **Key Features:**
        - **Predictive Modeling**: Uses Random Forest algorithm to predict food wastage
        - **Interactive Interface**: User-friendly Streamlit interface for easy predictions
        - **Data Analysis**: Comprehensive visualization of patterns and trends
        - **Feature Importance**: Understanding which factors most influence wastage
        - **Recommendations**: AI-powered suggestions to reduce wastage
        
        #### 📊 **Model Details:**
        - **Algorithm**: Random Forest Regressor
        - **Features**: 8 key factors including pricing, guest count, food type, etc.
        - **Accuracy**: R² Score of approximately 0.86
        - **Data Processing**: Includes outlier removal, encoding, and scaling
        
        #### 🌱 **Environmental Impact:**
        Reducing food wastage contributes to:
        - 🌍 Lower carbon footprint
        - 💧 Water conservation
        - 🗑️ Reduced landfill waste
        - 💰 Cost savings
        
        #### 🔧 **Technology Stack:**
        - **Python**: Core programming language
        - **Streamlit**: Web application framework
        - **Scikit-learn**: Machine learning library
        - **Plotly**: Interactive visualizations
        - **Pandas**: Data manipulation and analysis
        
        ---
        
        **Built with ❤️ for sustainable future**
        """)
        
        # Contact and credits
        st.subheader("📞 Contact & Credits")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### 👨‍💻 **Developer**
            - **Project**: AI Food Wastage Detection
            - **Framework**: Streamlit + ML
            - **Purpose**: Sustainability & Waste Reduction
            """)
        
        with col2:
            st.markdown("""
            #### 🤝 **Contribute**
            - Report issues or bugs
            - Suggest new features
            - Improve model accuracy
            - Add more data sources
            """)

else:
    st.error("❌ Unable to load the application. Please check if 'food_wastage_data.csv' is available.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>🍽️ AI Food Wastage Predictor | Reducing waste, one prediction at a time</div>",
    unsafe_allow_html=True
)