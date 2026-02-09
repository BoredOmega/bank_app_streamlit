import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go

# Configure the page
st.set_page_config(
    page_title="Bank Marketing Predictor",
    page_icon="🏦",
    layout="wide"
)

# Simple styling
st.markdown("""
    <style>
    .main {background-color: #f5f7fa;}
    h1 {color: #2c3e50; text-align: center;}
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 10px 24px;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# Load the saved model and scaler
@st.cache_resource
def load_model():
    """Load our trained model and preprocessing tools"""
    try:
        model = joblib.load('best_model.pkl')
        scaler = joblib.load('scaler.pkl')
        with open('feature_names.json', 'r') as f:
            feature_names = json.load(f)
        return model, scaler, feature_names
    except:
        st.error("⚠️ Please run the Jupyter notebook first to train the model!")
        return None, None, None

def preprocess_input(input_data, feature_names):
    """
    Convert user input into the format our model expects
    """
    # Create new features (same as training)
    input_data['contact_rate'] = input_data['previous'] / (input_data['campaign'] + 1)
    median_balance = 1500  # Use same median as training
    input_data['has_good_balance'] = (input_data['balance'] > median_balance).astype(int)
    input_data['is_young'] = (input_data['age'] < 30).astype(int)
    input_data['is_senior'] = (input_data['age'] >= 60).astype(int)
    
    # Convert categories to numbers (one-hot encoding)
    categorical_cols = ['job', 'marital', 'education', 'default', 'housing', 
                       'loan', 'contact', 'month', 'poutcome']
    input_encoded = pd.get_dummies(input_data, columns=categorical_cols, drop_first=True)
    
    # Make sure we have all the features the model expects
    for col in feature_names:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    
    # Keep only the features in the right order
    input_encoded = input_encoded[feature_names]
    
    return input_encoded

# Main app
def main():
    # Title
    st.markdown("# 🏦 Bank Marketing Prediction")
    st.markdown("### Predict if a customer will subscribe to a term deposit")
    
    # Load model
    model, scaler, feature_names = load_model()
    if model is None:
        st.stop()
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["🔮 Make Prediction", "📊 Batch Predictions", "ℹ️ About"])
    
    # TAB 1: Single Prediction
    with tab1:
        st.markdown("## Enter Customer Information")
        
        # Create input form in columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Personal Info")
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            job = st.selectbox("Job", ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 
                                       'management', 'retired', 'self-employed', 'services', 
                                       'student', 'technician', 'unemployed', 'unknown'])
            marital = st.selectbox("Marital Status", ['divorced', 'married', 'single'])
            education = st.selectbox("Education", ['primary', 'secondary', 'tertiary', 'unknown'])
        
        with col2:
            st.subheader("Financial Info")
            balance = st.number_input("Average Yearly Balance (€)", min_value=-10000, 
                                     max_value=100000, value=1500)
            default = st.selectbox("Has Credit Default?", ['no', 'yes'])
            housing = st.selectbox("Has Housing Loan?", ['no', 'yes'])
            loan = st.selectbox("Has Personal Loan?", ['no', 'yes'])
        
        with col3:
            st.subheader("Campaign Info")
            contact = st.selectbox("Contact Type", ['cellular', 'telephone', 'unknown'])
            month = st.selectbox("Month", ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                                          'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])
            duration = st.number_input("Call Duration (seconds)", min_value=0, 
                                      max_value=5000, value=180)
            campaign = st.number_input("Number of Contacts", min_value=1, max_value=50, value=2)
        
        col4, col5 = st.columns(2)
        with col4:
            day = st.number_input("Day of Month", min_value=1, max_value=31, value=15)
            pdays = st.number_input("Days Since Last Contact (-1 if never)", 
                                   min_value=-1, max_value=1000, value=-1)
        with col5:
            previous = st.number_input("Previous Contacts", min_value=0, max_value=50, value=0)
            poutcome = st.selectbox("Previous Outcome", ['failure', 'other', 'success', 'unknown'])
        
        # Predict button
        if st.button("🎯 PREDICT", use_container_width=True):
            # Create input dataframe
            input_data = pd.DataFrame({
                'age': [age], 'job': [job], 'marital': [marital], 'education': [education],
                'default': [default], 'balance': [balance], 'housing': [housing], 'loan': [loan],
                'contact': [contact], 'day': [day], 'month': [month], 'duration': [duration],
                'campaign': [campaign], 'pdays': [pdays], 'previous': [previous], 
                'poutcome': [poutcome]
            })
            
            try:
                # Preprocess
                input_processed = preprocess_input(input_data, feature_names)
                
                # Scale
                input_scaled = scaler.transform(input_processed)
                
                # Predict
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]
                
                # Show results
                st.markdown("---")
                st.markdown("## 🎯 Prediction Result")
                
                col_res1, col_res2 = st.columns(2)
                
                with col_res1:
                    if prediction == 1:
                        st.success("### ✅ LIKELY TO SUBSCRIBE")
                        st.markdown("This customer has a **high chance** of subscribing!")
                    else:
                        st.warning("### ❌ UNLIKELY TO SUBSCRIBE")
                        st.markdown("This customer has a **low chance** of subscribing.")
                
                with col_res2:
                    # Probability gauge
                    prob_yes = probability[1] * 100
                    
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=prob_yes,
                        title={'text': "Subscription Probability (%)"},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 30], 'color': "lightcoral"},
                                {'range': [30, 70], 'color': "lightyellow"},
                                {'range': [70, 100], 'color': "lightgreen"}
                            ],
                        }
                    ))
                    st.plotly_chart(fig, use_container_width=True)
                
                # Show probabilities
                st.markdown("### 📊 Detailed Probabilities")
                col_p1, col_p2 = st.columns(2)
                with col_p1:
                    st.metric("Will NOT Subscribe", f"{probability[0]*100:.1f}%")
                with col_p2:
                    st.metric("Will Subscribe", f"{probability[1]*100:.1f}%")
                
                # Recommendations
                st.markdown("### 💡 Recommendation")
                if prediction == 1:
                    st.info("""
                    **✅ High Priority Customer**
                    - Follow up with this customer
                    - Offer personalized term deposit benefits
                    - Allocate marketing resources here
                    """)
                else:
                    st.info("""
                    **⚠️ Low Priority Customer**
                    - Consider other products
                    - May need different approach
                    - Focus resources on higher-probability customers
                    """)
                    
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
    
    # TAB 2: Batch Predictions
    with tab2:
        st.markdown("## 📊 Batch Prediction Mode")
        st.markdown("Upload a CSV file with customer data for bulk predictions")
        
        # Sample template
        st.markdown("### Download Template")
        sample = pd.DataFrame({
            'age': [35, 42], 'job': ['management', 'technician'],
            'marital': ['married', 'single'], 'education': ['tertiary', 'secondary'],
            'default': ['no', 'no'], 'balance': [1500, 2000],
            'housing': ['yes', 'no'], 'loan': ['no', 'yes'],
            'contact': ['cellular', 'cellular'], 'day': [15, 20],
            'month': ['may', 'jun'], 'duration': [180, 250],
            'campaign': [2, 1], 'pdays': [-1, 30],
            'previous': [0, 2], 'poutcome': ['unknown', 'failure']
        })
        
        st.download_button(
            "📥 Download Template",
            sample.to_csv(index=False),
            "template.csv",
            "text/csv"
        )
        
        # Upload file
        uploaded = st.file_uploader("Upload CSV", type=['csv'])
        
        if uploaded:
            batch_data = pd.read_csv(uploaded)
            st.success(f"✅ Loaded {len(batch_data)} records")
            st.dataframe(batch_data.head())
            
            if st.button("🚀 Generate Predictions"):
                with st.spinner("Processing..."):
                    try:
                        # Process all rows
                        batch_processed = preprocess_input(batch_data, feature_names)
                        batch_scaled = scaler.transform(batch_processed)
                        
                        predictions = model.predict(batch_scaled)
                        probabilities = model.predict_proba(batch_scaled)[:, 1]
                        
                        # Add results
                        results = batch_data.copy()
                        results['Prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
                        results['Probability (%)'] = probabilities * 100
                        
                        st.markdown("### Results")
                        st.dataframe(results)
                        
                        # Summary
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Customers", len(results))
                        with col2:
                            likely = (predictions == 1).sum()
                            st.metric("Likely Subscribers", likely)
                        with col3:
                            rate = (likely / len(results)) * 100
                            st.metric("Conversion Rate", f"{rate:.1f}%")
                        
                        # Download
                        st.download_button(
                            "📥 Download Results",
                            results.to_csv(index=False),
                            "predictions.csv",
                            "text/csv"
                        )
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
    
    # TAB 3: About
    with tab3:
        st.markdown("## ℹ️ About This Model")
        
        st.markdown("""
        ### 🎯 What Does This App Do?
        This app predicts whether a bank customer will subscribe to a term deposit 
        based on their profile and previous interactions.
        
        ### 📊 How It Works
        1. **Machine Learning Model**: Trained on 4,500+ historical customer records
        2. **Algorithm**: Uses ensemble methods (Random Forest or Gradient Boosting)
        3. **Accuracy**: Optimized using ROC-AUC metric (handles imbalanced data well)
        
        ### 🔍 Important Features
        The model looks at:
        - **Call Duration**: How long the last call lasted
        - **Account Balance**: Customer's financial status
        - **Previous Campaigns**: Past marketing interactions
        - **Demographics**: Age, job, education
        - **Campaign Details**: When and how customer was contacted
        
        ### 📈 Evaluation Metrics
        - **ROC-AUC**: Measures how well we separate subscribers from non-subscribers
        - **Precision**: Of customers we predict will subscribe, how many actually do
        - **Recall**: Of customers who subscribe, how many do we correctly identify
        
        ### 💡 How to Use Predictions
        
        **High Probability (>70%):**
        - Priority customers - follow up immediately
        - Personalize offers
        - Allocate more resources
        
        **Medium Probability (30-70%):**
        - Standard approach
        - Monitor engagement
        - Consider timing
        
        **Low Probability (<30%):**
        - Low priority
        - Try different products
        - Minimal resource allocation
        
        ### ⚠️ Important Notes
        - Predictions are probabilities, not guarantees
        - Use alongside human judgment
        - Consider business context
        - Update model regularly with new data
        
        ### 🔒 Privacy
        No customer data is stored. All predictions are generated in real-time.
        """)
        
        st.markdown("---")
        st.markdown("*Developed for MLDP Project | Machine Learning & Data Science*")

if __name__ == "__main__":
    main()
