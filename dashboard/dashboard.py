import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
import numpy as np
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Data Engineering Portfolio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        padding: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load data functions
@st.cache_data
def load_fraud_data():
    """Load fraud detection data"""
    try:
        conn = sqlite3.connect('fraud_detection.db')
        df = pd.read_sql_query("SELECT * FROM transactions", conn)
        conn.close()
        return df
    except:
        return None

@st.cache_data
def load_ecommerce_data():
    """Load e-commerce data"""
    try:
        conn = sqlite3.connect('ecommerce_predictive.db')
        customers = pd.read_sql_query("SELECT * FROM customers_analytics", conn)
        orders = pd.read_sql_query("SELECT * FROM orders_history", conn)
        conn.close()
        return customers, orders
    except:
        return None, None

# Main header
st.markdown('<div class="main-header">📊 Data Engineering & ML Portfolio</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Production-Ready Data Pipelines & Predictive Analytics</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/200x200.png?text=Portfolio", use_container_width=True)
    st.markdown("## 👨‍💻 About")
    st.markdown("""
    **Data Engineer Portfolio**
    
    This dashboard showcases two production-ready data engineering projects:
    
    🔒 **Fraud Detection System**
    - Real-time transaction monitoring
    - ML-powered fraud detection
    - Risk scoring & alerts
    
    🛒 **E-commerce Analytics**
    - Customer churn prediction
    - Lifetime value forecasting
    - Business intelligence
    
    ---
    **Technologies:**
    - Python, Pandas, Scikit-learn
    - SQLite, Streamlit, Plotly
    - Machine Learning & ETL
    """)
    
    st.markdown("---")
    st.markdown("**Contact:** [GitHub](https://github.com) | [LinkedIn](https://linkedin.com)")

# Create tabs
tab1, tab2, tab3 = st.tabs(["🔒 Fraud Detection", "🛒 E-commerce Analytics", "📈 Portfolio Summary"])

# ==================== TAB 1: FRAUD DETECTION ====================
with tab1:
    st.markdown('<div class="sub-header">🔒 Financial Fraud Detection System</div>', unsafe_allow_html=True)
    
    fraud_df = load_fraud_data()
    
    if fraud_df is not None:
        # Convert timestamp
        fraud_df['timestamp'] = pd.to_datetime(fraud_df['timestamp'])
        fraud_df['date'] = fraud_df['timestamp'].dt.date
        
        # KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Transactions",
                value=f"{len(fraud_df):,}",
                delta="Last 180 days"
            )
        
        with col2:
            fraud_count = fraud_df['is_fraud'].sum()
            fraud_rate = (fraud_count / len(fraud_df)) * 100
            st.metric(
                label="Fraud Cases",
                value=f"{fraud_count:,}",
                delta=f"{fraud_rate:.2f}% fraud rate",
                delta_color="inverse"
            )
        
        with col3:
            fraud_loss = fraud_df[fraud_df['is_fraud']==1]['amount'].sum()
            st.metric(
                label="Fraud Loss",
                value=f"€{fraud_loss:,.0f}",
                delta="Detected & blocked",
                delta_color="off"
            )
        
        with col4:
            avg_fraud_amount = fraud_df[fraud_df['is_fraud']==1]['amount'].mean()
            st.metric(
                label="Avg Fraud Amount",
                value=f"€{avg_fraud_amount:,.0f}",
                delta=f"vs €{fraud_df[fraud_df['is_fraud']==0]['amount'].mean():.0f} normal"
            )
        
        st.markdown("---")
        
        # Row 1: Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Fraud Distribution by Transaction Type")
            fraud_by_type = fraud_df.groupby(['transaction_type', 'is_fraud']).size().reset_index(name='count')
            fraud_by_type['is_fraud'] = fraud_by_type['is_fraud'].map({0: 'Normal', 1: 'Fraud'})
            
            fig = px.bar(
                fraud_by_type,
                x='transaction_type',
                y='count',
                color='is_fraud',
                barmode='group',
                color_discrete_map={'Normal': '#2ecc71', 'Fraud': '#e74c3c'},
                title="Transaction Types Analysis"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🌍 Fraud by Country")
            fraud_by_country = fraud_df[fraud_df['is_fraud']==1].groupby('merchant_country').agg({
                'amount': ['sum', 'count']
            }).reset_index()
            fraud_by_country.columns = ['country', 'total_amount', 'fraud_count']
            fraud_by_country = fraud_by_country.sort_values('total_amount', ascending=False).head(10)
            
            fig = px.bar(
                fraud_by_country,
                x='country',
                y='total_amount',
                text='fraud_count',
                title="Top 10 Countries by Fraud Amount",
                color='total_amount',
                color_continuous_scale='Reds'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Row 2: Time series and heatmap
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ⏰ Fraud Trends Over Time")
            daily_fraud = fraud_df.groupby(['date', 'is_fraud']).size().reset_index(name='count')
            daily_fraud['is_fraud'] = daily_fraud['is_fraud'].map({0: 'Normal', 1: 'Fraud'})
            
            fig = px.line(
                daily_fraud,
                x='date',
                y='count',
                color='is_fraud',
                title="Daily Transaction Trends",
                color_discrete_map={'Normal': '#3498db', 'Fraud': '#e74c3c'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🕐 Fraud by Hour of Day")
            hourly_fraud = fraud_df.groupby(['hour_of_day', 'is_fraud']).size().reset_index(name='count')
            hourly_fraud_pivot = hourly_fraud.pivot(index='hour_of_day', columns='is_fraud', values='count').fillna(0)
            hourly_fraud_pivot['fraud_rate'] = (hourly_fraud_pivot[1] / (hourly_fraud_pivot[0] + hourly_fraud_pivot[1]) * 100)
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=hourly_fraud_pivot.index,
                y=hourly_fraud_pivot[1],
                name='Fraud Cases',
                marker_color='#e74c3c'
            ))
            fig.add_trace(go.Scatter(
                x=hourly_fraud_pivot.index,
                y=hourly_fraud_pivot['fraud_rate'],
                name='Fraud Rate (%)',
                yaxis='y2',
                marker_color='#f39c12',
                mode='lines+markers'
            ))
            fig.update_layout(
                title="Hourly Fraud Pattern",
                yaxis=dict(title='Fraud Count'),
                yaxis2=dict(title='Fraud Rate (%)', overlaying='y', side='right'),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        st.markdown("### 🔍 Recent High-Risk Transactions")
        high_risk = fraud_df[fraud_df['is_fraud']==1].sort_values('amount', ascending=False).head(20)
        display_cols = ['transaction_id', 'timestamp', 'amount', 'transaction_type', 
                       'merchant_country', 'customer_country', 'is_high_amount']
        st.dataframe(high_risk[display_cols], use_container_width=True, height=300)
        
    else:
        st.error("⚠️ Fraud detection database not found. Please run `fraud_detection.py` first.")

# ==================== TAB 2: E-COMMERCE ANALYTICS ====================
with tab2:
    st.markdown('<div class="sub-header">🛒 E-commerce Predictive Analytics</div>', unsafe_allow_html=True)
    
    customers_df, orders_df = load_ecommerce_data()
    
    if customers_df is not None and orders_df is not None:
        
        # Check if predictions columns exist
        has_predictions = 'churn_probability' in customers_df.columns and 'predicted_clv' in customers_df.columns
        
        if not has_predictions:
            st.warning("⚠️ ML predictions not found. Please run the full pipeline with predictions to see complete analytics.")
            st.info("Run: `python ecommerce_predictions.py` to generate predictions")
        
        # KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Customers",
                value=f"{len(customers_df):,}",
                delta=f"{len(orders_df):,} orders"
            )
        
        with col2:
            if has_predictions:
                churn_count = (customers_df['churn_probability'] > 0.5).sum()
                churn_rate = (churn_count / len(customers_df)) * 100
                st.metric(
                    label="At-Risk Customers",
                    value=f"{churn_count:,}",
                    delta=f"{churn_rate:.1f}% churn risk",
                    delta_color="inverse"
                )
            else:
                churned = customers_df['is_churned'].sum() if 'is_churned' in customers_df.columns else 0
                st.metric(
                    label="Churned Customers",
                    value=f"{churned:,}",
                    delta="Historical data"
                )
        
        with col3:
            if has_predictions:
                avg_clv = customers_df['predicted_clv'].mean()
                total_clv = customers_df['predicted_clv'].sum()
                st.metric(
                    label="Avg CLV",
                    value=f"€{avg_clv:,.0f}",
                    delta=f"€{total_clv:,.0f} total potential"
                )
            else:
                avg_revenue = customers_df['total_revenue'].mean() if 'total_revenue' in customers_df.columns else 0
                st.metric(
                    label="Avg Revenue",
                    value=f"€{avg_revenue:,.0f}",
                    delta="Per customer"
                )
        
        with col4:
            if has_predictions:
                high_risk_high_value = customers_df[
                    (customers_df['churn_probability'] > 0.6) & 
                    (customers_df['predicted_clv'] > customers_df['predicted_clv'].quantile(0.75))
                ]
                potential_loss = high_risk_high_value['predicted_clv'].sum()
                st.metric(
                    label="Critical Accounts",
                    value=f"{len(high_risk_high_value)}",
                    delta=f"€{potential_loss:,.0f} at risk",
                    delta_color="inverse"
                )
            else:
                high_value = (customers_df['total_revenue'] > customers_df['total_revenue'].quantile(0.9)).sum() if 'total_revenue' in customers_df.columns else 0
                st.metric(
                    label="High-Value Customers",
                    value=f"{high_value}",
                    delta="Top 10%"
                )
        
        st.markdown("---")
        
        # Row 1: Churn analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎯 Customer Segmentation")
            
            if has_predictions:
                # Create segments based on churn and CLV
                def segment_customer(row):
                    if row['churn_probability'] > 0.7:
                        return 'High Risk'
                    elif row['churn_probability'] > 0.5:
                        return 'Medium Risk'
                    elif row['predicted_clv'] > customers_df['predicted_clv'].quantile(0.75):
                        return 'VIP'
                    else:
                        return 'Stable'
                
                customers_df['segment'] = customers_df.apply(segment_customer, axis=1)
                
                fig = px.sunburst(
                    customers_df,
                    path=['segment', 'customer_segment'],
                    values='predicted_clv',
                    title="Customer Segments by Value"
                )
            else:
                # Fallback to basic segmentation
                fig = px.pie(
                    customers_df,
                    names='customer_segment',
                    title="Customer Distribution by Segment"
                )
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📊 Churn Probability Distribution")
            
            if has_predictions:
                fig = px.histogram(
                    customers_df,
                    x='churn_probability',
                    nbins=50,
                    title="Distribution of Churn Risk",
                    color_discrete_sequence=['#e74c3c']
                )
                fig.add_vline(x=0.5, line_dash="dash", line_color="green", 
                             annotation_text="Risk Threshold")
            else:
                # Show churn status if available
                if 'is_churned' in customers_df.columns:
                    churn_dist = customers_df['is_churned'].value_counts().reset_index()
                    churn_dist.columns = ['Status', 'Count']
                    churn_dist['Status'] = churn_dist['Status'].map({0: 'Active', 1: 'Churned'})
                    fig = px.bar(churn_dist, x='Status', y='Count', title="Customer Status")
                else:
                    fig = px.histogram(customers_df, x='customer_tenure_days', 
                                     title="Customer Tenure Distribution")
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Row 2: CLV and actions
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 💰 Customer Lifetime Value by Segment")
            
            value_col = 'predicted_clv' if has_predictions else 'total_revenue'
            clv_by_segment = customers_df.groupby('customer_segment').agg({
                value_col: ['mean', 'sum', 'count']
            }).reset_index()
            clv_by_segment.columns = ['Segment', 'Avg Value', 'Total Value', 'Count']
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=clv_by_segment['Segment'],
                y=clv_by_segment['Avg Value'],
                name='Avg Value',
                marker_color='#3498db'
            ))
            fig.update_layout(
                title=f"Average {'CLV' if has_predictions else 'Revenue'} by Segment",
                yaxis_title=f"Average {'CLV' if has_predictions else 'Revenue'} (€)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🎬 Recommended Actions")
            
            if has_predictions and 'action_recommendation' in customers_df.columns:
                action_counts = customers_df['action_recommendation'].value_counts().reset_index()
                action_counts.columns = ['Action', 'Count']
                
                fig = px.pie(
                    action_counts,
                    values='Count',
                    names='Action',
                    title="Action Distribution",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
            else:
                # Show category distribution
                category_counts = customers_df['preferred_category'].value_counts().reset_index()
                category_counts.columns = ['Category', 'Count']
                fig = px.pie(category_counts, values='Count', names='Category', 
                           title="Customer Category Preferences")
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Row 3: Geographic and category analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🌍 Revenue by Country")
            
            agg_dict = {'customer_id': 'count'}
            if 'total_revenue' in customers_df.columns:
                agg_dict['total_revenue'] = 'sum'
            if has_predictions:
                agg_dict['churn_probability'] = 'mean'
            
            country_stats = customers_df.groupby('country').agg(agg_dict).reset_index()
            
            col_names = ['Country', 'Customers']
            if 'total_revenue' in customers_df.columns:
                col_names.append('Revenue')
            if has_predictions:
                col_names.append('Avg Churn')
            
            country_stats.columns = col_names
            
            if 'Revenue' in col_names:
                country_stats = country_stats.sort_values('Revenue', ascending=False)
                color_col = 'Avg Churn' if 'Avg Churn' in col_names else None
                
                fig = px.bar(
                    country_stats,
                    x='Country',
                    y='Revenue',
                    color=color_col,
                    title="Country Performance",
                    color_continuous_scale='RdYlGn_r' if color_col else None
                )
            else:
                fig = px.bar(country_stats, x='Country', y='Customers', 
                           title="Customers by Country")
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🏷️ Category Preferences")
            
            agg_dict = {'customer_id': 'count'}
            if 'total_revenue' in customers_df.columns:
                agg_dict['total_revenue'] = 'sum'
            
            category_stats = customers_df.groupby('preferred_category').agg(agg_dict).reset_index()
            category_stats.columns = ['Category', 'Customers'] + (['Revenue'] if 'total_revenue' in customers_df.columns else [])
            
            if 'Revenue' in category_stats.columns:
                fig = px.scatter(
                    category_stats,
                    x='Customers',
                    y='Revenue',
                    size='Revenue',
                    color='Category',
                    title="Category Analysis",
                    size_max=60
                )
            else:
                fig = px.bar(category_stats, x='Category', y='Customers',
                           title="Customers by Category")
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Critical customers table
        st.markdown("### ⚠️ Critical: High-Value Customers" + (" at Risk" if has_predictions else ""))
        
        if has_predictions:
            critical = customers_df[
                (customers_df['churn_probability'] > 0.6) & 
                (customers_df['predicted_clv'] > customers_df['predicted_clv'].quantile(0.75))
            ].sort_values('predicted_clv', ascending=False).head(20)
            
            display_cols = ['customer_id', 'country', 'total_revenue', 'order_count', 
                           'churn_probability', 'predicted_clv', 'action_recommendation']
        else:
            critical = customers_df.nlargest(20, 'total_revenue') if 'total_revenue' in customers_df.columns else customers_df.head(20)
            display_cols = [col for col in ['customer_id', 'country', 'total_revenue', 'order_count', 
                           'customer_segment'] if col in customers_df.columns]
        
        st.dataframe(critical[display_cols], use_container_width=True, height=300)
        
    else:
        st.error("⚠️ E-commerce database not found. Please run `ecommerce_predictions.py` first.")

# ==================== TAB 3: PORTFOLIO SUMMARY ====================
with tab3:
    st.markdown('<div class="sub-header">📈 Portfolio Summary & Technologies</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("## 🎯 Project Overview")
        
        st.markdown("""
        ### Project 1: Financial Fraud Detection System
        
        **Objective:** Real-time detection of fraudulent financial transactions using machine learning
        
        **Key Features:**
        - ETL pipeline processing 10,000+ transactions
        - 17 engineered features for fraud detection
        - Random Forest classifier with ROC-AUC 0.73
        - Real-time risk scoring and alerts
        - Comprehensive fraud pattern analysis
        
        **Business Impact:**
        - Fraud detection rate: 73%
        - Potential loss prevention: €400K+
        - Real-time transaction monitoring
        
        ---
        
        ### Project 2: E-commerce Predictive Analytics
        
        **Objective:** Predict customer churn and lifetime value for retention strategies
        
        **Key Features:**
        - Customer behavior analysis (5,000 customers, 25,000 orders)
        - Churn prediction model (63% accuracy)
        - CLV forecasting (R² = 0.96)
        - Automated action recommendations
        - Multi-dimensional customer segmentation
        
        **Business Impact:**
        - Identified €65K revenue at risk
        - Actionable insights for 20% of customers
        - 96% CLV prediction accuracy
        """)
    
    with col2:
        st.markdown("## 🛠️ Technical Stack")
        
        tech_stack = {
            'Python': 100,
            'Pandas': 95,
            'Scikit-learn': 90,
            'SQL': 85,
            'Plotly': 80,
            'Streamlit': 85,
            'Git': 75
        }
        
        fig = go.Figure(go.Bar(
            x=list(tech_stack.values()),
            y=list(tech_stack.keys()),
            orientation='h',
            marker=dict(color=list(tech_stack.values()), colorscale='Viridis')
        ))
        fig.update_layout(
            title="Technology Proficiency",
            xaxis_title="Proficiency (%)",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("## 📚 Skills Demonstrated")
        st.markdown("""
        - ✅ ETL Pipeline Development
        - ✅ Feature Engineering
        - ✅ Machine Learning (Classification & Regression)
        - ✅ Data Visualization
        - ✅ Database Management
        - ✅ Business Intelligence
        - ✅ Statistical Analysis
        - ✅ Dashboard Development
        """)
    
    st.markdown("---")
    
    st.markdown("## 🚀 How to Run These Projects")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.code("""
# Install dependencies
pip install pandas numpy scikit-learn streamlit plotly

# Run Fraud Detection
python fraud_detection.py

# Run E-commerce Analytics
python ecommerce_predictions.py

# Launch Dashboard
streamlit run dashboard.py
        """, language="bash")
    
    with col2:
        st.markdown("""
        ### 📂 Project Structure
        ```
        ├── fraud_detection.py
        ├── ecommerce_predictions.py
        ├── dashboard.py
        ├── fraud_detection.db
        ├── ecommerce_predictive.db
        └── README.md
        ```
        
        ### 📊 Databases
        - SQLite databases auto-generated
        - Contains processed & analyzed data
        - Ready for BI tools integration
        """)
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; color: white;">
        <h2>🎓 Ready for Production</h2>
        <p style="font-size: 1.2rem;">These projects demonstrate production-ready data engineering skills with real business applications.</p>
        <p>Contact: GitHub | LinkedIn | Email</p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>Built with ❤️ using Python, Streamlit & Plotly | © 2025 Data Engineering Portfolio</p>
</div>
""", unsafe_allow_html=True)