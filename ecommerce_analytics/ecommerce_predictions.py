import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class EcommercePredictiveAnalytics:
    """
    Production-Ready E-commerce Predictive Analytics Pipeline
    
    Predicts:
    1. Customer Churn (will customer leave?)
    2. Next Purchase Amount (how much will they spend?)
    3. Customer Lifetime Value
    
    Use cases:
    - Retention campaigns
    - Personalized marketing
    - Inventory planning
    - Revenue forecasting
    """
    
    def __init__(self, db_name='ecommerce_predictive.db'):
        self.db_name = db_name
        self.conn = None
        self.customers_df = None
        self.orders_df = None
        self.churn_model = None
        self.sales_model = None
        self.scaler = StandardScaler()
        print("[INFO] E-commerce Predictive Analytics Pipeline initialized\n")
    
    def connect_db(self):
        """Create database connection"""
        try:
            self.conn = sqlite3.connect(self.db_name)
            print("[SUCCESS] Connected to database")
        except Exception as e:
            print(f"[ERROR] Database connection failed: {e}")
    
    def generate_customer_data(self, n_customers=5000):
        """
        EXTRACT: Generate realistic customer and order data
        Based on real e-commerce patterns
        """
        print("[EXTRACT] Generating customer and order data...")
        
        np.random.seed(42)
        customers = []
        
        for i in range(n_customers):
            customer = {
                'customer_id': f'CUST_{i+1:06d}',
                'customer_age': np.random.randint(18, 75),
                'customer_tenure_days': np.random.randint(1, 2000),
                'total_orders': np.random.randint(1, 50),
                'total_spent': round(np.random.lognormal(mean=4.5, sigma=1.5), 2),
                'avg_order_value': round(np.random.lognormal(mean=3, sigma=1.2), 2),
                'country': np.random.choice(['France', 'Germany', 'UK', 'Spain', 'Italy']),
                'preferred_category': np.random.choice(['Electronics', 'Fashion', 'Home', 'Sports', 'Books']),
                'email_subscriber': np.random.choice([0, 1], p=[0.3, 0.7]),
                'has_returned_items': np.random.choice([0, 1], p=[0.7, 0.3]),
                'customer_segment': np.random.choice(['VIP', 'Regular', 'At-Risk']),
            }
            customers.append(customer)
        
        self.customers_df = pd.DataFrame(customers)
        print(f"[SUCCESS] Generated {len(self.customers_df)} customer profiles\n")
        
        return self.customers_df
    
    def generate_order_data(self, n_orders=25000):
        """Generate realistic order history"""
        print("[EXTRACT] Generating order history...")
        
        np.random.seed(42)
        orders = []
        
        categories = ['Electronics', 'Fashion', 'Home', 'Sports', 'Books']
        
        for i in range(n_orders):
            customer = self.customers_df.sample(1).iloc[0]
            order = {
                'order_id': f'ORD_{i+1:08d}',
                'customer_id': customer['customer_id'],
                'order_date': (datetime.now() - timedelta(days=np.random.randint(0, 730))).strftime("%Y-%m-%d"),
                'order_amount': round(np.random.lognormal(mean=3.2, sigma=1.1), 2),
                'product_category': np.random.choice(categories),
                'product_rating': round(np.random.uniform(1, 5), 1),
                'shipping_days': np.random.randint(1, 14),
                'is_returned': np.random.choice([0, 1], p=[0.85, 0.15]),
                'payment_method': np.random.choice(['Credit Card', 'PayPal', 'Bank Transfer']),
                'order_source': np.random.choice(['Website', 'App', 'Mobile']),
            }
            orders.append(order)
        
        self.orders_df = pd.DataFrame(orders)
        print(f"[SUCCESS] Generated {len(self.orders_df)} orders\n")
        
        return self.orders_df
    
    def transform_data(self):
        """
        TRANSFORM: Feature engineering and customer profiling
        """
        print("[TRANSFORM] Starting feature engineering...")
        
        # Convert dates
        self.orders_df['order_date'] = pd.to_datetime(self.orders_df['order_date'])
        
        # Calculate customer-level features from orders
        customer_metrics = self.orders_df.groupby('customer_id').agg({
            'order_id': 'count',
            'order_amount': ['sum', 'mean', 'std'],
            'product_rating': 'mean',
            'is_returned': ['sum', 'mean'],
            'shipping_days': 'mean'
        }).reset_index()
        
        customer_metrics.columns = [
            'customer_id', 'order_count_agg', 'total_revenue_agg', 'avg_order_value_agg',
            'order_value_std', 'avg_rating', 'total_returns', 'return_rate', 'avg_shipping_days'
        ]
        
        # Drop original columns that will conflict
        cols_to_drop = ['total_orders', 'total_spent', 'avg_order_value']
        self.customers_df = self.customers_df.drop(columns=cols_to_drop)
        
        # Merge with customer data
        self.customers_df = self.customers_df.merge(customer_metrics, on='customer_id', how='left')
        
        # Rename aggregated columns to simpler names
        self.customers_df.rename(columns={
            'order_count_agg': 'order_count',
            'total_revenue_agg': 'total_revenue',
            'avg_order_value_agg': 'avg_order_value'
        }, inplace=True)
        
        # Handle missing values
        self.customers_df.fillna({
            'order_value_std': 0,
            'total_returns': 0,
            'return_rate': 0,
            'avg_shipping_days': 5,
            'order_count': 0,
            'total_revenue': 0,
            'avg_order_value': 0,
            'avg_rating': 3.0
        }, inplace=True)
        
        # Target variables
        # Churn definition: no purchase in last 90 days
        last_purchase = self.orders_df.groupby('customer_id')['order_date'].max().reset_index()
        last_purchase.columns = ['customer_id', 'last_purchase_date']
        
        cutoff_date = self.orders_df['order_date'].max()
        last_purchase['days_since_purchase'] = (cutoff_date - last_purchase['last_purchase_date']).dt.days
        last_purchase['is_churned'] = (last_purchase['days_since_purchase'] > 90).astype(int)
        
        self.customers_df = self.customers_df.merge(last_purchase[['customer_id', 'is_churned']], 
                                                     on='customer_id', how='left')
        
        # Fill any NaN in is_churned with 0 (assume not churned if no data)
        self.customers_df['is_churned'].fillna(0, inplace=True)
        self.customers_df['is_churned'] = self.customers_df['is_churned'].astype(int)
        
        # Customer Lifetime Value (CLV) - target for regression
        self.customers_df['clv_score'] = (
            self.customers_df['total_revenue'] * 
            (1 - self.customers_df['return_rate']) * 
            (self.customers_df['avg_rating'] / 5)
        ).round(2)
        
        # Additional features
        self.customers_df['is_loyal'] = (self.customers_df['order_count'] >= 10).astype(int)
        self.customers_df['high_value'] = (self.customers_df['total_revenue'] > self.customers_df['total_revenue'].quantile(0.75)).astype(int)
        self.customers_df['at_risk'] = ((self.customers_df['return_rate'] > 0.3) & (self.customers_df['avg_rating'] < 3)).astype(int)
        
        print("[SUCCESS] Feature engineering completed")
        print(f"  Total customers: {len(self.customers_df)}")
        print(f"  Churned customers: {self.customers_df['is_churned'].sum()} ({self.customers_df['is_churned'].sum()/len(self.customers_df)*100:.1f}%)")
        print(f"  High-value customers: {self.customers_df['high_value'].sum()}")
        print(f"  At-risk customers: {self.customers_df['at_risk'].sum()}\n")
        
        return self.customers_df
    
    def load_data(self):
        """LOAD: Store data in database"""
        print("[LOAD] Storing data in database...")
        
        if self.conn is None:
            self.connect_db()
        
        try:
            self.customers_df.to_sql('customers_analytics', self.conn, if_exists='replace', index=False)
            self.orders_df.to_sql('orders_history', self.conn, if_exists='replace', index=False)
            self.conn.commit()
            print(f"[SUCCESS] Stored {len(self.customers_df)} customer profiles")
            print(f"[SUCCESS] Stored {len(self.orders_df)} orders\n")
        except Exception as e:
            print(f"[ERROR] Data loading failed: {e}")
    
    def train_churn_model(self):
        """
        MACHINE LEARNING: Train customer churn prediction model
        Predicts which customers are likely to leave
        """
        print("[ML] Training customer churn prediction model...")
        
        feature_columns = [
            'customer_age', 'customer_tenure_days', 'order_count', 'total_revenue',
            'avg_order_value', 'order_value_std', 'avg_rating', 'return_rate',
            'avg_shipping_days', 'email_subscriber', 'has_returned_items', 'is_loyal'
        ]
        
        # Make sure all features exist and have no NaN
        X = self.customers_df[feature_columns].copy()
        X.fillna(0, inplace=True)  # Fill any remaining NaN with 0
        
        y = self.customers_df['is_churned'].copy()
        y.fillna(0, inplace=True)  # Fill any NaN in target
        y = y.astype(int)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Gradient Boosting Classifier
        self.churn_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        
        self.churn_model.fit(X_train_scaled, y_train)
        
        y_pred = self.churn_model.predict(X_test_scaled)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"[SUCCESS] Churn model trained!")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}\n")
        
        return self.churn_model
    
    def train_sales_model(self):
        """
        MACHINE LEARNING: Train customer lifetime value prediction model
        Predicts how much a customer will spend
        """
        print("[ML] Training customer lifetime value prediction model...")
        
        feature_columns = [
            'customer_age', 'customer_tenure_days', 'order_count', 'avg_order_value',
            'avg_rating', 'return_rate', 'email_subscriber', 'is_loyal', 'high_value'
        ]
        
        X = self.customers_df[feature_columns].copy()
        X.fillna(0, inplace=True)  # Fill any NaN
        
        y = self.customers_df['clv_score'].copy()
        y.fillna(0, inplace=True)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest Regressor
        self.sales_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        )
        
        self.sales_model.fit(X_train_scaled, y_train)
        
        y_pred = self.sales_model.predict(X_test_scaled)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        print(f"[SUCCESS] CLV model trained!")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  R² Score: {r2:.4f}\n")
        
        return self.sales_model
    
    def make_predictions(self):
        """Generate churn and CLV predictions for all customers"""
        print("[PREDICT] Generating predictions for all customers...")
        
        feature_columns_churn = [
            'customer_age', 'customer_tenure_days', 'order_count', 'total_revenue',
            'avg_order_value', 'order_value_std', 'avg_rating', 'return_rate',
            'avg_shipping_days', 'email_subscriber', 'has_returned_items', 'is_loyal'
        ]
        
        feature_columns_clv = [
            'customer_age', 'customer_tenure_days', 'order_count', 'avg_order_value',
            'avg_rating', 'return_rate', 'email_subscriber', 'is_loyal', 'high_value'
        ]
        
        X_churn = self.customers_df[feature_columns_churn]
        X_clv = self.customers_df[feature_columns_clv]
        
        X_churn_scaled = self.scaler.fit_transform(X_churn)
        X_clv_scaled = self.scaler.fit_transform(X_clv)
        
        # Predictions
        self.customers_df['churn_probability'] = self.churn_model.predict_proba(X_churn_scaled)[:, 1]
        self.customers_df['predicted_clv'] = self.sales_model.predict(X_clv_scaled)
        
        # Risk categories
        self.customers_df['churn_risk'] = pd.cut(
            self.customers_df['churn_probability'],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['LOW', 'MEDIUM', 'HIGH']
        )
        
        # CLV categories
        self.customers_df['clv_segment'] = pd.cut(
            self.customers_df['predicted_clv'],
            bins=self.customers_df['predicted_clv'].quantile([0, 0.33, 0.67, 1.0]),
            labels=['Low-Value', 'Medium-Value', 'High-Value'],
            duplicates='drop'
        )
        
        # Action recommendations
        def get_recommendation(row):
            if row['churn_probability'] > 0.7:
                return 'URGENT: Retention Campaign'
            elif row['churn_probability'] > 0.5:
                return 'MONITOR: Send Special Offer'
            elif row['predicted_clv'] > self.customers_df['predicted_clv'].quantile(0.75):
                return 'VIP: Loyalty Program'
            else:
                return 'MAINTAIN: Regular Engagement'
        
        self.customers_df['action_recommendation'] = self.customers_df.apply(get_recommendation, axis=1)
        
        print("[SUCCESS] Predictions completed\n")
        
        return self.customers_df
    
    def generate_insights(self):
        """Generate comprehensive business intelligence report"""
        print("="*90)
        print("E-COMMERCE PREDICTIVE ANALYTICS - BUSINESS INTELLIGENCE REPORT")
        print("="*90)
        
        cursor = self.conn.cursor()
        
        # Churn analysis
        print("\n--- CHURN ANALYSIS ---")
        print(f"Total Customers: {len(self.customers_df):,}")
        print(f"Predicted Churned: {(self.customers_df['churn_probability'] > 0.5).sum():,}")
        print(f"Churn Rate: {(self.customers_df['churn_probability'] > 0.5).sum()/len(self.customers_df)*100:.1f}%")
        print(f"High Risk Customers: {(self.customers_df['churn_probability'] > 0.7).sum():,}")
        
        # Churn by segment
        print("\n--- CHURN BY CUSTOMER SEGMENT ---")
        churn_by_segment = self.customers_df.groupby('customer_segment').agg({
            'churn_probability': ['mean', 'count'],
            'total_revenue': 'sum'
        }).round(3)
        
        for segment in churn_by_segment.index:
            mean_churn = churn_by_segment.loc[segment, ('churn_probability', 'mean')]
            count = int(churn_by_segment.loc[segment, ('churn_probability', 'count')])
            revenue = churn_by_segment.loc[segment, ('total_revenue', 'sum')]
            print(f"{segment:12} | Count: {count:5,} | Avg Churn: {mean_churn:.3f} | Revenue: €{revenue:10,.2f}")
        
        # CLV analysis
        print("\n--- CUSTOMER LIFETIME VALUE (CLV) ANALYSIS ---")
        clv_stats = self.customers_df['predicted_clv'].describe().round(2)
        print(f"Average CLV: €{clv_stats['mean']:,.2f}")
        print(f"Median CLV: €{clv_stats['50%']:,.2f}")
        print(f"Top 10% CLV: €{self.customers_df['predicted_clv'].quantile(0.9):,.2f}")
        print(f"Total Potential Revenue: €{self.customers_df['predicted_clv'].sum():,.2f}")
        
        # CLV by segment
        print("\n--- PREDICTED CLV BY SEGMENT ---")
        clv_by_segment = self.customers_df.groupby('clv_segment').agg({
            'customer_id': 'count',
            'predicted_clv': ['mean', 'sum']
        }).round(2)
        
        for segment in clv_by_segment.index:
            count = int(clv_by_segment.loc[segment, ('customer_id', 'count')])
            avg_clv = clv_by_segment.loc[segment, ('predicted_clv', 'mean')]
            total_clv = clv_by_segment.loc[segment, ('predicted_clv', 'sum')]
            print(f"{segment:15} | Customers: {count:5,} | Avg CLV: €{avg_clv:8,.2f} | Total: €{total_clv:12,.2f}")
        
        # High-risk high-value customers
        print("\n--- CRITICAL: HIGH-VALUE CUSTOMERS AT CHURN RISK ---")
        at_risk_high_value = self.customers_df[
            (self.customers_df['churn_probability'] > 0.6) & 
            (self.customers_df['predicted_clv'] > self.customers_df['predicted_clv'].quantile(0.75))
        ].sort_values('predicted_clv', ascending=False)
        
        print(f"Count: {len(at_risk_high_value)}")
        print(f"Potential Loss: €{at_risk_high_value['predicted_clv'].sum():,.2f}")
        
        if len(at_risk_high_value) > 0:
            display_cols = ['customer_id', 'total_revenue', 'predicted_clv', 'churn_probability', 'action_recommendation']
            print("\nTop 10 customers at risk:")
            print(at_risk_high_value[display_cols].head(10).to_string(index=False))
        
        # Action recommendations
        print("\n--- RECOMMENDED ACTIONS ---")
        action_summary = self.customers_df['action_recommendation'].value_counts()
        for action, count in action_summary.items():
            pct = count / len(self.customers_df) * 100
            print(f"{action:40} | {count:5,} customers ({pct:5.1f}%)")
        
        # Geographic insights
        print("\n--- CUSTOMER DISTRIBUTION BY COUNTRY ---")
        country_stats = self.customers_df.groupby('country').agg({
            'customer_id': 'count',
            'total_revenue': 'sum',
            'churn_probability': 'mean'
        }).round(3).sort_values('total_revenue', ascending=False)
        
        for country in country_stats.index:
            count = int(country_stats.loc[country, 'customer_id'])
            revenue = country_stats.loc[country, 'total_revenue']
            churn = country_stats.loc[country, 'churn_probability']
            print(f"{country:15} | Count: {count:5,} | Revenue: €{revenue:10,.2f} | Avg Churn: {churn:.3f}")
        
        print("\n" + "="*90)
    
    def generate_sample_report(self):
        """Display sample customer predictions"""
        print("\n" + "-"*90)
        print("SAMPLE PREDICTIONS - TOP 15 HIGH-RISK CUSTOMERS")
        print("-"*90)
        
        high_risk = self.customers_df[
            self.customers_df['churn_probability'] > 0.5
        ].sort_values('predicted_clv', ascending=False).head(15)
        
        display_cols = [
            'customer_id', 'total_revenue', 'order_count', 'avg_rating',
            'churn_probability', 'predicted_clv', 'churn_risk', 'action_recommendation'
        ]
        
        print(high_risk[display_cols].to_string(index=False))
        
        print("\n" + "-"*90)
        print("SAMPLE PREDICTIONS - TOP 15 HIGH-VALUE CUSTOMERS")
        print("-"*90)
        
        high_value = self.customers_df.nlargest(15, 'predicted_clv')
        print(high_value[display_cols].to_string(index=False))
    
    def run(self):
        """Execute complete pipeline"""
        print("="*90)
        print("E-COMMERCE PREDICTIVE ANALYTICS PIPELINE - PRODUCTION READY")
        print("="*90 + "\n")
        
        try:
            # ETL Pipeline
            self.generate_customer_data(n_customers=5000)
            self.generate_order_data(n_orders=25000)
            self.transform_data()
            self.connect_db()
            self.load_data()
            
            # ML Pipeline - Train models
            self.train_churn_model()
            self.train_sales_model()
            
            # Generate predictions
            self.make_predictions()
            
            # Generate reports
            self.generate_insights()
            self.generate_sample_report()
            
            print("\n[✓ SUCCESS] E-commerce Predictive Analytics Pipeline completed!")
            print("="*90)
            
        except Exception as e:
            print(f"\n[ERROR] Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if self.conn:
                self.conn.close()

if __name__ == "__main__":
    pipeline = EcommercePredictiveAnalytics('ecommerce_predictive.db')
    pipeline.run()