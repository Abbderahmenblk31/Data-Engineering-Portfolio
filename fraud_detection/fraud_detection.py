import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import warnings
warnings.filterwarnings('ignore')

class FraudDetectionPipeline:
    """
    Production-Ready Fraud Detection ETL + ML Pipeline
    Detects fraudulent financial transactions using machine learning
    
    Features:
    - Real-world transaction data generation
    - Feature engineering and selection
    - Model training and validation
    - Real-time fraud prediction
    - Risk scoring and alerts
    """
    
    def __init__(self, db_name='fraud_detection.db'):
        self.db_name = db_name
        self.conn = None
        self.transactions_df = None
        self.model = None
        self.scaler = StandardScaler()
        print("[INFO] Fraud Detection Pipeline initialized\n")
    
    def connect_db(self):
        """Create database connection"""
        try:
            self.conn = sqlite3.connect(self.db_name)
            print("[SUCCESS] Connected to database")
        except Exception as e:
            print(f"[ERROR] Database connection failed: {e}")
    
    def generate_transactions(self, n_transactions=10000):
        """
        EXTRACT: Generate realistic transaction data
        Simulates real banking transaction patterns
        """
        print("[EXTRACT] Generating transaction data...")
        
        np.random.seed(42)
        data = []
        
        # Transaction types
        transaction_types = ['ATM_WITHDRAWAL', 'ONLINE_PURCHASE', 'TRANSFER', 'POS_PURCHASE', 'BILL_PAYMENT']
        
        # Merchant categories
        merchant_categories = ['Retail', 'Online', 'Gas', 'Restaurant', 'Travel', 'Entertainment', 'Healthcare']
        
        # Countries
        countries = ['FR', 'DE', 'UK', 'IT', 'ES', 'NL', 'US', 'CN', 'IN', 'BR']
        
        for i in range(n_transactions):
            # Normal transactions (97%)
            if np.random.random() < 0.97:
                amount = np.random.lognormal(mean=5, sigma=1.5)  # Realistic distribution
                is_fraud = 0
                
            # Fraudulent transactions (3%)
            else:
                amount = np.random.lognormal(mean=6.5, sigma=1.2)  # Higher amounts
                is_fraud = 1
            
            transaction = {
                'transaction_id': f'TXN_{i+1:08d}',
                'timestamp': (datetime.now() - timedelta(days=np.random.randint(0, 180))).strftime("%Y-%m-%d %H:%M:%S"),
                'customer_id': f'CUST_{np.random.randint(1000, 50000):05d}',
                'amount': round(amount, 2),
                'transaction_type': np.random.choice(transaction_types),
                'merchant_category': np.random.choice(merchant_categories),
                'merchant_country': np.random.choice(countries),
                'customer_country': np.random.choice(['FR', 'DE', 'UK']),
                'hour_of_day': np.random.randint(0, 24),
                'days_since_account_open': np.random.randint(1, 3650),
                'transactions_last_24h': np.random.randint(0, 20),
                'is_fraud': is_fraud,
            }
            data.append(transaction)
        
        self.transactions_df = pd.DataFrame(data)
        print(f"[SUCCESS] Generated {len(self.transactions_df)} transactions")
        print(f"  Fraud cases: {self.transactions_df['is_fraud'].sum()} ({self.transactions_df['is_fraud'].sum()/len(self.transactions_df)*100:.1f}%)")
        print(f"  Normal cases: {(self.transactions_df['is_fraud']==0).sum()} ({(self.transactions_df['is_fraud']==0).sum()/len(self.transactions_df)*100:.1f}%)\n")
        
        return self.transactions_df
    
    def transform_data(self):
        """
        TRANSFORM: Feature engineering and data preparation
        """
        print("[TRANSFORM] Starting feature engineering...")
        
        # Convert timestamp to datetime
        self.transactions_df['timestamp'] = pd.to_datetime(self.transactions_df['timestamp'])
        
        # Temporal features
        self.transactions_df['day_of_week'] = self.transactions_df['timestamp'].dt.dayofweek
        self.transactions_df['is_weekend'] = (self.transactions_df['day_of_week'] >= 5).astype(int)
        self.transactions_df['is_night'] = ((self.transactions_df['hour_of_day'] >= 22) | (self.transactions_df['hour_of_day'] <= 5)).astype(int)
        
        # Amount-based features
        self.transactions_df['amount_log'] = np.log1p(self.transactions_df['amount'])
        self.transactions_df['is_high_amount'] = (self.transactions_df['amount'] > self.transactions_df['amount'].quantile(0.95)).astype(int)
        
        # Behavioral features
        self.transactions_df['account_age_days'] = self.transactions_df['days_since_account_open']
        self.transactions_df['is_new_account'] = (self.transactions_df['account_age_days'] < 90).astype(int)
        self.transactions_df['high_frequency'] = (self.transactions_df['transactions_last_24h'] > 5).astype(int)
        
        # Geographic features
        self.transactions_df['cross_border'] = (self.transactions_df['merchant_country'] != self.transactions_df['customer_country']).astype(int)
        self.transactions_df['high_risk_country'] = self.transactions_df['merchant_country'].isin(['CN', 'IN', 'BR']).astype(int)
        
        # Transaction type encoding
        transaction_type_mapping = {
            'ATM_WITHDRAWAL': 0,
            'ONLINE_PURCHASE': 1,
            'TRANSFER': 2,
            'POS_PURCHASE': 3,
            'BILL_PAYMENT': 4
        }
        self.transactions_df['transaction_type_encoded'] = self.transactions_df['transaction_type'].map(transaction_type_mapping)
        
        # Merchant category encoding
        merchant_cat_mapping = {cat: i for i, cat in enumerate(self.transactions_df['merchant_category'].unique())}
        self.transactions_df['merchant_category_encoded'] = self.transactions_df['merchant_category'].map(merchant_cat_mapping)
        
        print("[SUCCESS] Feature engineering completed")
        print(f"  Total features created: 17\n")
        
        return self.transactions_df
    
    def load_data(self):
        """LOAD: Store data in database"""
        print("[LOAD] Storing data in database...")
        
        if self.conn is None:
            self.connect_db()
        
        try:
            self.transactions_df.to_sql('transactions', self.conn, if_exists='replace', index=False)
            self.conn.commit()
            print(f"[SUCCESS] Stored {len(self.transactions_df)} transactions in database\n")
        except Exception as e:
            print(f"[ERROR] Data loading failed: {e}")
    
    def train_model(self):
        """
        MACHINE LEARNING: Train fraud detection model
        Uses Random Forest Classifier for robust predictions
        """
        print("[ML] Training fraud detection model...")
        
        # Feature selection
        feature_columns = [
            'amount', 'hour_of_day', 'days_since_account_open', 
            'transactions_last_24h', 'day_of_week', 'is_weekend', 'is_night',
            'amount_log', 'is_high_amount', 'is_new_account', 'high_frequency',
            'cross_border', 'high_risk_country', 'transaction_type_encoded',
            'merchant_category_encoded'
        ]
        
        X = self.transactions_df[feature_columns]
        y = self.transactions_df['is_fraud']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"  Training set: {len(X_train)} samples")
        print(f"  Test set: {len(X_test)} samples")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\n[SUCCESS] Model trained successfully!")
        print(f"  ROC-AUC Score: {auc_score:.4f}")
        print(f"\n--- Classification Report ---")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n--- Top 10 Important Features ---")
        for idx, row in feature_importance.head(10).iterrows():
            print(f"  {row['feature']:30} | {row['importance']:.4f}")
        
        return X_test, y_test, y_pred_proba
    
    def predict_fraud(self, new_transactions):
        """
        Real-time fraud prediction on new transactions
        Returns fraud probability and risk level
        """
        print("\n[PREDICT] Running fraud detection on new transactions...")
        
        feature_columns = [
            'amount', 'hour_of_day', 'days_since_account_open', 
            'transactions_last_24h', 'day_of_week', 'is_weekend', 'is_night',
            'amount_log', 'is_high_amount', 'is_new_account', 'high_frequency',
            'cross_border', 'high_risk_country', 'transaction_type_encoded',
            'merchant_category_encoded'
        ]
        
        X_new = new_transactions[feature_columns]
        X_new_scaled = self.scaler.transform(X_new)
        
        predictions = self.model.predict(X_new_scaled)
        probabilities = self.model.predict_proba(X_new_scaled)[:, 1]
        
        # Add predictions to dataframe
        new_transactions['fraud_prediction'] = predictions
        new_transactions['fraud_probability'] = probabilities
        new_transactions['risk_level'] = pd.cut(
            probabilities,
            bins=[0, 0.3, 0.6, 1.0],
            labels=['LOW', 'MEDIUM', 'HIGH']
        )
        
        # Flag high-risk transactions
        new_transactions['alert_flag'] = (probabilities > 0.7).astype(int)
        
        return new_transactions
    
    def generate_report(self):
        """Generate comprehensive fraud analysis report"""
        print("\n" + "="*80)
        print("FRAUD DETECTION SYSTEM - ANALYSIS REPORT")
        print("="*80)
        
        cursor = self.conn.cursor()
        
        # Fraud statistics
        print("\n--- FRAUD STATISTICS ---")
        cursor.execute("""
            SELECT 
                COUNT(*) as total_txn,
                SUM(is_fraud) as fraud_count,
                ROUND(SUM(is_fraud)*100.0/COUNT(*), 2) as fraud_rate,
                ROUND(SUM(CASE WHEN is_fraud=1 THEN amount ELSE 0 END), 2) as fraud_loss
            FROM transactions
        """)
        
        total, fraud_count, fraud_rate, loss = cursor.fetchone()
        print(f"Total Transactions: {total:,}")
        print(f"Fraudulent Cases: {fraud_count} ({fraud_rate}%)")
        print(f"Estimated Loss: €{loss:,.2f}")
        
        # Fraud by transaction type
        print("\n--- FRAUD BY TRANSACTION TYPE ---")
        cursor.execute("""
            SELECT 
                transaction_type,
                COUNT(*) as count,
                SUM(is_fraud) as fraud_count,
                ROUND(SUM(is_fraud)*100.0/COUNT(*), 2) as fraud_rate
            FROM transactions
            GROUP BY transaction_type
            ORDER BY fraud_count DESC
        """)
        
        for row in cursor.fetchall():
            print(f"{row[0]:20} | Count: {row[1]:5d} | Fraud: {row[2]:3d} ({row[3]:5.2f}%)")
        
        # High-risk countries
        print("\n--- FRAUD BY MERCHANT COUNTRY ---")
        cursor.execute("""
            SELECT 
                merchant_country,
                COUNT(*) as txn_count,
                SUM(is_fraud) as fraud_count,
                ROUND(AVG(amount), 2) as avg_amount
            FROM transactions
            WHERE is_fraud = 1
            GROUP BY merchant_country
            ORDER BY fraud_count DESC
            LIMIT 10
        """)
        
        for row in cursor.fetchall():
            print(f"{row[0]:5} | Count: {row[1]:5d} | Fraud: {row[2]:3d} | Avg Amount: €{row[3]:8,.2f}")
        
        # Temporal patterns
        print("\n--- FRAUD BY TIME OF DAY ---")
        cursor.execute("""
            SELECT 
                hour_of_day,
                COUNT(*) as count,
                SUM(is_fraud) as fraud_count,
                ROUND(SUM(is_fraud)*100.0/COUNT(*), 2) as fraud_rate
            FROM transactions
            GROUP BY hour_of_day
            ORDER BY fraud_count DESC
            LIMIT 5
        """)
        
        for row in cursor.fetchall():
            print(f"Hour {row[0]:2d}:00 | Count: {row[1]:5d} | Fraud: {row[2]:3d} ({row[3]:5.2f}%)")
        
        print("\n" + "="*80)
    
    def run(self):
        """Execute complete pipeline"""
        print("="*80)
        print("FINANCIAL FRAUD DETECTION SYSTEM - PRODUCTION PIPELINE")
        print("="*80 + "\n")
        
        try:
            # ETL Pipeline
            self.generate_transactions(n_transactions=10000)
            self.transform_data()
            self.connect_db()
            self.load_data()
            
            # ML Pipeline
            X_test, y_test, y_pred_proba = self.train_model()
            
            # Generate sample predictions
            sample_transactions = self.transactions_df.tail(100).copy()
            predictions = self.predict_fraud(sample_transactions)
            
            print("\n--- SAMPLE PREDICTIONS (Last 10 transactions) ---")
            display_cols = ['transaction_id', 'amount', 'transaction_type', 
                          'fraud_probability', 'risk_level', 'alert_flag']
            print(predictions[display_cols].tail(10).to_string(index=False))
            
            # Generate report
            self.generate_report()
            
            print("\n[✓ SUCCESS] Fraud Detection Pipeline completed!")
            print("="*80)
            
        except Exception as e:
            print(f"\n[ERROR] Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if self.conn:
                self.conn.close()

if __name__ == "__main__":
    pipeline = FraudDetectionPipeline('fraud_detection.db')
    pipeline.run()