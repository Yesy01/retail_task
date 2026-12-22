import pandas as pd
import numpy as np
import pickle
import os
import gc
import warnings
warnings.filterwarnings('ignore')


class RetailDataPreprocessor:


    def __init__(self):
        self.feature_names = None
        self.categorical_mappings = {}
        self.is_fitted = False
        self.target_mean = None
        self.target_std = None
        self.feature_medians = None
        self.feature_mads = None

    # ----------------------------------------------------------
    # Step 1: Load & Memory Optimization
    # ----------------------------------------------------------
    def reduce_memory_usage(self, df):
        """Optimize memory by downcasting numeric types (safe)."""
        start_mem = df.memory_usage().sum() / 1024**2
        for col in df.columns:
            col_type = df[col].dtype
            if col_type != object:
                c_min, c_max = df[col].min(), df[col].max()
                if str(col_type).startswith("int"):
                    if c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                        df[col] = df[col].astype(np.int16)
                    else:
                        df[col] = df[col].astype(np.int32)
                else:  # floats
                    df[col] = df[col].astype(np.float32)
        end_mem = df.memory_usage().sum() / 1024**2
        print(f"   Memory: {start_mem:.1f}MB -> {end_mem:.1f}MB ({100*(start_mem-end_mem)/start_mem:.1f}% reduction)")
        return df

    # ----------------------------------------------------------
    # Step 2: Categorical Encoding
    # ----------------------------------------------------------
    def encode_categoricals(self, df):
        """Encode categorical variables into numeric."""
        # Binary
        binary_cols = {
            'churned': {'Yes': 1, 'No': 0},
            'loyalty_program': {'Yes': 1, 'No': 0},
            'weekend': {'Yes': 1, 'No': 0},
            'holiday_season': {'Yes': 1, 'No': 0},
            'email_subscriptions': {'Yes': 1, 'No': 0}
        }
        for col, mapping in binary_cols.items():
            if col in df.columns:
                df[col] = df[col].map(mapping).fillna(0).astype(np.int8)

        # Ordinal
        ordinal_cols = {
            'income_bracket': {'Low': 1, 'Medium': 2, 'High': 3},
            'purchase_frequency': {'Low': 1, 'Medium': 2, 'High': 3},
            'app_usage': {'Low': 1, 'Medium': 2, 'High': 3},
            'social_media_engagement': {'Low': 1, 'Medium': 2, 'High': 3},
            'promotion_effectiveness': {'Low': 1, 'Medium': 2, 'High': 3}
        }
        for col, mapping in ordinal_cols.items():
            if col in df.columns:
                df[col] = df[col].map(mapping).fillna(1).astype(np.int8)
                self.categorical_mappings[col] = mapping

        # One-hot (limited)
        one_hot_cols = ['gender', 'marital_status', 'occupation', 'season', 'product_category']
        for col in one_hot_cols:
            if col in df.columns:
                top_cats = df[col].value_counts().head(5).index.tolist()
                for cat in top_cats[1:]:
                    df[f"{col}_{cat}"] = (df[col] == cat).astype(np.int8)
                df.drop(col, axis=1, inplace=True)

        # Drop high-cardinality cols
        drop_cols = [
            'education_level', 'payment_method', 'store_location', 'day_of_week',
            'preferred_store', 'product_name', 'product_brand', 'product_size',
            'product_color', 'product_material', 'promotion_type', 'promotion_channel',
            'promotion_target_audience', 'customer_city', 'customer_state',
            'store_city', 'store_state'
        ]
        df.drop([c for c in drop_cols if c in df.columns], axis=1, inplace=True)

        # Drop date cols
        date_cols = [
            'transaction_date', 'last_purchase_date',
            'product_manufacture_date', 'product_expiry_date',
            'promotion_start_date', 'promotion_end_date'
        ]
        df.drop([c for c in date_cols if c in df.columns], axis=1, inplace=True)

        return df

    # ----------------------------------------------------------
    # Step 3: Ensure Numeric Schema
    # ----------------------------------------------------------
    def enforce_numeric_schema(self, df):
        """Force key features to numeric to avoid math errors."""
        expected_numerics = [
            "total_sales", "membership_years", "total_items_purchased",
            "total_transactions", "total_returned_items", "total_discounts_received",
            "online_purchases", "in_store_purchases", "website_visits",
            "app_usage", "social_media_engagement", "email_subscriptions",
            "product_rating", "product_review_count", "distance_to_store",
            "days_since_last_purchase", "avg_discount_used", "purchase_frequency"
        ]
        for col in expected_numerics:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
        return df

    # ----------------------------------------------------------
    # Step 4: Feature Engineering
    # ----------------------------------------------------------
    def create_features(self, df):
        """Engineer domain-specific features."""
        df['customer_lifetime_value'] = df['total_sales'] / (df['membership_years'] + 1)
        df['avg_basket_size'] = df['total_items_purchased'] / (df['total_transactions'] + 1)
        df['return_rate'] = df['total_returned_items'] / (df['total_items_purchased'] + 1)
        df['discount_affinity'] = df['total_discounts_received'] / (df['total_sales'] + 1)

        df['purchase_recency_score'] = 1 / (df['days_since_last_purchase'] + 1)
        df['transaction_consistency'] = df['total_transactions'] / (df['membership_years'] * 12 + 1)

        df['price_per_item'] = df['total_sales'] / (df['total_items_purchased'] + 1)
        df['discount_impact'] = df['avg_discount_used'] * df['purchase_frequency']

        total_purchases = df['online_purchases'] + df['in_store_purchases']
        df['online_ratio'] = df['online_purchases'] / (total_purchases + 1)

        df['engagement_score'] = (
            (df['website_visits'] / 100).fillna(0) +
            df['app_usage'].fillna(0) +
            df['social_media_engagement'].fillna(0) +
            df['email_subscriptions'].fillna(0)
        ) / 4

        df['product_quality_sensitivity'] = (
            df['product_rating'] * df['product_review_count'] / 1000
        )

        df['seasonal_shopper'] = df['holiday_season'] * df['weekend']

        df['age_group'] = pd.cut(
            df['age'], bins=[0, 25, 35, 50, 65, 100],
            labels=[1, 2, 3, 4, 5]
        ).astype("float32")

        if "distance_to_store" in df.columns:
            bins = np.percentile(df['distance_to_store'].dropna(), [0, 25, 50, 75, 100])
            df['distance_group'] = pd.cut(
                df['distance_to_store'], bins=bins,
                labels=[1, 2, 3, 4], include_lowest=True
            ).astype("float32")

        return df

    # ----------------------------------------------------------
    # Step 5: Outliers, Missing, Scaling
    # ----------------------------------------------------------
    def remove_outliers(self, df, target_col='avg_purchase_value'):
        if target_col in df.columns:
            q1, q99 = df[target_col].quantile([0.01, 0.99])
            df = df[(df[target_col] >= q1) & (df[target_col] <= q99)].copy()
        return df

    def handle_missing_values(self, df):
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)
        return df

    def robust_scale(self, X):
        X_scaled = X.copy()
        for i in range(X.shape[1]):
            col = X_scaled[:, i]
            median, mad = np.median(col), np.median(np.abs(col - np.median(col)))
            if mad > 0:
                X_scaled[:, i] = (col - median) / (1.4826 * mad)
            else:
                col_std = np.std(col)
                X_scaled[:, i] = (col - np.mean(col)) / col_std if col_std > 0 else 0
        return np.clip(X_scaled, -5, 5)

    def train_test_split_fast(self, X, y, test_size=0.2, random_seed=42):
        np.random.seed(random_seed)
        n = X.shape[0]
        n_test = int(n * test_size)
        test_idx = np.random.choice(n, n_test, replace=False)
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    # ----------------------------------------------------------
    # Step 6: Main Pipeline
    # ----------------------------------------------------------
    def preprocess_pipeline(self, filepath, target_column='avg_purchase_value',
                            test_size=0.2, random_seed=42, sample_size=None):

        print("RETAIL DATA PREPROCESSING PIPELINE")


        print("\n1. Loading data...")
        df = pd.read_csv(filepath, nrows=sample_size) if sample_size else pd.read_csv(filepath)
        print(f"   Dataset: {df.shape}")

        print("\n2. Memory optimization...")
        df = self.reduce_memory_usage(df)

        print("\n3. Encoding categoricals...")
        df = self.encode_categoricals(df)

        print("\n4. Enforcing numeric schema...")
        df = self.enforce_numeric_schema(df)

        print("\n5. Handling missing values (pre-feature)...")
        df = self.handle_missing_values(df)

        print("\n6. Engineering features...")
        df = self.create_features(df)

        print("\n7. Handling outliers...")
        df = self.remove_outliers(df, target_column)

        print("\n8. Handling missing values (post-feature)...")
        df = self.handle_missing_values(df)

        print("\n9. Separating features and target...")
        y = df[target_column].values
        X = df.drop(columns=[target_column]).values
        self.feature_names = df.drop(columns=[target_column]).columns.tolist()

        print("\n10. Transforming target...")
        y_log = np.log1p(y)
        self.target_mean, self.target_std = y_log.mean(), y_log.std()

        print("\n11. Splitting data...")
        X_train, X_val, y_train, y_val = self.train_test_split_fast(X, y_log, test_size, random_seed)

        print("\n12. Scaling features...")
        self.feature_medians = np.median(X_train, axis=0)
        self.feature_mads = np.median(np.abs(X_train - self.feature_medians), axis=0)
        self.feature_mads[self.feature_mads == 0] = 1
        X_train_scaled = self.robust_scale(X_train)
        X_val_scaled = self.robust_scale(X_val)

        self.is_fitted = True

        print("\n PREPROCESSING COMPLETE")

        print(f"   Features: {len(self.feature_names)}")
        print(f"   Train: {X_train.shape[0]} | Val: {X_val.shape[0]}")

        gc.collect()

        return {
            'X_train': X_train, 'X_val': X_val,
            'y_train': y_train, 'y_val': y_val,
            'X_train_scaled': X_train_scaled,
            'X_val_scaled': X_val_scaled,
            'feature_names': self.feature_names
        }

    def save_preprocessor(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)


# ----------------------------------------------------------
# Main Script
# ----------------------------------------------------------
def main():
    preprocessor = RetailDataPreprocessor()
    data = preprocessor.preprocess_pipeline('data/train_data.csv', sample_size=None)

    print("\nSaving processed data...")
    os.makedirs('data/processed', exist_ok=True)
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            np.save(f'data/processed/{key}.npy', value)

    os.makedirs('models', exist_ok=True)
    preprocessor.save_preprocessor('models/preprocessor.pkl')

    metadata = {
        'feature_names': data['feature_names'],
        'n_features': len(data['feature_names']),
        'n_train': len(data['y_train']),
        'n_val': len(data['y_val'])
    }
    with open('data/processed/metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)

    print("\n All data saved successfully!")


if __name__ == "__main__":
    main()
