from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass
class Preprocessor:
    # -------------------- config  --------------------
    target_col: str = "avg_purchase_value"

    # which single engagement categorical to keep (others dropped if present)
    engagement_pref: str = "app_usage"             # fallback to email_subscriptions, social_media_engagement
    # keep promotion_channel and drop promotion_type/target_audience
    use_promo_channel: bool = True                 # if False, keeps promotion_type instead

    # product descriptor cardinality cap (others -> "__OTHER__")
    top_k_product_cats: int = 100

    # numeric transforms
    log1p_cols: List[str] = field(default_factory=lambda: [
        "unit_price",
        "max_single_purchase_value",
        "min_single_purchase_value",
        "product_review_count",
        "distance_to_store",
        # add here if you want: "membership_years"
    ])
    cyclic_time: Dict[str, int] = field(default_factory=lambda: {
        "transaction_hour": 24,
        "week_of_year": 52,
        "month_of_year": 12,
    })

    # -------------------- learned at fit --------------------
    num_means_: Dict[str, float] = field(default_factory=dict)
    num_stds_: Dict[str, float] = field(default_factory=dict)
    cat_values_: Dict[str, List[str]] = field(default_factory=dict)  # fixed order incl. baseline first
    feature_names_: List[str] = field(default_factory=list)

    # ==================== helpers ====================
    @staticmethod
    def _normalize_names(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.columns = (out.columns
                         .str.strip()
                         .str.lower()
                         .str.replace(r"\s+", "_", regex=True)
                         .str.replace("/", "_")
                         .str.replace("-", "_"))
        return out

    def _add_engineered(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # discount_rate = total_discounts_received / total_sales (safe divide)
        if {"total_discounts_received", "total_sales"}.issubset(out.columns):
            num = pd.to_numeric(out["total_discounts_received"], errors="coerce")
            den = pd.to_numeric(out["total_sales"], errors="coerce")
            with np.errstate(divide="ignore", invalid="ignore"):
                out["discount_rate"] = np.where((den > 0) & np.isfinite(den), num / den, 0.0)
        else:
            out["discount_rate"] = 0.0
        return out

    def _cyclic_encode(self, s: pd.Series, period: int, name: str) -> pd.DataFrame:
        # convert to numeric
        x = pd.to_numeric(s, errors="coerce").fillna(0).to_numpy(dtype=float)
        ang = 2 * np.pi * (x % period) / period
        return pd.DataFrame({
            f"{name}_sin": np.sin(ang),
            f"{name}_cos": np.cos(ang),
        }, index=s.index)

    def _one_hot_dropfirst(self, s: pd.Series, fixed_order: List[str]) -> np.ndarray:
        # baseline = fixed_order[0] (dropped)
        cats = fixed_order[1:]
        X = np.zeros((len(s), len(cats)), dtype=float)
        val = s.astype(str).fillna("MISSING").to_numpy()
        for j, c in enumerate(cats):
            X[:, j] = (val == c).astype(float)
        return X

    # ==================== column plans ====================
    @property
    def drop_id_cols(self) -> List[str]:
        return [
            "transaction_id", "product_id", "promotion_id",
            "customer_zip_code", "store_zip_code",
        ]

    @property
    def drop_redundant_numeric(self) -> List[str]:
        return [
            # totals / redundant with ratios or averages
            "quantity",
            "total_discounts_received", "total_sales",
            "avg_transaction_value",
            "total_items_purchased",
            "total_returned_items", "total_returned_value",
            "product_stock",
        ]

    @property
    def drop_redundant_cats(self) -> List[str]:
        # high-cardinality geos + things you chose to drop
        base = [
            "customer_city", "store_city", "customer_state", "store_state",
            "loyalty_program",                       # proxied by membership_years
            "promotion_target_audience",
            "product_name",                          # not kept
        ]
        # engagement: keep only one; others dropped at fit based on availability
        for c in ["app_usage", "email_subscriptions", "social_media_engagement"]:
            if c != self.engagement_pref:
                base.append(c)
        # promotion choice
        if self.use_promo_channel:
            base.append("promotion_type")
        else:
            base.append("promotion_channel")
        return base

    @property
    def keep_numeric(self) -> List[str]:
        return [
            "age", "membership_years", "number_of_children",
            "avg_items_per_transaction",
            "unit_price",
            "avg_spent_per_category",
            "max_single_purchase_value", "min_single_purchase_value",
            "product_return_rate", "product_rating", "product_review_count",
            "product_weight", "product_shelf_life",
            "distance_to_store",
            "website_visits", "online_purchases", "in_store_purchases",
            "customer_support_calls", "days_since_last_purchase",
            "discount_rate",  # engineered
            # cyclic numeric sources (we replace these with sin/cos columns):
            "transaction_hour", "week_of_year", "month_of_year",
        ]

    @property
    def keep_categorical(self) -> List[str]:
        keep = [
            "day_of_week",
            "payment_method",
            "gender",
            "promotion_effectiveness",
            "preferred_store",
            "education_level", "marital_status", "income_bracket", "occupation",
            "holiday_season", "weekend", "season",
            "churned",
            # product descriptors (capped to top-K)
            "product_material", "product_category", "product_color", "product_brand", "product_size",
        ]
        # the engagement categorical to keep
        keep.append(self.engagement_pref)
        # promotion choice
        keep.append("promotion_channel" if self.use_promo_channel else "promotion_type")
        return keep

    # ==================== public API ====================
    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        df = self._normalize_names(df)
        df = self._add_engineered(df)

        # ensure target exists for training
        assert self.target_col in df.columns, f"Target '{self.target_col}' missing."
        df = df.dropna(subset=[self.target_col]).reset_index(drop=True)

        # ---- drop columns 
        drop_cols = set(self.drop_id_cols + self.drop_redundant_numeric + self.drop_redundant_cats)
        drop_cols = [c for c in drop_cols if c in df.columns]
        X_df = df.drop(columns=[self.target_col] + drop_cols, errors="ignore")

        # ---- log1p on selected numerics 
        for c in self.log1p_cols:
            if c in X_df.columns:
                X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
                X_df[c] = np.log1p(X_df[c].clip(lower=0))

        # ---- cyclic encodings (replace original with sin/cos)
        for name, period in self.cyclic_time.items():
            if name in X_df.columns:
                cyc = self._cyclic_encode(X_df[name], period, name)
                X_df = pd.concat([X_df.drop(columns=[name]), cyc], axis=1)

        # ---- separate numeric / categorical (post transforms)
        num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in X_df.columns if c not in num_cols]

        # keep approved columns only
        num_cols = [c for c in num_cols if c in self.keep_numeric or c.endswith("_sin") or c.endswith("_cos")]
        cat_cols = [c for c in cat_cols if c in self.keep_categorical]

        # ---- learn scaling stats
        self.num_means_.clear(); self.num_stds_.clear()
        for c in num_cols:
            col = pd.to_numeric(X_df[c], errors="coerce")
            m = float(np.nanmean(col))
            s = float(np.nanstd(col))
            self.num_means_[c] = m
            self.num_stds_[c] = s if s > 0 else 1.0

        # ---- learn categorical value orders (drop-first)
        self.cat_values_.clear()
        for c in cat_cols:
            s = X_df[c].astype(str).fillna("MISSING")
            # cap product-like columns to top-K
            if c in {"product_material", "product_category", "product_color", "product_brand", "product_size"}:
                top = s.value_counts().index[: self.top_k_product_cats].tolist()
                s = s.where(s.isin(top), "__OTHER__")
                fixed = pd.Series(s).value_counts().index.tolist()
            else:
                fixed = pd.Series(s).value_counts().index.tolist()
            # put a stable baseline first 
            self.cat_values_[c] = fixed

        # ---- freeze feature order
        onehot_names: List[str] = []
        for c in cat_cols:
            cats = self.cat_values_[c][1:]  # drop-first baseline
            onehot_names += [f"{c}={v}" for v in cats]

        self.feature_names_ = ["bias"] + num_cols + onehot_names
        return self

    def _scale_numeric_matrix(self, X_num_df: pd.DataFrame, num_cols: List[str]) -> np.ndarray:
        mats = []
        for c in num_cols:
            v = pd.to_numeric(X_num_df[c], errors="coerce").to_numpy(dtype=float)
            v = (v - self.num_means_[c]) / self.num_stds_[c]
            mats.append(v.reshape(-1, 1))
        return np.hstack(mats) if mats else np.zeros((len(X_num_df), 0))

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        df = self._normalize_names(df)
        df = self._add_engineered(df)

        # Ensure target
        assert self.target_col in df.columns, f"Target '{self.target_col}' missing."
        df = df.dropna(subset=[self.target_col]).reset_index(drop=True)
        y = pd.to_numeric(df[self.target_col], errors="coerce").to_numpy(dtype=float)

        # Drop training-time removed columns
        drop_cols = set(self.drop_id_cols + self.drop_redundant_numeric + self.drop_redundant_cats)
        X_df = df.drop(columns=[self.target_col] + [c for c in drop_cols if c in df.columns], errors="ignore")

        # Reapply log1p
        for c in self.log1p_cols:
            if c in X_df.columns:
                X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
                X_df[c] = np.log1p(X_df[c].clip(lower=0))

        # Reapply cyclic
        for name, period in self.cyclic_time.items():
            if name in X_df.columns:
                cyc = self._cyclic_encode(X_df[name], period, name)
                X_df = pd.concat([X_df.drop(columns=[name]), cyc], axis=1)

        # Split columns
        num_cols = [c for c in X_df.select_dtypes(include=[np.number]).columns
                    if (c in self.num_means_) or c.endswith("_sin") or c.endswith("_cos")]
        num_scaled = self._scale_numeric_matrix(X_df[num_cols], num_cols)

        # Categorical one-hot using frozen orders
        cat_blocks = []
        for c, fixed in self.cat_values_.items():
            if c not in X_df.columns:
                # column missing at inference: fill baseline zeros
                cat_blocks.append(np.zeros((len(X_df), max(len(fixed) - 1, 0)), dtype=float))
                continue
            s = X_df[c].astype(str).fillna("MISSING")
            if c in {"product_material", "product_category", "product_color", "product_brand", "product_size"}:
                top = set(fixed)  # includes baseline
                s = s.where(s.isin(top), "__OTHER__")
            block = self._one_hot_dropfirst(s, fixed)
            cat_blocks.append(block)

        cat_mat = np.hstack(cat_blocks) if cat_blocks else np.zeros((len(X_df), 0))
        bias = np.ones((len(X_df), 1), dtype=float)
        X = np.hstack([bias, num_scaled, cat_mat])

        # Re-freeze names : numeric order from training + cats
        if not self.feature_names_:
            # rebuild if necessary
            onehot_names = []
            for c, fixed in self.cat_values_.items():
                onehot_names += [f"{c}={v}" for v in fixed[1:]]
            self.feature_names_ = ["bias"] + num_cols + onehot_names

        return X, y

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        self.fit(df)
        return self.transform(df)
