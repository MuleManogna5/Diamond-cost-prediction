import numpy as np
import pandas as pd
import diamond_production  # external graph file

# ================= LOAD DATA =================
df = pd.read_csv("data/type of the Diamond.csv")
df.dropna(inplace=True)

# ================= CATEGORY MAPPINGS =================
category_mappings = {
    'cut': {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Premium': 4, 'Ideal': 5},
    'color': {'J': 1, 'I': 2, 'H': 3, 'G': 4, 'F': 5, 'E': 6, 'D': 7},
    'clarity': {'I1': 1, 'SI2': 2, 'SI1': 3, 'VS2': 4, 'VS1': 5, 'VVS2': 6, 'VVS1': 7, 'IF': 8}
}

def encode_categorical(df, mappings):
    for col, mapping in mappings.items():
        df[col] = df[col].map(mapping)
    return df

df = encode_categorical(df, category_mappings)

# ================= FEATURE / TARGET =================
X = df.drop(columns=['price'])
y = df['price']

# 🔧 FIX 1: price numeric
y = pd.to_numeric(y, errors="coerce")

# 🔧 FIX 2: X numeric (MAIN FIX)
X = X.apply(pd.to_numeric, errors="coerce")

# 🔧 FIX 3: remove NaN rows
mask = ~(X.isna().any(axis=1) | y.isna())
X = X[mask]
y = y[mask]

# ================= TRAIN TEST SPLIT =================
np.random.seed(42)
indices = np.random.permutation(len(X))
train_size = int(0.8 * len(X))

train_idx = indices[:train_size]
test_idx = indices[train_size:]

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# ================= DECISION TREE =================
class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X.values, y.values, 0)

    def _build_tree(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return float(np.mean(y))

        best_feature, best_split = self._best_split(X, y)
        if best_feature is None:
            return float(np.mean(y))

        left = X[:, best_feature] <= best_split
        right = ~left

        return {
            'feature': best_feature,
            'split': best_split,
            'left': self._build_tree(X[left], y[left], depth + 1),
            'right': self._build_tree(X[right], y[right], depth + 1)
        }

    def _best_split(self, X, y):
        best_mse = float('inf')
        best_feature, best_split = None, None

        for f in range(X.shape[1]):
            for split in np.unique(X[:, f]):
                left = X[:, f] <= split
                right = ~left
                if left.sum() == 0 or right.sum() == 0:
                    continue

                mse = (
                    np.var(y[left]) * left.sum()
                    + np.var(y[right]) * right.sum()
                )
                if mse < best_mse:
                    best_mse = mse
                    best_feature = f
                    best_split = split

        return best_feature, best_split

    def predict_one(self, x, tree):
        if isinstance(tree, dict):
            if x[tree['feature']] <= tree['split']:
                return self.predict_one(x, tree['left'])
            return self.predict_one(x, tree['right'])
        return tree

    def predict(self, X):
        return np.array([self.predict_one(row, self.tree) for row in X])

# ================= RANDOM FOREST =================
class RandomForestRegressorScratch:
    def __init__(self, n_trees=10, max_depth=5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = []

    def fit(self, X, y):
        for _ in range(self.n_trees):
            idx = np.random.choice(len(X), len(X), replace=True)
            tree = DecisionTreeRegressorScratch(self.max_depth)
            tree.fit(X.iloc[idx], y.iloc[idx])
            self.trees.append(tree)

    def predict(self, X):
        preds = np.array([tree.predict(X.values) for tree in self.trees])
        return preds.mean(axis=0)

# ================= TRAIN MODEL =================
rf = RandomForestRegressorScratch(n_trees=10, max_depth=5)
rf.fit(X_train, y_train)

# ================= GRAPH =================
diamond_production.plot_diamond_production()

# ================= PREDICTION =================
USD_TO_INR = 83

def predict_diamond_price():
    print("\nEnter diamond details:")

    carat = float(input("Carat: "))
    cut = category_mappings['cut'].get(input("Cut (Fair/Good/Very Good/Premium/Ideal): ").title())
    color = category_mappings['color'].get(input("Color (D-J): ").upper())
    clarity = category_mappings['clarity'].get(input("Clarity (I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF): ").upper())

    if cut is None or color is None or clarity is None:
        print("\n❌ Invalid categorical input. Try again.")
        return

    depth = float(input("Depth: "))
    table = float(input("Table: "))
    x = float(input("X (mm): "))
    y_dim = float(input("Y (mm): "))
    z = float(input("Z (mm): "))

    feature_df = pd.DataFrame(
        [[carat, cut, color, clarity, depth, table, x, y_dim, z]],
        columns=X.columns
    )

    # 🔧 FINAL FIX: prediction data numeric
    feature_df = feature_df.apply(pd.to_numeric)

    price_usd = rf.predict(feature_df)[0]
    price_inr = price_usd * USD_TO_INR

    print(f"\n✅ Predicted Price: ${price_usd:.2f} (~₹{price_inr:,.2f})")

# ================= RUN =================
predict_diamond_price()
