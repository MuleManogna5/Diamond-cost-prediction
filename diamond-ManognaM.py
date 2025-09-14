import numpy as np
import pandas as pd
import os

# Get the directory where the script is located
base_dir = os.path.dirname(os.path.abspath(__file__))

# Define the dataset file path dynamically
dataset_file = os.path.join(base_dir, "type_of_the_Diamond.csv")

# Check if dataset exists
if not os.path.exists(dataset_file):
    print(f"Error: Dataset file not found at {dataset_file}")
    exit(1)  # Exit script if file is missing

# Load the dataset
df = pd.read_csv(dataset_file)

# Handle missing values
df.dropna(inplace=True)

# Encode categorical variables
category_mappings = {
    'cut': {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Premium': 4, 'Ideal': 5},
    'color': {'J': 1, 'I': 2, 'H': 3, 'G': 4, 'F': 5, 'E': 6, 'D': 7},
    'clarity': {'I1': 1, 'SI2': 2, 'SI1': 3, 'VS2': 4, 'VS1': 5, 'VVS2': 6, 'VVS1': 7, 'IF': 8}
}

# Function to encode categorical features
def encode_categorical(df, mappings):
    for col, mapping in mappings.items():
        df[col] = df[col].map(mapping)
    return df

df = encode_categorical(df, category_mappings)

# Separate features and target
X = df.drop(columns=['price'])
y = df['price']

# Train-Test Split (80% Train, 20% Test)
np.random.seed(42)
indices = np.random.permutation(len(df))
train_size = int(0.8 * len(df))
train_indices, test_indices = indices[:train_size], indices[train_size:]
X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

# Decision Tree Regressor from Scratch
class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
    
    def fit(self, X, y):
        self.tree = self._build_tree(X.values, y.values, depth=0)
    
    def _build_tree(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return np.mean(y)
        
        best_feature, best_split = self._best_split(X, y)
        if best_feature is None:
            return np.mean(y)
        
        left_mask = X[:, best_feature] <= best_split
        right_mask = ~left_mask
        
        left_tree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_tree = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return {'feature': best_feature, 'split': best_split, 'left': left_tree, 'right': right_tree}
    
    def _best_split(self, X, y):
        best_feature, best_split, best_mse = None, None, float('inf')
        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            for split in values:
                left_mask = X[:, feature] <= split
                right_mask = ~left_mask
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                mse = np.var(y[left_mask]) * np.sum(left_mask) + np.var(y[right_mask]) * np.sum(right_mask)
                if mse < best_mse:
                    best_feature, best_split, best_mse = feature, split, mse
        return best_feature, best_split
    
    def predict_one(self, x, tree):
        if isinstance(tree, dict):
            if x[tree['feature']] <= tree['split']:
                return self.predict_one(x, tree['left'])
            else:
                return self.predict_one(x, tree['right'])
        else:
            return tree
    
    def predict(self, X):
        return np.array([self.predict_one(x, self.tree) for x in X])

# Random Forest Regressor
class RandomForestRegressorScratch:
    def __init__(self, n_trees=10, max_depth=5, min_samples_split=2):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []
    
    def fit(self, X, y):
        for _ in range(self.n_trees):
            sample_indices = np.random.choice(len(X), len(X), replace=True)
            X_sample, y_sample = X.iloc[sample_indices], y.iloc[sample_indices]
            tree = DecisionTreeRegressorScratch(self.max_depth, self.min_samples_split)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
    
    def predict(self, X):
        predictions = np.array([tree.predict(X.values) for tree in self.trees])
        return np.mean(predictions, axis=0)

# Train the model
rf = RandomForestRegressorScratch(n_trees=10, max_depth=5)
rf.fit(X_train, y_train)

# Predict price
y_pred = rf.predict(X_test)

# Evaluation metrics
def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def r2_score(y_true, y_pred):
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_residual = np.sum((y_true - y_pred) ** 2)
    return 1 - (ss_residual / ss_total)

mae = mean_absolute_error(y_test.values, y_pred)
mse = mean_squared_error(y_test.values, y_pred)
r2 = r2_score(y_test.values, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# Currency conversion
USD_TO_INR = 83  

def predict_diamond_price():
    print("\nEnter diamond features:")

    carat = float(input("Carat: ").strip())

    cut_input = input("Cut (Fair, Good, Very Good, Premium, Ideal): ").strip().title()
    cut = category_mappings['cut'].get(cut_input, None)

    color_input = input("Color (D-J): ").strip().upper()
    color = category_mappings['color'].get(color_input, None)

    clarity_input = input("Clarity (I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF): ").strip().upper()
    clarity = category_mappings['clarity'].get(clarity_input, None)

    depth = float(input("Depth: ").strip())
    table = float(input("Table: ").strip())
    x = float(input("X (Length in mm): ").strip())
    y = float(input("Y (Width in mm): ").strip())
    z = float(input("Z (Depth in mm): ").strip())

    if cut is None or color is None or clarity is None:
        print("Error: Invalid input values.")
        return

    feature_values = [[carat, cut, color, clarity, depth, table, x, y, z]]
    feature_df = pd.DataFrame(feature_values, columns=X.columns.tolist())

    predicted_price_usd = rf.predict(feature_df)[0]
    predicted_price_inr = predicted_price_usd * USD_TO_INR

    print(f"\nPredicted Diamond Price: ${predicted_price_usd:.2f} (~ ₹{predicted_price_inr:,.2f} INR)")

# Run user input prediction
predict_diamond_price()
