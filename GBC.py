import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import GradientBoostingClassifier

# ==========================================
# 1. LOAD DATA
# ==========================================
dataset = pd.read_csv('CIC-IDS-2017.csv')
dataset.columns = dataset.columns.str.strip()

target_col = dataset.columns[-1]
dataset[target_col] = dataset[target_col].astype(str).str.strip()

# BENIGN = 0, ATTACK = 1
dataset[target_col] = dataset[target_col].apply(
    lambda x: 0 if x.upper() == 'BENIGN' else 1
)

X = dataset.drop(columns=[target_col]).copy()
y = dataset[target_col].values

# ==========================================
# 2. CLEAN FEATURES
# ==========================================
X.replace([np.inf, -np.inf], np.nan, inplace=True)

for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.factorize(X[col].astype(str).str.strip())[0]

X = X.apply(pd.to_numeric, errors='coerce')

# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================
imputer = SimpleImputer(strategy='median')
X = imputer.fit_transform(X)

# ==========================================
# 4. SAFE DIVISION
# ==========================================
def safe_div(a, b):
    return a / b if b != 0 else np.nan

# ==========================================
# 5. FUNCTION FOR EACH SPLIT
# ==========================================
def evaluate_split(test_size, split_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    # Feature scaling
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    tp = np.sum((y_test == 1) & (y_pred == 1))
    tn = np.sum((y_test == 0) & (y_pred == 0))
    fp = np.sum((y_test == 0) & (y_pred == 1))
    fn = np.sum((y_test == 1) & (y_pred == 0))

    tpr = safe_div(tp, tp + fn)
    tnr = safe_div(tn, tn + fp)
    ppv = safe_div(tp, tp + fp)
    npv = safe_div(tn, tn + fn)
    fpr = safe_div(fp, fp + tn)
    fnr = safe_div(fn, fn + tp)
    fdr = safe_div(fp, tp + fp)
    acc = accuracy_score(y_test, y_pred)

    precision = ppv
    recall = tpr
    f1 = 0.0 if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)

    print("\n" + "=" * 60)
    print(f"Gradient Boosting Results for Split {split_name}")
    print("=" * 60)

    print('\nTrue Positive : %d' % tp)
    print('True Negative : %d' % tn)
    print('False Positive : %d' % fp)
    print('False Negative : %d' % fn)

    print('\nSensitivity, hit rate, recall, or true positive rate : %f' % tpr)
    print('Specificity or true negative rate : %f' % tnr)
    print('Precision or positive predictive value : %f' % ppv)
    print('Negative predictive value : %f' % npv)

    print('\nFall out or false positive rate: %f' % fpr)
    print('False negative rate : %f' % fnr)
    print('False discovery rate : %f' % fdr)

    print('\nPrecision : %f' % precision)
    print('Recall : %f' % recall)
    print('Overall accuracy for Classifier : %f' % acc)

    return {
        "Split": split_name,
        "Accuracy": 0.0 if np.isnan(acc) else acc,
        "Precision": 0.0 if np.isnan(precision) else precision,
        "Recall": 0.0 if np.isnan(recall) else recall,
        "Specificity": 0.0 if np.isnan(tnr) else tnr,
        "F1-Score": f1
    }

# ==========================================
# 6. RUN ALL SPLITS
# ==========================================
results = [
    evaluate_split(0.6, "40-60"),
    evaluate_split(0.4, "60-40"),
    evaluate_split(0.2, "80-20")
]

df = pd.DataFrame(results)

print("\nSummary Table:\n")
print(df)

# ==========================================
# 7. BAR CHART ONLY
# ==========================================
sns.set_style("whitegrid")

plot_df = df.set_index("Split")

ax = plot_df.plot(
    kind='bar',
    figsize=(12, 6),
    width=0.75,
    color=['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2']
)

plt.title("Gradient Boosting Performance Comparison for Different Train-Test Splits")
plt.ylabel("Score")
plt.xlabel("Train-Test Split")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc='lower right')

for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', padding=2)

plt.tight_layout()
plt.show()