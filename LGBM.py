import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ==========================================
# 1. LOAD DATA
# ==========================================
dataset = pd.read_csv('CIC-IDS-2017.csv')
dataset.columns = dataset.columns.str.strip()

target_col = dataset.columns[-1]

dataset[target_col] = dataset[target_col].astype(str).str.strip()
dataset[target_col] = dataset[target_col].apply(
    lambda x: 0 if x.upper() == 'BENIGN' else 1
)

X = dataset.drop(columns=[target_col])
y = dataset[target_col].values

# ==========================================
# 2. CLEAN FEATURES
# ==========================================
X = X.replace([np.inf, -np.inf], np.nan)

for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.factorize(X[col].astype(str).str.strip())[0]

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
# 5. MODEL LOADING (LightGBM fallback)
# ==========================================
def get_model():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            random_state=42,
            n_estimators=200,
            learning_rate=0.1
        ), "LightGBM"
    except:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ), "RandomForest"

# ==========================================
# 6. FUNCTION FOR EACH SPLIT
# ==========================================
def evaluate_split(test_size, split_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    model, model_name = get_model()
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
    print(f"{model_name} Results for Split {split_name}")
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
# 7. RUN ALL SPLITS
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
# 8. BAR CHART
# ==========================================
sns.set_style("whitegrid")

plot_df = df.set_index("Split")

ax = plot_df.plot(
    kind='bar',
    figsize=(12, 6),
    width=0.75,
    color=['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2']
)

plt.title("LightGBM / RandomForest Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Train-Test Split")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc='lower right')

for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', padding=2)

plt.tight_layout()
plt.show()