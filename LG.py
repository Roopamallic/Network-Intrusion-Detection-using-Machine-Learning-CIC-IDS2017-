import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ==========================================
# 1. LOAD DATA
# ==========================================
dataset = pd.read_csv('CIC-IDS-2017.csv', low_memory=False)
dataset.columns = dataset.columns.str.strip()

X = dataset.iloc[:, :-1].copy()
y_raw = dataset.iloc[:, -1].astype(str).str.strip()

# BENIGN = 0, ATTACK = 1
y = np.where(y_raw == 'BENIGN', 0, 1)

# ==========================================
# 2. CLEAN FEATURES
# ==========================================
# Encode selected categorical columns
X.iloc[:, 1] = LabelEncoder().fit_transform(X.iloc[:, 1].astype(str).str.strip())
X.iloc[:, 8] = LabelEncoder().fit_transform(X.iloc[:, 8].astype(str).str.strip())

X = X.apply(pd.to_numeric, errors='coerce')

# Handle missing
X = SimpleImputer(strategy='mean').fit_transform(X).astype(np.float32)

# ==========================================
# 3. SAFE DIVISION
# ==========================================
def safe_div(a, b):
    return a / b if b != 0 else np.nan

# ==========================================
# 4. FUNCTION FOR EACH SPLIT
# ==========================================
def evaluate_split(test_size, split_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    # Scaling
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train).astype(np.float32)
    X_test = sc.transform(X_test).astype(np.float32)

    # LDA
    lda = LinearDiscriminantAnalysis(n_components=1)
    X_train_lda = lda.fit_transform(X_train, y_train)
    X_test_lda = lda.transform(X_test)

    # Logistic Regression
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    )

    model.fit(X_train_lda, y_train)
    y_pred = model.predict(X_test_lda)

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
    print(f"LDA + Logistic Regression Results for Split {split_name}")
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
# 5. RUN ALL SPLITS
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
# 6. BAR CHART ONLY
# ==========================================
sns.set_style("whitegrid")

plot_df = df.set_index("Split")

ax = plot_df.plot(
    kind='bar',
    figsize=(12, 6),
    width=0.75,
    color=['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2']
)

plt.title("LDA + Logistic Regression Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Train-Test Split")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc='lower right')

for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', padding=2)

plt.tight_layout()
plt.show()