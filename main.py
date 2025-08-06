import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, 
                           recall_score, f1_score, roc_auc_score)

# 1. Load and preprocess data
def load_data():
    columns = [
        'checking_account', 'duration', 'credit_history', 'purpose', 'credit_amount',
        'savings_account', 'employment', 'installment_rate', 'personal_status_sex',
        'other_debtors', 'residence_since', 'property', 'age', 'other_installment_plans',
        'housing', 'existing_credits', 'job', 'dependents', 'telephone', 'foreign_worker', 'class'
    ]
    df = pd.read_csv('german.data', delimiter=' ', header=None, names=columns)
    
    # Encode categorical variables
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = LabelEncoder().fit_transform(df[col])
    
    # Convert class to binary (1=Good, 0=Bad)
    df['class'] = df['class'].replace({2: 0, 1: 1})
    return df

# 2. Split data (60% train, 20% validation, 20% test)
def split_data(df):
    X = df.drop('class', axis=1)
    y = df['class']
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test

# 3. Train and evaluate models
def evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier()
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC AUC": roc_auc_score(y_test, y_pred)
        }
    return results

# 4. Fairness analysis by gender
def fairness_analysis(model, X_test, y_test):
    gender_groups = X_test['personal_status_sex'].unique()
    for group in gender_groups:
        mask = X_test['personal_status_sex'] == group
        y_true = y_test[mask]
        y_pred = model.predict(X_test[mask])
        print(f"\nGender Group {group}:")
        print(f"Sample Size: {len(y_true)}")
        print(f"Approval Rate: {y_pred.mean():.2f}")
        print(f"True Positive Rate: {recall_score(y_true, y_pred):.2f}")
        print(f"False Positive Rate: {(1 - precision_score(y_true, y_pred)):.2f}")

# Main execution
if __name__ == "__main__":
    # Load and split data
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    
    # Train and evaluate models
    results = evaluate_models(X_train, X_test, y_train, y_test)
    print("\nModel Performance:")
    for name, metrics in results.items():
        print(f"\n{name}:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
    
    # Fairness analysis with Decision Tree
    dt_model = DecisionTreeClassifier().fit(X_train, y_train)
    print("\nFairness Analysis (Decision Tree):")
    fairness_analysis(dt_model, X_test, y_test)