import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
n_samples = 500
data = {
    'tenure': np.random.randint(1, 60, n_samples),  # Months subscribed
    'monthly_bill': np.random.uniform(10, 100, n_samples),
    'customer_service_calls': np.random.poisson(2, n_samples),
    'internet_speed': np.random.choice(['Low', 'Medium', 'High'], n_samples),
    'churn': np.random.binomial(1, 0.2, n_samples) # 20% churn rate
}
df = pd.DataFrame(data)
# Convert categorical feature to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['internet_speed'], drop_first=True)
# --- 2. Data Splitting and Preprocessing ---
X = df.drop('churn', axis=1)
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Scale numerical features
scaler = StandardScaler()
numerical_cols = ['tenure', 'monthly_bill', 'customer_service_calls']
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
# --- 3. Model Training and Feature Importance ---
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
feature_importances = pd.DataFrame({'Feature': X_train.columns, 'Importance': model.feature_importances_})
feature_importances = feature_importances.sort_values(by='Importance', ascending=False)
# --- 4. Model Evaluation ---
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
# --- 5. Visualization ---
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importances)
plt.title('Feature Importance')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Plot saved to feature_importance.png")
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("Plot saved to confusion_matrix.png")
# --- 6. Segmentation (Illustrative -  Further analysis needed for robust segmentation)---
#  This is a simplified example.  Real-world segmentation would involve more sophisticated techniques.
high_churn_segment = df[df['churn'] == 1]
print("\nExample High-Churn Segment (Illustrative):")
print(high_churn_segment.head())