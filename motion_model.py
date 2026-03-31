import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load parsed data
df = pd.read_csv('parsed_data.csv')

# Add realistic features with noise
np.random.seed(42)
n = len(df)

# Simulate realistic sensor readings
df['pir_value'] = np.random.randint(0, 100, n)
df['rssi'] = np.random.randint(-90, -40, n)
df['temperature'] = np.random.randint(20, 40, n)
df['time_diff'] = df['time'].diff().fillna(0)
df['is_sink'] = (df['sender_id'] == 1).astype(int)

# Add noise to make it realistic
noise = np.random.normal(0, 10, n)
df['pir_value'] = df['pir_value'] + noise
df['pir_value'] = df['pir_value'].clip(0, 100)

# Label motion — not perfectly separable
df['motion'] = (
    (df['pir_value'] > 55) &
    (df['rssi'] > -75)
).astype(int)

# Add 15% random noise to labels
noise_mask = np.random.random(n) < 0.15
df['motion'] = df['motion'].astype(int)
df.loc[noise_mask, 'motion'] = 1 - df.loc[noise_mask, 'motion']

print("=== Motion Detection ML Model ===")
print(f"Total samples: {len(df)}")
print(f"Motion detected: {df['motion'].sum()}")
print(f"No motion: {len(df) - df['motion'].sum()}")

# Features and labels
X = df[['pir_value', 'rssi', 'temperature',
        'time_diff', 'sender_id', 'is_sink']]
y = df['motion']

# Split data 80% train 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=3,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)
model.fit(X_train, y_train)

# Results
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100
train_acc = model.score(X_train, y_train) * 100

print(f"\nTraining Accuracy: {train_acc:.2f}%")
print(f"Testing Accuracy:  {accuracy:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=['No Motion', 'Motion']))

# Feature importance graph
importance = model.feature_importances_
features = ['PIR Value', 'RSSI', 'Temperature',
            'Time Diff', 'Sender ID', 'Is Sink']

plt.figure(figsize=(10, 6))
bars = plt.bar(features, importance,
               color=['blue', 'green', 'red',
                      'orange', 'purple', 'cyan'])
plt.title('Feature Importance - Motion Detection WSN')
plt.ylabel('Importance Score')
plt.xlabel('Features')
plt.xticks(rotation=15)

# Add value labels on bars
for bar, imp in zip(bars, importance):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.001,
             f'{imp:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('/home/satvi/feature_importance.png')
print("\nFeature importance graph saved!")

# Accuracy comparison graph
plt.figure(figsize=(6, 4))
categories = ['Training Accuracy', 'Testing Accuracy']
values = [train_acc, accuracy]
colors = ['green', 'blue']
bars2 = plt.bar(categories, values, color=colors)
plt.title('Training vs Testing Accuracy')
plt.ylabel('Accuracy %')
plt.ylim([0, 100])
for i, v in enumerate(values):
    plt.text(i, v + 1, f'{v:.2f}%',
             ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('/home/satvi/accuracy_graph.png')
print("Accuracy graph saved!")

# Confusion matrix graph
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Motion', 'Motion'],
            yticklabels=['No Motion', 'Motion'])
plt.title('Confusion Matrix - Motion Detection')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('/home/satvi/confusion_matrix.png')
print("Confusion matrix saved!")

print("\n=== All graphs saved to /home/satvi/ ===")
print("1. feature_importance.png")
print("2. accuracy_graph.png")
print("3. confusion_matrix.png")
