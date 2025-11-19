# Your First AI Project - Iris Flower Classification
print("🚀 Starting Your First AI Project!")

# Import libraries
try:
    import pandas as pd
    import numpy as np
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    import seaborn as sns
    import matplotlib.pyplot as plt
    print("✅ All libraries imported successfully!")
except ImportError as e:
    print(f"❌ Missing library: {e}")
    print("Please run: pip install pandas numpy scikit-learn matplotlib seaborn")

# Load the dataset
print("\n📊 Loading Iris Dataset...")
iris = load_iris()
X = iris.data  # Features
y = iris.target  # Target labels

print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Feature names: {iris.feature_names}")
print(f"Target names: {list(iris.target_names)}")

# Split data
print("\n🔀 Splitting data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Train the SVM Model
print("\n🤖 Training the SVM Model...")
svm_model = SVC(random_state=42)
svm_model.fit(X_train, y_train)
print("✅ SVM Model training completed!")

# Evaluate the model
print("\n📈 Evaluating SVM Model...")
y_pred_svm = svm_model.predict(X_test)
accuracy_svm = accuracy_score(y_test, y_pred_svm)
print(f"🎯 SVM Model Accuracy: {accuracy_svm:.2%}")

# Confusion Matrix
print("\n📊 Displaying Confusion Matrix...")
cm = confusion_matrix(y_test, y_pred_svm)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - SVM Model")
plt.show()

# Classification Report
print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred_svm, target_names=iris.target_names))

# Make predictions on new data
print("\n🔮 Making Predictions on New Flowers...")
new_flowers = np.array([
    [5.1, 3.5, 1.4, 0.2],  # Setosa
    [6.7, 3.0, 5.2, 2.3],  # Virginica
    [5.9, 2.8, 4.1, 1.2]   # Versicolor
])

predictions = svm_model.predict(new_flowers)

for i, flower in enumerate(new_flowers):
    species = iris.target_names[predictions[i]]
    print(f"Flower {i+1}: {flower} → Predicted: {species}")

print("\n🎉 GREAT JOB! You upgraded your AI model with SVM + Confusion Matrix!")
 
 # Save the model
import joblib
joblib.dump(svm_model, 'iris_svm_model.pkl')
print("💾 Model saved as iris_svm_model.pkl")
