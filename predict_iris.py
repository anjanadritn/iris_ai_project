# predict_iris.py
import joblib
import numpy as np
import os

MODEL_PATH = os.path.join('models', 'iris_svm_model.pkl')

def main():
    # Load the model
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Run iris_project.py first to create it.")
        return

    model = joblib.load(MODEL_PATH)

    print("🌷 Iris Flower Prediction")
    print("Enter measurements to predict the species (type 'quit' to exit):")

    try:
        while True:
            val = input("\nSepal length (cm): ")
            if val.strip().lower() == 'quit':
                break
            sepal_length = float(val)

            val = input("Sepal width (cm): ")
            if val.strip().lower() == 'quit':
                break
            sepal_width = float(val)

            val = input("Petal length (cm): ")
            if val.strip().lower() == 'quit':
                break
            petal_length = float(val)

            val = input("Petal width (cm): ")
            if val.strip().lower() == 'quit':
                break
            petal_width = float(val)

            features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            prediction = model.predict(features)[0]

            species = ['setosa', 'versicolor', 'virginica']
            predicted_species = species[int(prediction)]

            print(f"\n🔍 Predicted species: {predicted_species.upper()}\n")

    except ValueError:
        print("❌ Invalid number entered. Please try again.")
    except Exception as e:
        print("❌ Error:", e)

if __name__ == "__main__":
    main()
