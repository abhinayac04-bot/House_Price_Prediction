import joblib
import pandas as pd

model = joblib.load("model.pkl")

sample_house = pd.DataFrame({
    "MedInc": [8.3252],
    "HouseAge": [41],
    "AveRooms": [6.98],
    "AveBedrms": [1.02],
    "Population": [322],
    "AveOccup": [2.55],
    "Latitude": [37.88],
    "Longitude": [-122.23]
})

prediction = model.predict(sample_house)

print("Predicted House Price:", prediction[0])