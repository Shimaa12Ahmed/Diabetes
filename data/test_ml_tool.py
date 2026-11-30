
from ml_tool import predict_diabetes_risk

sample_patient = {
    "Pregnancies": 2,
    "Glucose": 130,
    "BloodPressure": 70,
    "SkinThickness": 25,
    "Insulin": 100,
    "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 35
}

result = predict_diabetes_risk(sample_patient)
bad_patient = sample_patient.copy()
bad_patient["Glucose"] = -10

try:
    predict_diabetes_risk(bad_patient)
except ValueError as error:
    print("Negative Value Test:", error)

bad_patient = sample_patient.copy()
del bad_patient["BMI"]

try:
    predict_diabetes_risk(bad_patient)
except ValueError as error:
    print("Missing Feature Test:", error)

bad_patient = sample_patient.copy()
bad_patient["Glucose"] = "high"

try:
    predict_diabetes_risk(bad_patient)
except TypeError as error:
    print("Non-numeric Test:", error)
print(result)
