from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import IsolationForest
import numpy as np

app = FastAPI()

class Activity(BaseModel):
    userId: str
    loginHour: int
    filesAccessed: int
    downloads: int
    usbInserted: int
    failedLogins: int

model = IsolationForest(contamination=0.1)

training_data = np.array([
    [9,5,0,0,0],
    [10,4,0,0,0],
    [11,6,1,0,0],
    [13,3,0,0,0],
    [14,5,0,0,0]
])

model.fit(training_data)

@app.get("/")
def root():
    return {"service": "SentinelAI ML Engine running"}

@app.post("/predict")
def predict(activity: Activity):

    features = np.array([[
        activity.loginHour,
        activity.filesAccessed,
        activity.downloads,
        activity.usbInserted,
        activity.failedLogins
    ]])

    score = model.decision_function(features)[0]
    risk = float((1 - score) / 2)

    return {
        "userId": activity.userId,
        "riskScore": risk
    }