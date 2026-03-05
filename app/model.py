import numpy as np
from sklearn.ensemble import IsolationForest

class RiskModel:
    def __init__(self):
        self.model = IsolationForest(
            contamination=0.1,
            random_state=42
        )

        # dummy training data for baseline behaviour
        baseline = np.array([
            [9,5,0,0,0],
            [10,3,0,0,0],
            [11,4,1,0,0],
            [13,2,0,0,1],
            [14,6,0,0,0],
            [15,5,0,0,0],
            [16,3,0,0,0]
        ])

        self.model.fit(baseline)

    def predict_risk(self, features):

        data = np.array([features])

        score = self.model.decision_function(data)[0]

        normalized = float((1 - score) / 2)

        if normalized < 0:
            normalized = 0

        if normalized > 1:
            normalized = 1

        return normalized


risk_model = RiskModel()