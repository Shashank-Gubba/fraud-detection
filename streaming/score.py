"""Run the exported TensorFlow network with NumPy in Flink workers."""

import math

import numpy as np

from fraud_detection import FEATURE_NAMES


class FraudModel:
    def __init__(self, artifact):
        if artifact["version"] != 1 or artifact["feature_names"] != list(FEATURE_NAMES):
            raise ValueError("Model artifact has an incompatible feature schema.")
        self.mean = np.asarray(artifact["mean"], dtype=np.float32)
        self.scale = np.asarray(artifact["scale"], dtype=np.float32)
        self.hidden_kernel = np.asarray(artifact["hidden_kernel"], dtype=np.float32)
        self.hidden_bias = np.asarray(artifact["hidden_bias"], dtype=np.float32)
        self.output_kernel = np.asarray(artifact["output_kernel"], dtype=np.float32)
        self.output_bias = artifact["output_bias"]
        self.threshold = artifact.get("threshold")

    def score(self, features):
        scaled = (np.asarray(features, dtype=np.float32) - self.mean) / self.scale
        hidden = np.maximum(scaled @ self.hidden_kernel + self.hidden_bias, 0)
        logit = float(hidden @ self.output_kernel) + self.output_bias
        if logit >= 0:
            return 1 / (1 + math.exp(-logit))
        exp_logit = math.exp(logit)
        return exp_logit / (1 + exp_logit)
