import pickle
import pandas as pd
import numpy as np
import sys
from datetime import datetime

class XGBoostInference:
    """
    Handles inference for a pickled XGBoost model, including preprocessing.
    """

    def __init__(self, dataprep_path: str, model_path: str):
        self.dataprep_path = dataprep_path
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

    def predict(self) -> pd.DataFrame:
        dataprep_path = self.dataprep_path
        data = pd.read_csv(dataprep_path)
        predicts = self.model.predict(data)
        predicts = pd.DataFrame({"target_pred": predicts})
        return predicts

if __name__ == '__main__':
    print('Inicia Inferencia')
    dataprep_path = sys.argv[1]
    model_path = sys.argv[2]
    output_file = sys.argv[3]
    print('dataprep_path', dataprep_path)
    print('model_path', model_path)
    print('output_file', output_file)
    model = XGBoostInference(dataprep_path, model_path)
    predicts = model.predict()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    predicts.to_csv(output_file + f'/pred_{timestamp}.csv', index = False) 