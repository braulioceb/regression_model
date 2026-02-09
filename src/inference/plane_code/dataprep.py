import sys
from datetime import datetime
import pandas as pd
import numpy as np

class InferenceDataprep:
    """
    Handles data preprocessing and feature engineering for inference.
    Compatible with previously trained models.
    """

    def __init__(self, data_path: str = None):
        """
        Preprocess input data for inference and optionally save the result.
    
        Args:
            data_path (str, optional):
                Path to the input data file to be processed for prediction.
        
        Returns:
            None
        """
        self.data_path = data_path

    def process(self) -> pd.DataFrame:
        """
        Preprocess input data for inference and optionally save the result.
    
        Returns:
            pd.DataFrame:
                The preprocessed dataset ready for model inference.
        """
        data = pd.read_csv(self.data_path)
        [COLOCAR DATAPREP]

        return data

if __name__ == '__main__':
    print("Inicia dataprep")
    data_path = sys.argv[1]
    output_path = sys.argv[2]
    print(data_path, output_path)
    dataprep = InferenceDataprep(data_path)
    data = dataprep.process()
    data.to_csv(output_path+f"/dataprep.csv", index=False)