from pydantic import BaseModel, Field
from typing import Literal


class HealthResponse(BaseModel):
    """
    Response for the health check endpoint.
    """
    status: Literal["ok"]


class PredictRequest(BaseModel):
    """
    Expected JSON body for the /predict endpoint.
    """
    input_path: str = Field(..., description="Path to the raw input CSV file")
    dataprep_path: str = Field(..., description="Path to the preprocessed CSV file")
    model_path: str = Field(..., description="Path to the pickled XGBoost model")
    output_path: str = Field(..., description="Directory where outputs (dataprep + predictions) will be saved")


class PredictResponse(BaseModel):
    """
    Response for the /predict endpoint.
    """
    status: Literal["ok"]
    rows: int = Field(..., description="Number of rows predicted")
    output_path: str = Field(..., description="Directory where outputs were saved")