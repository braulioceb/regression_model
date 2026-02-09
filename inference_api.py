jupyte#python libraries
from flask import Flask, request, jsonify
import pandas as pd
from datetime import datetime

#inner libraries
from src.inference.api.schemas import PredictRequest, PredictResponse, HealthResponse
from src.inference.plane_code.dataprep import InferenceDataprep
from src.inference.plane_code.inference import XGBoostInference

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health_check():
    """
    Health check endpoint
    """
    response = HealthResponse(status="ok")
    return jsonify(response.dict()), 200

@app.route("/predict", methods=["POST"])
def predict():
    """
    JSON esperado:
    {
        "input_path": "../../../data/raw/input.csv",
        "dataprep_path": "../../../data/dataprep.csv",
        "model_path": "../../../models/xgb.pkl",
        "output_path": "../../../data/outputs"
    }
    """

    body = request.json

    print("Inicia dataprep")
    data_path = body['input_path']
    output_path = body['output_path']
    print(data_path, output_path)
    dataprep = InferenceDataprep(data_path)
    data = dataprep.process()
    data.to_csv(output_path+f"/dataprep.csv", index=False)

    print('Inicia Inferencia')
    dataprep_path = body['dataprep_path']
    model_path = body['model_path']
    print('dataprep_path', dataprep_path)
    print('model_path', model_path)
    print('output_file', output_path)
    model = XGBoostInference(dataprep_path, model_path)
    predicts = model.predict()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    predicts.to_csv(output_path + f'/pred_{timestamp}.csv', index = False) 

    return jsonify({
        "status": "ok",
        "rows": predicts.shape[0],
        "output_path": output_path + f'/pred_{timestamp}.csv'
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)