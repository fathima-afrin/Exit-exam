from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open('model (1).pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    # Get features from the incoming JSON request
    data = request.get_json(force=True)
    # Example: ['danceability', 'acousticness', 'tempo', 'valence', 'liveness']
    features = [data.get('danceability'), data.get('acousticness'), data.get('tempo'), data.get('valence'), data.get('liveness')]
    # Convert to numpy array and reshape for prediction
    input_array = np.array(features).reshape(1, -1)
    # Make prediction
    prediction = model.predict(input_array)
    # Return the prediction as JSON
    return jsonify({'predicted_points': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)