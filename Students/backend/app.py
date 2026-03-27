## --- GROUP MEMBERS ---
##  Alexander Gamble - 30194498
##  Youssef Ibrahim - 30245637

from copy import deepcopy
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

SEEDED_USERS = {
    "1": {"id": "1", "first_name": "Ava", "user_group": 11},
    "2": {"id": "2", "first_name": "Ben", "user_group": 22},
    "3": {"id": "3", "first_name": "Chloe", "user_group": 33},
    "4": {"id": "4", "first_name": "Diego", "user_group": 44},
    "5": {"id": "5", "first_name": "Ella", "user_group": 55},
}

MODEL_PATH = Path(__file__).resolve().parent / "src" / "random_forest_model.pkl"
PREDICTION_COLUMNS = [
    "city",
    "province",
    "latitude",
    "longitude",
    "lease_term",
    "type",
    "beds",
    "baths",
    "sq_feet",
    "furnishing",
    "smoking",
    "cats",
    "dogs",
]

app = Flask(__name__)
# For this lab, allow cross-origin requests from the React dev server.
# This broad setup keeps local development simple and is not standard
# production practice.
CORS(app)
users = deepcopy(SEEDED_USERS)


# TODO: Define these Flask routes with @app.route():

# - GET /users
#   Return 200 on success. The frontend still expects a JSON array,
#   so return list(users.values()) instead of the dict directly.
@app.route("/users", methods=["GET"])
def getUsers():
    return jsonify(list(users.values())), 200

# - POST /users
#   Return 201 for a successful create, 400 for invalid input,
#   and 409 if the id already exists. Since users is a dict keyed by
#   id, use the id as the lookup key when checking for duplicates.
from flask import request, jsonify

@app.route("/users", methods=["POST"])
def postUsers():
    data = request.get_json()
    
    user_id = data.get("id")
    first_name = data.get("first_name")
    usergroup = data.get("user_group")

    if user_id in users:
        return jsonify({"message": f"User {user_id} already exists."}), 409

    if not all([user_id, first_name, usergroup]):
        return jsonify({"message": "Missing field error"}), 400

    users[user_id] = {"id": user_id, "first_name": first_name, "usergroup": usergroup}

    return jsonify({
        "id": user_id, 
        "first_name": first_name, 
        "user_group": usergroup, 
        "message": "Created user "+user_id+"."
    }), 201


# - PUT /users/<user_id>
#   Return 200 for a successful update, 400 for invalid input,
#   and 404 if the user does not exist. Update the matching record
#   with users[user_id] = {...} after confirming the key exists.
@app.route("/users/<user_id>", methods=["PUT"])
def putUsers(user_id):
    data = request.get_json()
    
    first_name = data.get("first_name")
    usergroup = data.get("user_group")

    if user_id in users:
        users[user_id] = {"id": user_id, "first_name": first_name, "usergroup": usergroup}

        return jsonify({
        "id": user_id, 
        "first_name": first_name, 
        "user_group": usergroup, 
        "message": "Updated User "+user_id+"."
        }), 200
        

    if not all([user_id, first_name, usergroup]):
        return jsonify({"message": "Missing field error"}), 400

    return jsonify({"message": f"User {user_id} does not exist."}), 404


# - DELETE /users/<user_id>
#   Return 200 for a successful delete and 404 if the user does not
#   exist. Delete with del users[user_id] after confirming the key
#   exists.
@app.route("/users/<user_id>", methods=["DELETE"])
def deleteUsers(user_id):

    if user_id in users:
        del users[user_id]
        return jsonify({"message": user_id + " Deleted successfully"}), 200
    
    return jsonify({"message": f"User {user_id} already exists."}), 404


#   Exercise2

# - POST /predict_house_price
@app.route("/predict_house_price", methods=["POST"])
def predictHousePrice():
    data = request.get_json()
    model = joblib.load(MODEL_PATH)
    predicted_price = 0


    try:
        sample_data = [
            data['city'],
            data['province'],
            float(data['latitude']),
            float(data['longitude']),
            data['lease_term'],
            data['type'],
            float(data['beds']),
            float(data['baths']),
            float(data['sq_feet']),
            data['furnishing'],
            data['smoking'],
            bool(data['pets']), 
            bool(data['pets']),
        ]

        sample_df = pd.DataFrame([sample_data], columns=[
            'city', 'province', 'latitude', 'longitude', 'lease_term',
            'type', 'beds', 'baths', 'sq_feet', 'furnishing',
            'smoking', 'cats', 'dogs'
        ])

        predicted_price = model.predict(sample_df)

    except KeyError as e:
        return jsonify({"error": "Missing data field", "field": str(e)}), 400

    except ValueError as e:
        return jsonify({"error": "Invalid numeric value", "details": str(e)}), 400

    except TypeError as e:
        return jsonify({"error": "Data type error", "details": str(e)}), 400

    except Exception as e:
        return jsonify({"error": "An unexpected error occurred", "details": str(e)}), 400



    return jsonify({"predicted_price" : predicted_price[0]}), 200




if __name__ == "__main__":
    app.run(debug=True, port=5050)
