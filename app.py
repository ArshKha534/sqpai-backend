import math
import os
import pickle
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Allows requests from your GitHub Pages site

# Load model and scaler
MODEL_PATH = 'best_mlp_model.pkl'
SCALER_PATH = 'scaler.pkl'

with open(MODEL_PATH, 'rb') as f:
    best_mlp_model = pickle.load(f)

with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

# --- SCORING ---
# Stress and sleep decide the score. Each earns 0 to 4.5 points on top of 1:
#   good   -> 4.5 points
#   normal -> 4.0 points
#   bad    -> 0 points
# so both good = 10, one bad + one normal = 5, both bad = 1.
POINTS_GOOD = 4.5
POINTS_NORMAL = 4.0

# Stress levels (1-10) for each category
STRESS_GOOD_MAX = 3     # 1-3 is good
STRESS_NORMAL = 5       # 5 is normal
STRESS_BAD_MIN = 8      # 8-10 is bad

# Sleep: hours away from the ideal for the user's age group
SLEEP_GOOD_BAND = 0.4   # within 40% of the healthy range's half-width = good
SLEEP_BAD_EXTRA = 1.5   # this many hours outside the healthy range = bad

# Age, gender and the AI only nudge results that fall in between the
# targets above, by this many points at most in total. Results of exactly
# 10, 5 and 1 are never moved.
NUDGE_AGE = 0.4
NUDGE_GENDER = 0.3
NUDGE_AI = 0.3
SCORE_CENTER = 5.5
ANCHOR_SCORES = (1, 5, 10)


def healthy_sleep_range(age):
    """Medically recommended nightly sleep (hours) for an age group."""
    if age <= 1:
        return 11.0, 18.0
    if age <= 5:
        return 10.0, 14.0
    if age <= 13:
        return 9.0, 12.0
    if age <= 17:
        return 8.0, 11.0
    return 7.0, 9.5


def clamp(value, low, high):
    return max(low, min(high, value))


def interpolate(x, x0, y0, x1, y1):
    """Straight line from (x0, y0) to (x1, y1), flat outside it."""
    if x1 == x0:
        return y1
    t = clamp((x - x0) / (x1 - x0), 0, 1)
    return y0 + (y1 - y0) * t


def stress_points(stress):
    """4.5 for stress 1-3, 4.0 at stress 5, 0 at stress 8 and above."""
    stress = clamp(stress, 1, 10)
    if stress <= STRESS_NORMAL:
        return interpolate(stress, STRESS_GOOD_MAX, POINTS_GOOD, STRESS_NORMAL, POINTS_NORMAL)
    return interpolate(stress, STRESS_NORMAL, POINTS_NORMAL, STRESS_BAD_MIN, 0.0)


def sleep_points(hours, age):
    """4.5 near the ideal hours for the user's age, 4.0 at the edge of the
    healthy range (e.g. 7 h or 9.5 h for adults), 0 once sleep is 1.5 h
    outside that range (too little or too much)."""
    min_healthy, max_healthy = healthy_sleep_range(age)
    ideal = (min_healthy + max_healthy) / 2
    half_width = (max_healthy - min_healthy) / 2
    distance = abs(hours - ideal)
    good_edge = half_width * SLEEP_GOOD_BAND
    if distance <= half_width:
        return interpolate(distance, good_edge, POINTS_GOOD, half_width, POINTS_NORMAL)
    return interpolate(distance, half_width, POINTS_NORMAL, half_width + SLEEP_BAD_EXTRA, 0.0)


def age_nudge(age):
    """Sleep quality tends to decline with age: +0.4 at 18 and under,
    -0.4 at 80 and over, straight line in between."""
    return interpolate(age, 18, NUDGE_AGE, 80, -NUDGE_AGE)


def gender_nudge(gender):
    """Follows the direction the trained model learned (slightly higher
    quality for women in the training data). Unknown values have no effect."""
    if gender == "Female":
        return NUDGE_GENDER
    if gender == "Male":
        return -NUDGE_GENDER
    return 0.0


def ai_nudge(ai_score):
    """The neural network's prediction, relative to the middle of the scale."""
    return clamp(ai_score - SCORE_CENTER, -NUDGE_AI, NUDGE_AI)


def nudge_strength(core_score):
    """0 on the target scores (10, 5, 1), rising to full strength 1 point
    away from them, so nudges only shape the results in between."""
    distance = min(abs(core_score - anchor) for anchor in ANCHOR_SCORES)
    return clamp(distance, 0, 1)


def ai_expected_score(hours, gender, age, stress):
    """Probability-weighted score from the neural network, so it is a
    smooth number rather than a single class."""
    if hasattr(scaler, 'feature_names_in_'):
        expected_cols = list(scaler.feature_names_in_)
    elif hasattr(best_mlp_model, 'feature_names_in_'):
        expected_cols = list(best_mlp_model.feature_names_in_)
    else:
        raise ValueError("Scaler missing feature_names_in_ metadata.")

    # Create zero-initialized DataFrame with exact training columns
    input_data = pd.DataFrame(0.0, index=[0], columns=expected_cols)

    # Fill numerical features if present
    if 'Sleep Duration' in input_data.columns: input_data['Sleep Duration'] = hours
    if 'Age' in input_data.columns: input_data['Age'] = age
    if 'Stress Level' in input_data.columns: input_data['Stress Level'] = stress
    if 'Physical Activity Level' in input_data.columns: input_data['Physical Activity Level'] = 55
    if 'Heart Rate' in input_data.columns: input_data['Heart Rate'] = 72
    if 'Daily Steps' in input_data.columns: input_data['Daily Steps'] = 6500
    if 'Systolic Blood Pressure' in input_data.columns: input_data['Systolic Blood Pressure'] = 120
    if 'Diastolic Blood Pressure' in input_data.columns: input_data['Diastolic Blood Pressure'] = 80

    # One-hot encoded categorical matching
    gender_col = f"Gender_{gender}"
    if gender_col in input_data.columns:
        input_data[gender_col] = 1

    # Default standard category values for auxiliary encoded features
    for default_cat in ['BMI Category_Normal', 'BMI Category_Normal Weight', 'Occupation_Doctor']:
        if default_cat in input_data.columns:
            input_data[default_cat] = 1
            break

    input_scaled = scaler.transform(input_data)
    probabilities = best_mlp_model.predict_proba(input_scaled)[0]
    return float(sum(p * c for p, c in zip(probabilities, best_mlp_model.classes_)))


@app.route('/', methods=['GET'])
def health_check():
    return jsonify({"status": "sqpAI Backend is running 24/7!"})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        user_hours = float(data.get("hours", 7.0))
        user_gender = data.get("gender", "Male")
        user_age = int(data.get("age", 30))
        user_stress = int(data.get("stress", 5))

        # 🛑 SAFEGUARD: Physical Limits (Keeps explanatory error message)
        if user_hours > 24 or user_hours < 0 or user_age < 0 or user_age > 120:
            return jsonify({"quality": "1/10 (Error: Input values physically impossible)"})

        # Stress and sleep decide the score
        stress = stress_points(user_stress)
        sleep = sleep_points(user_hours, user_age)
        core_score = 1 + stress + sleep

        # Age, gender and the AI nudge only the in-between results
        ai_score = ai_expected_score(user_hours, user_gender, user_age, user_stress)
        strength = nudge_strength(core_score)
        nudges = {
            "age": age_nudge(user_age) * strength,
            "gender": gender_nudge(user_gender) * strength,
            "ai": ai_nudge(ai_score) * strength,
        }

        final_score = int(math.floor(clamp(core_score + sum(nudges.values()), 1, 10) + 0.5))

        return jsonify({
            "quality": f"{final_score}/10",
            "breakdown": {
                "stress_points": round(stress, 2),
                "sleep_points": round(sleep, 2),
                **{f"{name}_nudge": round(value, 2) for name, value in nudges.items()},
            },
        })

    except Exception as e:
        return jsonify({"quality": f"Error running AI calculation: {str(e)}"})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
