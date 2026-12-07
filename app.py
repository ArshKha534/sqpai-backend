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

# --- SCORE WEIGHTS ---
# Each factor can move the final 1-10 score by at most this many points, up or down.
STRESS_MAX = 5.0
SLEEP_MAX = 5.0
AGE_MAX = 2.0
GENDER_MAX = 2.0

# The AI's prediction sets the starting point, but is kept within this many
# points of the middle of the scale so it can't overpower the factors above.
SCORE_CENTER = 5.5
AI_BASELINE_MAX = 1.0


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


def stress_adjustment(stress):
    """+5 at stress 1, -5 at stress 10, straight line in between."""
    stress = clamp(stress, 1, 10)
    return STRESS_MAX * (5.5 - stress) / 4.5


def sleep_adjustment(hours, age):
    """+5 at the middle of the healthy range for the user's age, falling to -5
    once sleep is far outside that range (too little or too much)."""
    min_healthy, max_healthy = healthy_sleep_range(age)
    ideal = (min_healthy + max_healthy) / 2
    half_width = (max_healthy - min_healthy) / 2
    worst_distance = half_width * 2 + 0.5  # hours away from ideal that scores -5
    distance = abs(hours - ideal)
    return SLEEP_MAX - 2 * SLEEP_MAX * clamp(distance / worst_distance, 0, 1)


def age_adjustment(age):
    """Sleep quality tends to decline with age: +2 at 18 and under,
    -2 at 80 and over, straight line in between."""
    return AGE_MAX - 2 * AGE_MAX * clamp((age - 18) / (80 - 18), 0, 1)


def gender_adjustment(gender):
    """Follows the direction the trained model learned (slightly higher
    quality for women in the training data). Unknown values have no effect."""
    if gender == "Female":
        return GENDER_MAX
    if gender == "Male":
        return -GENDER_MAX
    return 0.0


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

        # AI baseline, kept near the middle of the scale
        ai_score = ai_expected_score(user_hours, user_gender, user_age, user_stress)
        baseline = SCORE_CENTER + clamp(ai_score - SCORE_CENTER, -AI_BASELINE_MAX, AI_BASELINE_MAX)

        adjustments = {
            "stress": stress_adjustment(user_stress),
            "sleep": sleep_adjustment(user_hours, user_age),
            "age": age_adjustment(user_age),
            "gender": gender_adjustment(user_gender),
        }

        final_score = int(round(clamp(baseline + sum(adjustments.values()), 1, 10)))

        return jsonify({
            "quality": f"{final_score}/10",
            "breakdown": {
                "ai_baseline": round(baseline, 2),
                **{name: round(value, 2) for name, value in adjustments.items()},
            },
        })

    except Exception as e:
        return jsonify({"quality": f"Error running AI calculation: {str(e)}"})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
