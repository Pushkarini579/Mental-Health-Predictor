# Mental Health Signal — Student Wellness Analytics

A full-stack machine learning web application that predicts a student's **Mental Health Score (0–10)** from demographic details, social media & phone usage habits, study/sleep/exercise routines, and perceived stress level.

> **Disclaimer:** Built for informational and educational purposes only — this is not a clinical or medical assessment.

## Live Deployment

- **Frontend App:** [Mental Health Signal — Student Wellness Analytics](https://mental-health-predictor-2-iigc.onrender.com/)
- **Backend API (Render):** https://mental-health-predictor-1-gtab.onrender.com (Swagger docs at `/docs`)

---

## Project Structure

```text
Mental Health Predictor/
├── MLproject (1).ipynb                             # EDA, preprocessing, model comparison & export
├── Student Social Media And Mental Health Impact.csv # Training dataset (5,000 rows, 13 columns)
├── Mental_Health_Model.pkl                         # Serialized Scikit-Learn Pipeline (preprocessor + RandomForestRegressor)
├── main.py                                         # FastAPI backend serving / and /predict
├── index.html                                      # Frontend UI (form + SVG gauge result panel)
├── style.css                                       # Responsive styling & theme tokens
├── script.js                                       # Client-side validation, API fetch & gauge animation
├── requirements.txt                                # Python dependencies
├── .python-version                                 # Pinned Python version (3.12.8) for deployment compatibility
└── .gitignore                                      # Ignored local/venv/cache files
```

---

## How It Works (End-to-End Architecture)

```text
[ Browser UI: index.html + style.css + script.js ]
        │
        │  1. Client-side validation (StudentData schema)
        │  2. POST /predict (JSON)
        ▼
[ FastAPI Backend: main.py ]
        │
        │  3. Pydantic validation (StudentData)
        │  4. Feature engineering: map Country -> Grouped_country
        │  5. Build single-row pandas DataFrame
        ▼
[ Scikit-Learn Pipeline: Mental_Health_Model.pkl ]
        │
        ├─► ColumnTransformer (preprocessor)
        │     ├── Skewed Numeric   ['Study_Hours']               -> log1p -> StandardScaler
        │     ├── Plain Numeric    ['Age', 'Avg_Daily_Usage_Hours',
        │     │                     'Daily_Unlocks', 'Sleep_Hours_Per_Night',
        │     │                     'Physical_Activity_Hours']   -> StandardScaler
        │     ├── Ordinal          ['Stress_Level']              -> OrdinalEncoder (Low < Medium < High < Very High)
        │     └── Nominal          ['Gender', 'Academic_Level',
        │                           'Most_Used_Platform',
        │                           'Purpose_Of_Use',
        │                           'Grouped_country']           -> OneHotEncoder(handle_unknown='ignore')
        │
        └─► RandomForestRegressor(random_state=42)
        │
        │  6. Returns {"predicted_mental_health_score": <float>}
        ▼
[ Browser UI ] -> Animates 0–10 gauge & displays wellness band
```

---

## Machine Learning Pipeline (`MLproject (1).ipynb`)

### Dataset
- **File:** `Student Social Media And Mental Health Impact.csv` (`5,000` rows, `13` columns, no missing values)
- **Cleaning:** Dropped `2` duplicate rows (`4,998` rows remaining) and clipped `Physical_Activity_Hours` at `lower=0`.
- **Feature Engineering:** `Country` has 111 unique values; it is bucketed into `Grouped_country` using the top 10 values (`Other`, `India`, `USA`, `Canada`, `Australia`, `UK`, `Germany`, `Mexico`, `Turkey`, `France`) with all remaining countries mapped to `Other`.

### Model Comparison
Evaluated using `train_test_split(..., test_size=30, random_state=42)`:

| Model | Test R² | Train R² | MAE | RMSE |
| --- | --- | --- | --- | --- |
| Linear Regression | 0.6690 | 0.7302 | 0.5527 | 0.6689 |
| **Random Forest (default, exported)** | **0.9347** | **0.9854** | **0.2204** | **0.2972** |
| Random Forest (RandomizedSearchCV tuned) | 0.9159 | 0.9590 | 0.2593 | 0.3372 |

The default `RandomForestRegressor` pipeline achieved the highest test R² (`0.9347`) and lowest error, so it was exported to `Mental_Health_Model.pkl`.

---

## Backend API (`main.py`)

### Endpoints

- **`GET /`**  
  Health/welcome check returning `"Welcome to the Mental Health Predictor!"`.

- **`POST /predict`**  
  Accepts a JSON payload matching `StudentData` and returns `PredictionResponse`:

  **Request Body:**
  ```json
  {
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 4.5,
    "daily_unlocks": 120,
    "study_hours": 4.0,
    "physical_activity_hours": 1.5,
    "sleep_hours_per_night": 7.0,
    "stress_level": "Medium"
  }
  ```

  **Validation Constraints (`StudentData`):**
  - `age`: integer (`10`–`100`)
  - `gender`: `"Male"` | `"Female"`
  - `country`: string (mapped to `Grouped_country` server-side)
  - `academic_level`: `"High School"` | `"Undergraduate"` | `"Graduate"`
  - `most_used_platform`: `"Facebook"` | `"LinkedIn"` | `"Instagram"` | `"Snapchat"` | `"Twitter"` | `"YouTube"` | `"TikTok"` | `"LINE"` | `"KakaoTalk"` | `"VKontakte"` | `"WhatsApp"` | `"WeChat"`
  - `purpose_of_use`: `"Networking"` | `"Education"` | `"Entertainment"` | `"News"`
  - `avg_daily_usage_hours`: float (`0`–`24`)
  - `daily_unlocks`: integer (`>= 0`)
  - `study_hours`: float (`0`–`24`)
  - `physical_activity_hours`: float (`0`–`24`)
  - `sleep_hours_per_night`: float (`0`–`24`)
  - `stress_level`: `"Low"` | `"Medium"` | `"High"` | `"Very High"`

  **Response Body:**
  ```json
  {
    "predicted_mental_health_score": 6.84
  }
  ```

---

## Frontend (`index.html`, `style.css`, `script.js`)

- **3-Section Input Form:**
  1. **Profile:** Age, Gender, Country (with top-country datalist suggestions; any country text is accepted).
  2. **Academic & Digital Habits:** Academic level, Most-used platform, Primary purpose, Avg. daily screen time (hrs), Daily phone unlocks.
  3. **Lifestyle & Stress:** Study hours/day, Physical activity/day, Sleep/night, Perceived stress level (4-button segmented control).
- **Result Panel:**
  - Switches cleanly between `idle`, `loading`, `result`, and `error` states.
  - Animates an SVG semicircular gauge (`0–10`) and maps the score to a signal band:
    - `< 4`: `Signal: strained`
    - `4 – < 7`: `Signal: balanced`
    - `>= 7`: `Signal: strong`
  - Maps FastAPI `422` validation errors back onto individual form inputs.

---

## Running Locally

### Prerequisites
- Python **3.12.8** (recommended to match `.python-version` and the pickled `scikit-learn==1.6.1` pipeline)

### 1. Set Up the Backend
```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the FastAPI server
uvicorn main:app --port 2200 --reload
```
The API will be available at `http://127.0.0.1:2200` (interactive Swagger docs at `http://127.0.0.1:2200/docs`).

### 2. Run the Frontend
By default, `script.js` points `API_BASE` to the deployed Render service (`https://mental-health-predictor-1-gtab.onrender.com`).

- To test against your **local backend**, update line 4 in `script.js`:
  ```js
  const API_BASE = "http://127.0.0.1:2200";
  ```
- Open `index.html` directly in a browser or serve the folder with a local static server (e.g., `python -m http.server 5500`) and visit `http://127.0.0.1:5500`.

---

## Tech Stack

- **ML & Data:** Python 3.12.8, Pandas, NumPy, Scikit-Learn (`1.6.1`), Joblib, Matplotlib, Seaborn
- **Backend:** FastAPI, Pydantic, Uvicorn (deployed on Render)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (ES6+) (deployed on Render)
