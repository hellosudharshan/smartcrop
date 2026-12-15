# 🌱 SmartCrop — Intelligent Crop Recommendation

[![CI](https://github.com/hellosudharshan/smartcrop/actions/workflows/ci.yml/badge.svg)](https://github.com/hellosudharshan/smartcrop/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-ff4b4b)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

SmartCrop tells a farmer which crop suits a field best. You enter seven readings
(soil nitrogen, phosphorus, potassium, pH, temperature, humidity and rainfall),
and a machine-learning model ranks 22 crops and shows how confident it is in each.

![SmartCrop](assets/hero.jpg)

## Features

- **Top-3 recommendations** with confidence scores, not just a single label
- **Validated numeric inputs** with sensible ranges for every reading
- **Honest model comparison**: Random Forest, SVM and Logistic Regression scored
  with 5-fold stratified cross-validation, shown inside the app
- **User accounts** stored in SQLite with salted PBKDF2-SHA256 password hashes
- **Admin page** to see registered users. It is off unless an admin password is configured.
- Tests, linting and CI on every push, plus a Dockerfile

## Model results

| Model                  | 5-fold CV accuracy |
|------------------------|--------------------|
| **Random Forest** (used) | **99.6% ± 0.3%** |
| Support Vector Machine | 98.4% ± 0.4%       |
| Logistic Regression    | 97.1% ± 0.2%       |

Reproduce with `python scripts/train.py`.

## Quick start

```bash
git clone https://github.com/hellosudharshan/smartcrop.git
cd smartcrop
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, sign up, log in and choose **Recommend**.
The model trains on first launch (about a second) and is cached in `models/`.

### Enable the admin page (optional)

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then set admin_password
# or
export SMARTCROP_ADMIN_PASSWORD="something-long"
```

Log in on the **Admin** page with username `admin`.

### Run with Docker

```bash
docker build -t smartcrop .
docker run -p 8501:8501 -e SMARTCROP_ADMIN_PASSWORD=something-long smartcrop
```

## Project structure

```
smartcrop/
├── app.py                    # Streamlit UI (thin layer over src/)
├── src/smartcrop/
│   ├── config.py             # paths, feature definitions, env settings
│   ├── data.py               # dataset loading and validation
│   ├── model.py              # model candidates, CV evaluation, train/save/recommend
│   └── auth.py               # user store and password hashing
├── scripts/train.py          # compare models, train and save the default
├── tests/                    # pytest suite for model and auth
├── data/crop_recommendation.csv
├── assets/hero.jpg
├── .streamlit/               # theme and secrets example
├── .github/workflows/ci.yml  # ruff + pytest + training on Python 3.10 and 3.12
├── Dockerfile
├── Procfile                  # Heroku/Render style deploys
├── pyproject.toml
└── requirements.txt
```

## Configuration

| Variable                   | Default                         | Purpose                     |
|----------------------------|---------------------------------|-----------------------------|
| `SMARTCROP_DATA`           | `data/crop_recommendation.csv`  | Training data               |
| `SMARTCROP_MODEL`          | `models/model.joblib`           | Saved model                 |
| `SMARTCROP_DB`             | `instance/users.db`             | User database               |
| `SMARTCROP_ADMIN_PASSWORD` | unset (admin disabled)          | Admin login password        |

## Development

```bash
pip install -r requirements-dev.txt
pytest          # tests
ruff check .    # lint
ruff format .   # format
```

## Dataset

The Crop Recommendation dataset has 2,200 rows covering 22 crops
(100 each), with N, P, K, temperature, humidity, pH and rainfall per row.

## Credits

Created by **Dharshana S K** under the guidance of **Sudharshan Vijay SK**.

## License

[MIT](LICENSE)
