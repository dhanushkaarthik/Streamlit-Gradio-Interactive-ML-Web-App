# Titanic Survival Predictor

A Streamlit interactive ML web app based on the historical Titanic passenger
dataset. The app loads a saved `joblib` model and shows both the survival
probability and a binary prediction.

## Run locally

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Training

`train_model.py` downloads the Titanic dataset, cleans the four app features,
trains a Random Forest classifier, prints evaluation metrics, and saves
`model.joblib`.

Feature order:

1. `pclass`
2. `sex` (`female = 1`, `male = 0`)
3. `age`
4. `fare`

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Create a Streamlit Community Cloud app.
3. Select `app.py` as the main file.
4. Add the repository as public or grant Cloud access if private.
5. Deploy and test the public URL on a phone.

This is an educational project using historical data, not medical, legal,
financial, or personal advice.
