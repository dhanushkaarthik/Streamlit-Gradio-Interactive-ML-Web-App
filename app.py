from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).with_name("model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def validate_inputs(pclass, sex, age, fare):
    if pclass not in (1, 2, 3):
        raise ValueError("Ticket class must be 1, 2 or 3.")
    if sex not in ("female", "male"):
        raise ValueError("Please choose a valid sex.")
    if not 1 <= age <= 80:
        raise ValueError("Age must be between 1 and 80.")
    if not 0 <= fare <= 500:
        raise ValueError("Fare must be between 0 and 500.")


st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon=":ship:",
    layout="centered",
)

st.title("Would this passenger have survived?")
st.write(
    "An interactive educational model trained on the Titanic passenger dataset."
)

if not MODEL_PATH.exists():
    st.error(
        "The saved model is missing. Run `python train_model.py` "
        "from this project folder, then restart the app."
    )
    st.stop()

with st.sidebar:
    st.header("Passenger details")
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=1)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    age = st.slider("Age", 1, 80, 30)
    fare = st.slider("Fare paid", 0.0, 500.0, 30.0, 1.0)

st.subheader("Prediction")

if st.button("Predict survival", type="primary", use_container_width=True):
    try:
        validate_inputs(pclass, sex, age, fare)
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "female" else 0, age, fare]],
            columns=FEATURES,
        )

        if not hasattr(model, "predict_proba"):
            raise ValueError("This model does not support probability predictions.")

        probability = float(model.predict_proba(row)[0][1])
        survived = probability >= 0.5

        left, right = st.columns(2)
        left.metric("Estimated chance of survival", f"{probability:.1%}")
        right.metric("Prediction", "Survived" if survived else "Did not survive")

        st.progress(probability)

    except FileNotFoundError:
        st.error("The model file could not be opened. Train and save it first.")
    except (ValueError, TypeError) as exc:
        st.warning(f"Please check the passenger details: {exc}")
    except Exception as exc:
        st.error(
            "The prediction could not be completed. "
            f"Details: {type(exc).__name__}: {exc}"
        )

st.caption(
    "A learning exercise based on the historical Titanic passenger dataset. "
    "It is not advice and should not be used for real-world decisions."
)
