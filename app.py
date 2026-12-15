"""SmartCrop Streamlit app. Run with: streamlit run app.py"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from smartcrop import auth  # noqa: E402
from smartcrop import model as crop_model  # noqa: E402
from smartcrop.config import FEATURES, HERO_IMAGE  # noqa: E402
from smartcrop.data import load_dataset  # noqa: E402

st.set_page_config(page_title="SmartCrop", page_icon="🌱", layout="centered")


# ---------- cached resources ----------
@st.cache_resource
def get_model():
    return crop_model.load_or_train()


@st.cache_resource
def get_store() -> auth.UserStore:
    return auth.UserStore()


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_data(show_spinner="Cross-validating models…")
def get_scores() -> pd.DataFrame:
    return crop_model.evaluate_models(get_dataset())


def admin_password() -> str | None:
    if os.getenv("SMARTCROP_ADMIN_PASSWORD"):
        return os.environ["SMARTCROP_ADMIN_PASSWORD"]
    try:
        return st.secrets.get("admin_password")
    except Exception:  # noqa: BLE001 - no secrets.toml configured
        return None


# ---------- page sections ----------
def header() -> None:
    st.markdown(
        "<h1 style='text-align:center;color:#2e7d32;margin-bottom:0'>SmartCrop</h1>"
        "<p style='text-align:center;color:#558b2f'>Intelligent Crop Recommendation System</p>",
        unsafe_allow_html=True,
    )


def home_page() -> None:
    st.image(str(HERO_IMAGE), width="stretch")
    st.write(
        "SmartCrop suggests the crop best suited to a field from seven readings: "
        "the soil's nitrogen, phosphorus and potassium content, its pH, and the "
        "temperature, humidity and rainfall. A machine-learning model trained on "
        "2,200 field records ranks 22 crops and shows how confident it is."
    )
    st.info("Sign up or log in from the sidebar to get a recommendation.")


def recommendation_form() -> None:
    st.subheader("Get a crop recommendation")
    with st.form("reading"):
        cols = st.columns(2)
        reading = {}
        for i, f in enumerate(FEATURES):
            reading[f.column] = cols[i % 2].number_input(
                f"{f.label} ({f.unit})",
                min_value=f.min_value,
                max_value=f.max_value,
                value=f.default,
                step=f.step,
            )
        submitted = st.form_submit_button("Recommend", type="primary", width="stretch")

    if submitted:
        ranked = crop_model.recommend(get_model(), reading, top=3)
        best, confidence = ranked[0]
        st.success(f"Best crop: **{best.title()}** ({confidence:.0%} confidence)")
        st.caption("Other good options")
        for crop, p in ranked[1:]:
            st.progress(p, text=f"{crop.title()} — {p:.0%}")


def model_insights() -> None:
    with st.expander("How accurate is the model?"):
        scores = get_scores().copy()
        scores["accuracy"] = (scores["accuracy"] * 100).round(1)
        scores["std"] = (scores["std"] * 100).round(1)
        st.dataframe(
            scores.rename(columns={"model": "Model", "accuracy": "Accuracy %", "std": "± std %"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"5-fold stratified cross-validation. The app uses {crop_model.DEFAULT_MODEL}.")
    with st.expander("Browse the dataset"):
        st.dataframe(get_dataset(), width="stretch")


def login_page(store: auth.UserStore) -> None:
    st.subheader("Log in")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            if store.authenticate(username, password):
                st.session_state.user = username.strip()
                st.session_state.is_admin = False
                st.rerun()
            st.error("Wrong username or password. New here? Choose Sign up in the sidebar.")


def signup_page(store: auth.UserStore) -> None:
    st.subheader("Create an account")
    with st.form("signup"):
        username = st.text_input("Username")
        password = st.text_input(
            "Password", type="password", help=f"At least {auth.MIN_PASSWORD_LENGTH} characters"
        )
        confirm = st.text_input("Confirm password", type="password")
        if st.form_submit_button("Sign up"):
            if password != confirm:
                st.error("Passwords don't match.")
            else:
                try:
                    store.create_user(username, password)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.success("Account created. Choose Log in in the sidebar.")


def admin_page(store: auth.UserStore) -> None:
    expected = admin_password()
    if not expected:
        st.warning(
            "Admin login is turned off. Set `SMARTCROP_ADMIN_PASSWORD` or "
            "`admin_password` in `.streamlit/secrets.toml` to enable it."
        )
        return
    st.subheader("Admin login")
    with st.form("admin"):
        username = st.text_input("Username", value="admin")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            if auth.check_admin(username, password, expected):
                st.session_state.user = "admin"
                st.session_state.is_admin = True
                st.rerun()
            st.error("Wrong admin credentials.")


def about_page() -> None:
    st.subheader("About")
    st.markdown(
        "Created by **Dharshana S K** under the guidance of **Sudharshan Vijay SK**.\n\n"
        "Dataset: Crop Recommendation dataset (2,200 rows, 22 crops)."
    )


# ---------- main ----------
def main() -> None:
    header()
    store = get_store()
    user = st.session_state.get("user")

    if user:
        st.sidebar.success(f"Logged in as {user}")
        if st.sidebar.button("Log out"):
            st.session_state.clear()
            st.rerun()
        pages = ["Recommend", "About"]
        if st.session_state.get("is_admin"):
            pages.insert(1, "Users")
    else:
        pages = ["Home", "Log in", "Sign up", "Admin", "About"]

    page = st.sidebar.radio("Menu", pages)

    if page == "Home":
        home_page()
    elif page == "Log in":
        login_page(store)
    elif page == "Sign up":
        signup_page(store)
    elif page == "Admin":
        admin_page(store)
    elif page == "Recommend":
        recommendation_form()
        model_insights()
    elif page == "Users":
        st.subheader("Registered users")
        st.dataframe(
            pd.DataFrame(store.list_users(), columns=["Username", "Signed up"]),
            hide_index=True,
            width="stretch",
        )
    elif page == "About":
        about_page()


if __name__ == "__main__":
    main()
