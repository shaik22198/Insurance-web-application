import pandas as pd
import streamlit as st
import mysql.connector
from mysql.connector import Error
import hashlib
import re
from train_model.faq_train import document_rag
from train_model.bike_custom_imputer import CityRiskScoreImputer
import joblib
from pathlib import Path
import google.generativeai as genai
from dotenv import load_dotenv
import os
import warnings


BASE_DIR = Path(__file__).resolve().parent


warnings.filterwarnings('ignore')

# ------------------------------------------------------------
# LOAD .env FILE
# ------------------------------------------------------------

load_dotenv()

# ------------------------------------------------------------
# GET GEMINI API KEY
# ------------------------------------------------------------

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

if not GEMINI_API_KEY:
    raise ValueError(
        'GEMINI_API_KEY not found. Check your .env file.'
    )

# ------------------------------------------------------------
# CONFIGURE GEMINI
# ------------------------------------------------------------

genai.configure(
    api_key=GEMINI_API_KEY
)
# for m in genai.list_models():
#     print(m.name)
# ------------------------------------------------------------
# LOAD GEMINI MODEL
# ------------------------------------------------------------

gemini = genai.GenerativeModel(
    'models/gemini-2.5-flash'
)


# =========================
# CONFIG (EDIT THESE)
# =========================
DB_CONFIG = {
    "host": "localhost",
    "user": "shaik",
    "password": "Password@000",
    "database": "acko_db",
    "port": 3306,
}

TABLE_NAME = "users"  # same table for customer + management


# =========================
# DB HELPERS
# =========================
def get_conn():
    return mysql.connector.connect(**DB_CONFIG)


def init_db():
    """Create table if not exists. Run once at app start."""
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            id INT AUTO_INCREMENT PRIMARY KEY,
            full_name VARCHAR(255) NULL,
            email VARCHAR(255) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            role ENUM('customer','management') NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    cur.close()
    conn.close()


def run_query_one(query, params):
    conn = get_conn()
    cur = conn.cursor(dictionary=True)
    cur.execute(query, params)
    row = cur.fetchone()
    cur.close()
    conn.close()
    return row


def run_execute(query, params):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(query, params)
    conn.commit()
    cur.close()
    conn.close()


# =========================
# AUTH HELPERS
# =========================
def hash_password(password: str) -> str:
    """Simple SHA-256 hash. For production, use bcrypt/argon2."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def is_valid_email(email: str) -> bool:
    return bool(re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", email.strip()))


def find_user(email: str, role: str):
    return run_query_one(
        f"SELECT * FROM {TABLE_NAME} WHERE email=%s AND role=%s",
        (email.strip().lower(), role),
    )


def verify_login(email: str, password: str, role: str):
    user = run_query_one(
        f"""
        SELECT * FROM {TABLE_NAME}
        WHERE email=%s AND password_hash=%s AND role=%s
        """,
        (email.strip().lower(), hash_password(password), role),
    )
    return user


def register_customer(full_name: str, email: str, password: str):
    email = email.strip().lower()

    # prevent duplicate email (customer OR management)
    existing = run_query_one(
        f"SELECT id, role FROM {TABLE_NAME} WHERE email=%s",
        (email,),
    )
    if existing:
        return False, f"Email already exists (role: {existing['role']}). Try signing in."

    run_execute(
        f"""
        INSERT INTO {TABLE_NAME} (full_name, email, password_hash, role)
        VALUES (%s, %s, %s, 'customer')
        """,
        (full_name.strip(), email, hash_password(password)),
    )
    return True, "Registration successful! Please sign in."


# =========================
# "REDIRECT" / ROUTING
# =========================
def go_to(page: str):
    st.session_state.page = page
    st.rerun()


def logout():
    st.session_state.authed = False
    st.session_state.user = None
    st.session_state.role = None
    go_to("login")


# =========================
# PAGES
# =========================
def page_login():
    st.title("Acko Insurance Portal")

    # Choose login type
    login_type = st.selectbox("Login as", ["Customer", "Management"])

    if login_type == "Customer":
        option = st.radio("Customer options", ["Sign In", "Register"], horizontal=True)

        if option == "Sign In":
            st.subheader("Customer Sign In")
            email = st.text_input("Email", key="cust_login_email")
            password = st.text_input("Password", type="password", key="cust_login_pass")

            if st.button("Sign In", key="cust_signin_btn"):
                if not is_valid_email(email):
                    st.error("Enter a valid email.")
                    return
                if not password:
                    st.error("Password cannot be empty.")
                    return

                user = verify_login(email, password, role="customer")
                if user:
                    st.session_state.authed = True
                    st.session_state.user = user
                    st.session_state.role = "customer"
                    go_to("customer")
                else:
                    st.error("Invalid customer credentials.")

        else:
            st.subheader("Customer Registration")
            full_name = st.text_input("Full Name", key="cust_reg_name")
            email = st.text_input("Email", key="cust_reg_email")
            password = st.text_input("Create Password", type="password", key="cust_reg_pass")
            confirm = st.text_input("Confirm Password", type="password", key="cust_reg_confirm")

            if st.button("Register", key="cust_register_btn"):
                if not full_name.strip():
                    st.error("Full name is required.")
                    return
                if not is_valid_email(email):
                    st.error("Enter a valid email.")
                    return
                if len(password) < 6:
                    st.error("Password must be at least 6 characters.")
                    return
                if password != confirm:
                    st.error("Passwords do not match.")
                    return

                ok, msg = register_customer(full_name, email, password)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    else:
        st.subheader("Management Sign In")
        email = st.text_input("Email", key="mgmt_login_email")
        password = st.text_input("Password", type="password", key="mgmt_login_pass")

        if st.button("Sign In", key="mgmt_signin_btn"):
            if not is_valid_email(email):
                st.error("Enter a valid email.")
                return
            if not password:
                st.error("Password cannot be empty.")
                return

            user = verify_login(email, password, role="management")
            if user:
                st.session_state.authed = True
                st.session_state.user = user
                st.session_state.role = "management"
                go_to("management")
            else:
                st.error("Invalid management credentials.")

    st.divider()
    st.caption("Tip: Management users should be inserted in DB manually (no registration).")


def page_customer():
    df = pd.read_csv(BASE_DIR/"docs"/"acko_bike_quotation.csv")
    df_car = pd.read_csv(BASE_DIR/"docs"/"acko_car_quotation.csv")
    
    st.title("Customer Dashboard")
    user = st.session_state.user
    st.success(f"Welcome, {user.get('full_name') or 'Customer'}!")


    st.title('ACKO Insurance Assistant')

    question = st.text_input(
        'Ask your insurance policy related question'
    )

    if st.button('Ask'):

        answer = document_rag(question)

        st.write(answer)
    #-------------------------------Get a quote-----------------------------
    st.title("Get Insurance Quote")

    vehicle_type = st.selectbox(
        "Vehicle Type",
        ["Bike", "Car"],
        index=None,
        placeholder="select your vehicle type"  
    )
    if vehicle_type == "Bike":

        # Load trained pipeline
        model = joblib.load(BASE_DIR / "train_model"/ "bike_insurance_pipeline.pkl")

        st.subheader("Enter Vehicle Details")

        # Customer Details
        customer_age = st.number_input(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=30
        )

        city_list = sorted(df['city'].dropna().unique())
        city = st.selectbox(
        "City",
        options=city_list
        )

        city_tier = st.selectbox(
            "City Tier",
            [1,2,3]
        )

        # Leave blank if using custom city risk imputer
        city_risk_score = st.number_input(
            "City Risk Score",
            min_value=0.0,
            max_value=1.5,
            value=None,
            placeholder="Leave blank if unknown"
        )

        vehicle_make_list = sorted(df['vehicle_make'].dropna().unique())
        vehicle_make = st.selectbox("Vehicle make", options=vehicle_make_list)

        vehicle_model_list = sorted(df['vehicle_model'].dropna().unique())
        vehicle_model = st.selectbox("Model", options=vehicle_model_list)

        variant_list = sorted(df['variant'].dropna().unique())
        variant = st.selectbox("Variant", options=variant_list)


        segment_list = sorted(df['segment'].dropna().unique())
        segment = st.selectbox("segment", options=segment_list)

        fuel_type_list = sorted(df['fuel_type'].dropna().unique())
        fuel_type = st.selectbox("fuel type", options=fuel_type_list)

        vehicle_age_years = st.number_input(
            "Vehicle Age (Years)",
            min_value=0,
            max_value=50,
            value=1
        )

        engine_cc = st.number_input(
            "Engine CC",
            min_value=50,
            max_value=2500,
            value=125
        )

        idv = st.number_input(
            "Insured Declared Value (IDV)",
            min_value=10000,
            value=50000
        )

        ncb_percent = st.number_input(
            "NCB Percentage",
            min_value=0,
            max_value=50,
            value=0
        )

        claim_history_count = st.number_input(
            "Claim History Count",
            min_value=0,
            value=0
        )

        policy_type_list = sorted(df['policy_type'].dropna().unique())
        policy_type = st.selectbox("policy type", options=policy_type_list)

        usage_type_list = sorted(df['usage_type'].dropna().unique())
        usage_type = st.selectbox("Usage type", options=usage_type_list)

        num_addons = st.number_input(
            "Number of Add-ons",
            min_value=0,
            max_value=4,
            value=0
        )

        input_df = pd.DataFrame({
            'customer_age': [customer_age],
            'city': [city],
            'city_tier': [city_tier],
            'city_risk_score': [city_risk_score],
            'vehicle_make': [vehicle_make],
            'vehicle_model': [vehicle_model],
            'variant': [variant],
            'segment': [segment],
            'fuel_type': [fuel_type],
            'vehicle_age_years': [vehicle_age_years],
            'engine_cc': [engine_cc],
            'idv': [idv],
            'ncb_percent': [ncb_percent],
            'claim_history_count': [claim_history_count],
            'policy_type': [policy_type],
            'usage_type': [usage_type],
            'num_addons': [num_addons]
        })

        premium_bike = model.predict(input_df)[0]

        # st.success(
        #     f"Estimated Annual Premium: ₹{premium:,.2f}"
        # )

        def explain_premium():
            customer_details = input_df.iloc[0].to_dict()
            premium_amount = premium_bike
            prompt = f"""
            Customer Details:{customer_details} 
            premium amount:{premium_amount}  
            'You are an ACKO Insurance advisor.\n'
            'Write a 2-3 sentence explanation for the customer. '
            'Mention the key factors that drove the price. '
            'Use bold for the premium amount.'
            """
            return gemini.generate_content(prompt).text.strip()
        
        
        # Predict Button
        if st.button("Get Quote"):
            answer = explain_premium()
            st.write(answer)

        if st.button("Logout"):
            logout()

    if vehicle_type == "Car":

        # Load trained pipeline
        model_car = joblib.load(BASE_DIR / "train_model"/ "car_insurance_pipeline.pkl")

        st.subheader("Enter Vehicle Details")

        # Customer Details
        customer_age_car = st.number_input(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=30
        )

        city_list = sorted(df_car['city'].dropna().unique())
        city_car = st.selectbox(
        "City",
        options=city_list
        )

        city_tier_car = st.selectbox(
            "City Tier",
            [1,2,3]
        )

        # Leave blank if using custom city risk imputer
        city_risk_score_car = st.number_input(
            "City Risk Score",
            min_value=0.0,
            max_value=1.5,
            value=None,
            placeholder="Leave blank if unknown"
        )

        vehicle_make_list = sorted(df_car['vehicle_make'].dropna().unique())
        vehicle_make_car = st.selectbox("Vehicle make", options=vehicle_make_list)

        vehicle_model_list = sorted(df_car['vehicle_model'].dropna().unique())
        vehicle_model_car = st.selectbox("Model", options=vehicle_model_list)

        variant_list = sorted(df_car['variant'].dropna().unique())
        variant_car = st.selectbox("Variant", options=variant_list)


        segment_list = sorted(df_car['segment'].dropna().unique())
        segment_car = st.selectbox("segment", options=segment_list)

        fuel_type_list = sorted(df_car['fuel_type'].dropna().unique())
        fuel_type_car = st.selectbox("fuel type", options=fuel_type_list)

        vehicle_age_years_car = st.number_input(
            "Vehicle Age (Years)",
            min_value=0,
            max_value=50,
            value=1
        )

        engine_cc_car = st.number_input(
            "Engine CC",
            min_value=50,
            max_value=4500,
            value=125
        )

        idv_car = st.number_input(
            "Insured Declared Value (IDV)",
            min_value=10000,
            value=50000
        )

        ncb_percent_car = st.number_input(
            "NCB Percentage",
            min_value=0,
            max_value=50,
            value=0
        )

        claim_history_count_car = st.number_input(
            "Claim History Count",
            min_value=0,
            value=0
        )

        policy_type_list = sorted(df_car['policy_type'].dropna().unique())
        policy_type_car = st.selectbox("policy type", options=policy_type_list)

        previous_insurer_list = sorted(df_car['previous_insurer'].dropna().unique())
        previous_insurer_car = st.selectbox("previous insurer", options=previous_insurer_list)

        num_addons_car = st.number_input(
            "Number of Add-ons",
            min_value=0,
            max_value=4,
            value=0
        )

        input_df_car = pd.DataFrame({
            'customer_age': [customer_age_car],
            'city': [city_car],
            'city_tier': [city_tier_car],
            'city_risk_score': [city_risk_score_car],
            'vehicle_make': [vehicle_make_car],
            'vehicle_model': [vehicle_model_car],
            'variant': [variant_car],
            'segment': [segment_car],
            'fuel_type': [fuel_type_car],
            'vehicle_age_years': [vehicle_age_years_car],
            'engine_cc': [engine_cc_car],
            'idv': [idv_car],
            'ncb_percent': [ncb_percent_car],
            'claim_history_count': [claim_history_count_car],
            'policy_type': [policy_type_car],
            'previous_insurer': [previous_insurer_car],
            'num_addons': [num_addons_car]
        })

        premium_car = model_car.predict(input_df_car)[0]

        # st.success(
        #     f"Estimated Annual Premium: ₹{premium:,.2f}"
        # )

        def explain_premium_car():
            customer_details = input_df_car.iloc[0].to_dict()
            premium_amount = premium_car
            prompt = f"""
            Customer Details:{customer_details} 
            premium amount:{premium_amount}  
            'You are an ACKO Insurance advisor.\n'
            'Write a 2-3 sentence explanation for the customer. '
            'Mention the key factors that drove the price. '
            'Use bold for the premium amount.'
            """
            return gemini.generate_content(prompt).text.strip()
        
        
        # Predict Button
        if st.button("Get Quote"):
            answer_car = explain_premium_car()
            st.write(answer_car)

        if st.button("Logout"):
            logout()

def page_management():
    st.title("Management Dashboard")
    user = st.session_state.user
    st.success(f"Welcome, {user.get('full_name') or 'Management'}!")

    st.write("✅ This is your management area")

    # Example: show all customers (optional)
    if st.checkbox("Show customers list"):
        conn = get_conn()
        cur = conn.cursor(dictionary=True)
        cur.execute(f"SELECT id, full_name, email, created_at FROM {TABLE_NAME} WHERE role='customer' ORDER BY id DESC")
        rows = cur.fetchall()
        cur.close()
        conn.close()
        st.dataframe(rows, use_container_width=True)

    if st.button("Logout"):
        logout()


# =========================
# MAIN
# =========================
def main():
    st.set_page_config(page_title="Acko Insurance", layout="centered")

    # Init session state
    if "page" not in st.session_state:
        st.session_state.page = "login"
    if "authed" not in st.session_state:
        st.session_state.authed = False
    if "role" not in st.session_state:
        st.session_state.role = None
    if "user" not in st.session_state:
        st.session_state.user = None

    # Init DB table
    try:
        init_db()
    except Exception as e:
        st.error("Database connection failed. Check DB_CONFIG and make sure MySQL is running.")
        st.exception(e)
        return

    # Route guard
    if st.session_state.page in ("customer", "management") and not st.session_state.authed:
        go_to("login")

    # Page router
    if st.session_state.page == "login":
        page_login()
    elif st.session_state.page == "customer":
        page_customer()
    elif st.session_state.page == "management":
        page_management()
    else:
        go_to("login")


if __name__ == "__main__":
    main()