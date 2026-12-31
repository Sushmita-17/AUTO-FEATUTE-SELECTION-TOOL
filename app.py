import streamlit as st
import pandas as pd
from helpers import *
from feature_engineering import feature_engineering_panel


def apply_app_theme():
    st.set_page_config(
        page_title="Auto Feature Lab",
        page_icon=":sparkles:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        :root {
            --primary: #7c3aed;
            --primary-soft: #ede9fe;
            --navy: #172033;
            --slate: #64748b;
            --surface: rgba(255, 255, 255, 0.92);
        }

        .stApp {
            background:
                radial-gradient(circle at top right, rgba(124, 58, 237, 0.12), transparent 28rem),
                linear-gradient(145deg, #f8fafc 0%, #eef2ff 100%);
            color: var(--navy);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #17142f 0%, #24204a 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        [data-testid="stSidebar"] * {
            color: #f8fafc;
        }

        [data-testid="stSidebar"] [data-baseweb="radio"] div {
            background: transparent;
        }

        .hero {
            padding: 1.8rem 2rem;
            margin-bottom: 1.35rem;
            border: 1px solid rgba(124,58,237,0.12);
            border-radius: 22px;
            background: linear-gradient(135deg, rgba(255,255,255,0.98), rgba(245,243,255,0.92));
            box-shadow: 0 18px 45px rgba(76, 29, 149, 0.09);
        }

        .hero h1 {
            margin: 0;
            color: #1e1b4b;
            font-size: 2.15rem;
            line-height: 1.15;
            letter-spacing: -0.035em;
        }

        .hero p {
            margin: 0.55rem 0 0;
            color: #64748b;
            font-size: 1rem;
        }

        [data-testid="stFileUploader"] {
            border: 1px dashed rgba(124,58,237,0.45);
            border-radius: 16px;
            background: rgba(255,255,255,0.72);
            padding: 0.65rem;
        }

        [data-testid="stFileUploaderDropzone"] {
            border: 0;
        }

        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid #e8eaf2;
            border-radius: 14px;
            overflow: hidden;
            box-shadow: 0 8px 25px rgba(30,41,59,0.05);
        }

        div[data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: rgba(255,255,255,0.72);
            padding: 0.35rem;
            border-radius: 14px;
            border: 1px solid #ececf4;
        }

        button[data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
        }

        button[kind="primary"], .stButton > button {
            border: 0;
            border-radius: 10px;
            background: linear-gradient(135deg, #7c3aed, #4f46e5);
            color: white;
            font-weight: 700;
            padding: 0.55rem 1.1rem;
            box-shadow: 0 8px 18px rgba(79,70,229,0.18);
        }

        .stDownloadButton > button {
            border: 1px solid #ddd6fe;
            border-radius: 10px;
            background: #ffffff;
            color: #5b21b6;
            font-weight: 700;
        }

        [data-testid="stAlert"] {
            border-radius: 12px;
            border: 1px solid rgba(124,58,237,0.10);
        }

        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid #ececf4;
            border-radius: 16px;
            padding: 1rem;
            box-shadow: 0 8px 24px rgba(30,41,59,0.05);
        }

        h2, h3 {
            color: #312e81;
        }

        hr {
            border-color: #e5e7eb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    apply_app_theme()

    st.markdown(
        """
        <section class="hero">
            <h1>Auto Feature Lab</h1>
            <p>Engineering, extraction, construction, transformation, and selection in one intelligent workspace.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV dataset",
        type="csv",
        help="Upload a comma-separated dataset to begin feature engineering.",
    )


    if uploaded_file is not None:
        if st.session_state.get("uploaded_file_name") != uploaded_file.name:
            st.session_state["uploaded_file_name"] = uploaded_file.name
            try:
                uploaded_file.seek(0)
                st.session_state["df"] = pd.read_csv(uploaded_file)
            except pd.errors.EmptyDataError:
                st.error("The uploaded CSV is empty. Please upload a CSV containing column headers.")
                st.session_state.pop("df", None)
                return
            except (pd.errors.ParserError, UnicodeDecodeError) as error:
                st.error(f"The uploaded file could not be parsed as a CSV: {error}")
                st.session_state.pop("df", None)
                return

            for key in (
                "X",
                "Y",
                "selected_features",
                "feature_selection_method",
                "columns",
            ):
                st.session_state.pop(key, None)

        analyse_csv_file(uploaded_file)
        df = st.session_state.get('df')


        if df is not None:
            metric_columns = st.columns(4)
            metric_columns[0].metric("Rows", f"{df.shape[0]:,}")
            metric_columns[1].metric("Columns", f"{df.shape[1]:,}")
            metric_columns[2].metric(
                "Missing Values",
                f"{int(df.isna().sum().sum()):,}",
            )
            metric_columns[3].metric(
                "Duplicate Rows",
                f"{int(df.duplicated().sum()):,}",
            )

            feature_engineering_panel()

            if st.button("Transform Object Columns"):
                df_new ,label_encoders =  transform_object_columns(df)
                st.session_state['df'] = df_new 
                st.success(f"Object columns transformed successfully using Label Encoding.")
                st.write(df)

            select_target_column(df)

            feature_selection_options()

            if st.session_state.get('feature_selection_method') == "Correlation Coefficient":
                correlation_coefficient_selection()

            if st.session_state.get('feature_selection_method') == "Chi-Square Test":
                chi_square_selection()

            if st.session_state.get('feature_selection_method') == "ANOVA":
                anova_selection()

            if st.session_state.get('feature_selection_method') == "Mutual Information":
                mutual_information_selection()

            if st.session_state.get('feature_selection_method') == "Variance Threshold":
                variance_threshold_selection()



if __name__ == "__main__":
    main()