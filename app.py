import streamlit as st
import pandas as pd
from helpers import *
from feature_engineering import feature_engineering_panel


def apply_app_theme():
    st.set_page_config(
        page_title="Auto Feature Lab",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        :root { --ink:#172033; --muted:#667085; --line:#e4e7ec; --brand:#2357d8; }
        html, body, [class*="css"] { font-family: "Segoe UI", Arial, sans-serif; }
        .stApp {
            background:#fafafa;
            color:var(--ink);
        }
        .block-container {
            max-width:1450px;
            padding:0.75rem 2rem 3rem 2rem;
        }
        [data-testid="stSidebar"] {
            background:#ffffff;
            border-right:1px solid #e5e7eb;
        }
        [data-testid="stSidebar"] * { color:#344054; }
        [data-testid="stSidebar"] hr { border-color:#eaecf0; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#98a2b3; }

        .topbar {
            height:44px;
            display:flex;
            align-items:center;
            justify-content:space-between;
            margin:-0.25rem -2rem 0.75rem -2rem;
            padding:0 2rem;
            background:#ffffff;
            border-bottom:1px solid #e4e7ec;
        }
        .topbar-title { font-size:0.98rem; font-weight:700; color:#1d2939; }
        .topbar-context { font-size:0.78rem; color:#667085; }
        .workspace-heading {
            display:flex;
            align-items:flex-end;
            justify-content:space-between;
            margin:0.15rem 0 0.65rem;
        }
        .workspace-heading h1 {
            margin:0;
            font-size:1.28rem;
            line-height:1.2;
            letter-spacing:-0.02em;
            color:#1d2939;
        }
        .workspace-heading p { margin:0.28rem 0 0; color:#667085; font-size:0.82rem; }

        [data-testid="stFileUploader"] {
            border:1px solid #dfe3ea;
            border-radius:8px;
            background:#ffffff;
            padding:0.25rem;
        }
        [data-testid="stFileUploader"] section { background:transparent; }
        [data-testid="stFileUploaderDropzone"] { border:0; }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border:1px solid #e2e5ea;
            border-radius:8px;
            overflow:hidden;
        }
        div[data-baseweb="tab-list"] {
            gap:0;
            background:#ffffff;
            border:1px solid #e1e4ea;
            border-radius:8px;
            padding:0.12rem;
        }
        button[data-baseweb="tab"] {
            border-radius:6px;
            padding:0.44rem 0.68rem;
            font-size:0.80rem;
        }
        button[kind="primary"], .stButton > button {
            border:1px solid #1f4fad;
            border-radius:6px;
            background:#2357d8;
            color:#fff;
            font-weight:600;
            padding:0.48rem 0.95rem;
        }
        .stButton > button:hover { background:#1d4cbf; border-color:#1d4cbf; color:#fff; }
        .stDownloadButton > button {
            border:1px solid #d6dae2;
            border-radius:6px;
            background:#fff;
            color:#344054;
            font-weight:600;
        }
        [data-testid="stAlert"] { border-radius:7px; }
        [data-testid="stMetric"] {
            background:#fff;
            border:1px solid #e2e5ea;
            border-radius:8px;
            padding:0.55rem 0.75rem;
        }
        [data-testid="stMetricLabel"] {
            color:#667085;
            font-size:0.72rem;
            font-weight:700;
            text-transform:uppercase;
            letter-spacing:0.04em;
        }
        [data-testid="stMetricValue"] {
            color:#1d2939;
            font-size:1.32rem;
        }
        h2, h3 { color:#344054; }
        hr { border-color:#e4e7ec; }
        .section-card {
            background:#fff;
            border:1px solid #e2e5ea;
            border-radius:8px;
            padding:0.65rem 0.8rem;
            margin:0.10rem 0 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    apply_app_theme()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.25rem 0 1rem;">
                <div style="font-size:1rem;font-weight:700;letter-spacing:-0.01em;">Feature Lab</div>
                <div style="color:#98a2b3;font-size:0.72rem;margin-top:0.18rem;">Data preparation</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Workflow")
        st.markdown(
            """
            <div style="font-size:0.78rem;line-height:2.1;color:#d0d5dd;">
                <div>01 &nbsp; Upload dataset</div>
                <div>02 &nbsp; Inspect and clean</div>
                <div>03 &nbsp; Engineer features</div>
                <div>04 &nbsp; Select and export</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        if "df" in st.session_state:
            df_status = st.session_state["df"]
            st.caption("CURRENT DATASET")
            st.markdown(
                f"**{st.session_state.get('uploaded_file_name', 'Loaded CSV')}**  \n"
                f"{df_status.shape[0]:,} rows · {df_status.shape[1]:,} columns"
            )
        else:
            st.caption("CURRENT DATASET")
            st.markdown("Waiting for upload")

    st.markdown(
        """
        <header class="topbar">
            <div class="topbar-title">Feature Engineering</div>
            <div class="topbar-context">Workspace / Dataset</div>
        </header>
        <div class="workspace-heading">
            <div>
                <h1>Dataset workspace</h1>
                <p>Prepare, evaluate, and export machine-learning features.</p>
            </div>
        </div>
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