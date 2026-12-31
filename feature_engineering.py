import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.preprocessing import (
    MinMaxScaler,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)


def _get_working_df():
    return st.session_state.get("df")


def _set_working_df(df):
    st.session_state["df"] = df


def _safe_numeric_df(df):
    return df.select_dtypes(include="number").fillna(df.select_dtypes(include="number").median())


def feature_engineering_panel():
    df = _get_working_df()
    if df is None:
        return

    

        st.markdown(
        """
        <div class="section-card">
            <div style="font-size:0.72rem;font-weight:700;color:#667085;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:0.18rem;">Feature workspace</div>
            <div style="font-size:1.08rem;font-weight:700;color:#344054;">
                Engineer, extract, transform, and select
            </div>
            <div style="font-size:0.86rem;color:#747b8e;margin-top:0.22rem;">
                Choose a stage below to modify or expand the active dataset.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_clean, tab_construct, tab_extract, tab_transform, tab_select = st.tabs(
        [
            "Data Cleaning",
            "Feature Construction",
            "Feature Extraction",
            "Feature Transformation",
            "Feature Selection",
        ]
    )

    with tab_clean:
        if st.button("Remove duplicate rows", key="fe_remove_duplicates"):
            before = len(df)
            df = df.drop_duplicates()
            _set_working_df(df)
            st.success(f"Removed {before - len(df)} duplicate rows.")

        missing_columns = df.columns[df.isna().sum() > 0].tolist()
        if missing_columns:
            column = st.selectbox(
                "Missing-value column", missing_columns, key="fe_missing_column"
            )
            strategy = st.selectbox(
                "Fill strategy",
                ["Mean", "Median", "Mode", "Constant", "Drop Rows"],
                key="fe_missing_strategy",
            )
            constant = st.text_input("Constant value", key="fe_missing_constant")

            if st.button("Apply missing-value action", key="fe_apply_missing"):
                if strategy == "Drop Rows":
                    df = df.dropna(subset=[column])
                elif strategy == "Mean" and pd.api.types.is_numeric_dtype(df[column]):
                    df[column] = df[column].fillna(df[column].mean())
                elif strategy == "Median" and pd.api.types.is_numeric_dtype(df[column]):
                    df[column] = df[column].fillna(df[column].median())
                elif strategy == "Mode":
                    mode = df[column].mode()
                    df[column] = df[column].fillna(mode.iloc[0])
                elif strategy == "Constant" and constant:
                    df[column] = df[column].fillna(constant)
                else:
                    st.warning("This strategy is not valid for the selected column.")
                    df = None

                if df is not None:
                    _set_working_df(df)
                    st.success(f"Applied {strategy} to '{column}'.")
        else:
            st.info("No missing values found.")

    with tab_construct:
        st.write("Create new features from existing columns.")
        numeric_columns = df.select_dtypes(include="number").columns.tolist()

        if len(numeric_columns) >= 2:
            first_column = st.selectbox(
                "First numeric column", numeric_columns, key="fe_construct_first"
            )
            remaining_columns = [
                column for column in numeric_columns if column != first_column
            ]
            second_column = st.selectbox(
                "Second numeric column", remaining_columns, key="fe_construct_second"
            )
            operation = st.selectbox(
                "Construction operation",
                ["Add", "Subtract", "Multiply", "Divide", "Ratio Difference"],
                key="fe_construct_operation",
            )

            if st.button("Construct numeric feature", key="fe_construct_numeric"):
                transformed = df.copy()
                if operation == "Add":
                    values = transformed[first_column].add(transformed[second_column])
                    suffix = "sum"
                elif operation == "Subtract":
                    values = transformed[first_column].sub(transformed[second_column])
                    suffix = "difference"
                elif operation == "Multiply":
                    values = transformed[first_column].mul(transformed[second_column])
                    suffix = "product"
                elif operation in ("Divide", "Ratio Difference"):
                    denominator = transformed[second_column].replace(0, np.nan)
                    values = transformed[first_column].div(denominator)
                    suffix = "ratio"
                feature_name = f"{first_column}_{suffix}_{second_column}"
                transformed[feature_name] = values
                _set_working_df(transformed)
                st.success(f"Created '{feature_name}'.")

        if len(numeric_columns) >= 1:
            polynomial_columns = st.multiselect(
                "Columns for polynomial features",
                numeric_columns,
                key="fe_polynomial_columns",
            )
            polynomial_degree = st.slider(
                "Polynomial degree", 2, 4, 2, key="fe_polynomial_degree"
            )
            if st.button("Create polynomial features", key="fe_construct_polynomial"):
                if polynomial_columns:
                    transformed = df.copy()
                    source = transformed[polynomial_columns].fillna(
                        transformed[polynomial_columns].median()
                    )
                    polynomial = PolynomialFeatures(
                        degree=polynomial_degree,
                        include_bias=False,
                    )
                    values = polynomial.fit_transform(source)
                    names = [
                        name.replace(" ", "_")
                        for name in polynomial.get_feature_names_out(polynomial_columns)
                    ]
                    existing = set(transformed.columns)
                    for name, values_column in zip(names, values.T):
                        if name not in existing:
                            transformed[name] = values_column
                    _set_working_df(transformed)
                    st.success(
                        f"Created polynomial features up to degree {polynomial_degree}."
                    )
                else:
                    st.warning("Select at least one numeric column.")

        date_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        date_column = st.selectbox(
            "Potential datetime column",
            [""] + date_columns,
            key="fe_datetime_column",
        )
        if date_column and st.button("Extract date components", key="fe_extract_date"):
            parsed = pd.to_datetime(df[date_column], errors="coerce")
            if parsed.notna().sum() == 0:
                st.warning("No valid dates were found in the selected column.")
            else:
                transformed = df.copy()
                transformed[f"{date_column}_year"] = parsed.dt.year
                transformed[f"{date_column}_month"] = parsed.dt.month
                transformed[f"{date_column}_day"] = parsed.dt.day
                transformed[f"{date_column}_weekday"] = parsed.dt.weekday
                transformed[f"{date_column}_quarter"] = parsed.dt.quarter
                _set_working_df(transformed)
                st.success(f"Extracted date components from '{date_column}'.")

        text_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        text_column = st.selectbox(
            "Text column for length features",
            [""] + text_columns,
            key="fe_text_column",
        )
        if text_column and st.button("Construct text features", key="fe_construct_text"):
            transformed = df.copy()
            text = transformed[text_column].astype("string").fillna("")
            transformed[f"{text_column}_char_count"] = text.str.len()
            transformed[f"{text_column}_word_count"] = text.str.split().str.len()
            transformed[f"{text_column}_uppercase_count"] = text.apply(
                lambda value: sum(character.isupper() for character in value)
            )
            _set_working_df(transformed)
            st.success(f"Constructed text features from '{text_column}'.")

    with tab_extract:
        st.write("Extract compact representations or latent features.")
        numeric_columns = df.select_dtypes(include="number").columns.tolist()

        if len(numeric_columns) >= 2:
            pca_columns = st.multiselect(
                "Numeric columns for PCA",
                numeric_columns,
                key="fe_pca_columns",
                default=numeric_columns,
            )
            pca_components = st.slider(
                "PCA components",
                1,
                max(1, len(pca_columns)),
                min(2, max(1, len(pca_columns))),
                key="fe_pca_components",
            )
            if st.button("Extract PCA features", key="fe_extract_pca"):
                if pca_columns:
                    source = df[pca_columns].fillna(df[pca_columns].median())
                    if len(source) > 1:
                        n_components = min(pca_components, len(source), len(pca_columns))
                        pca = PCA(n_components=n_components)
                        extracted = pca.fit_transform(source)
                        transformed = df.copy()
                        for index in range(n_components):
                            transformed[f"PCA_{index + 1}"] = extracted[:, index]
                        _set_working_df(transformed)
                        st.success(
                            f"Extracted {n_components} PCA component(s). "
                            f"Explained variance: {pca.explained_variance_ratio_.sum():.2%}"
                        )
                    else:
                        st.warning("PCA needs at least two rows.")
                else:
                    st.warning("Select at least one numeric column.")

            cluster_columns = st.multiselect(
                "Numeric columns for cluster extraction",
                numeric_columns,
                key="fe_cluster_columns",
                default=numeric_columns,
            )
            cluster_count = st.slider(
                "Number of clusters", 2, 10, 3, key="fe_cluster_count"
            )
            if st.button("Extract cluster feature", key="fe_extract_cluster"):
                if len(cluster_columns) >= 1 and len(df) >= cluster_count:
                    source = df[cluster_columns].fillna(df[cluster_columns].median())
                    scaled = StandardScaler().fit_transform(source)
                    clusters = KMeans(
                        n_clusters=cluster_count,
                        random_state=42,
                        n_init=10,
                    ).fit_predict(scaled)
                    transformed = df.copy()
                    transformed["cluster_id"] = clusters
                    _set_working_df(transformed)
                    st.success(
                        f"Created 'cluster_id' with {cluster_count} clusters."
                    )
                else:
                    st.warning(
                        "Select a column and ensure the dataset has enough rows."
                    )
        else:
            st.info("PCA and clustering require at least two numeric columns.")

    with tab_transform:
        categorical_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        if categorical_columns:
            encoding_column = st.selectbox(
                "Categorical column", categorical_columns, key="fe_encoding_column"
            )
            encoding = st.radio(
                "Encoding method",
                ["One-Hot Encode", "Label Encode"],
                horizontal=True,
                key="fe_encoding_method",
            )
            if st.button("Apply encoding", key="fe_apply_encoding"):
                if encoding == "One-Hot Encode":
                    transformed = pd.get_dummies(
                        df,
                        columns=[encoding_column],
                        prefix=encoding_column,
                        dtype=int,
                    )
                else:
                    transformed = df.copy()
                    transformed[encoding_column] = pd.factorize(
                        transformed[encoding_column].astype("string").fillna("<missing>"),
                        sort=True,
                    )[0]
                _set_working_df(transformed)
                st.success(f"Applied {encoding} to '{encoding_column}'.")

        numeric_columns = df.select_dtypes(include="number").columns.tolist()
        if numeric_columns:
            scale_columns = st.multiselect(
                "Columns to scale", numeric_columns, key="fe_scale_columns"
            )
            scaler_name = st.selectbox(
                "Scaler", ["Standard", "Min-Max", "Robust"], key="fe_scaler_name"
            )
            if st.button("Apply scaling", key="fe_apply_scaling"):
                if scale_columns:
                    scalers = {
                        "Standard": StandardScaler(),
                        "Min-Max": MinMaxScaler(),
                        "Robust": RobustScaler(),
                    }
                    transformed = df.copy()
                    source = transformed[scale_columns].fillna(
                        transformed[scale_columns].median()
                    )
                    transformed[scale_columns] = scalers[scaler_name].fit_transform(
                        source
                    )
                    _set_working_df(transformed)
                    st.success(
                        f"Applied {scaler_name} scaling to {len(scale_columns)} column(s)."
                    )
                else:
                    st.warning("Select at least one numeric column.")

            log_columns = st.multiselect(
                "Columns for log1p transform", numeric_columns, key="fe_log_columns"
            )
            if st.button("Apply log1p", key="fe_apply_log"):
                if log_columns:
                    transformed = df.copy()
                    valid_count = 0
                    for column in log_columns:
                        source = transformed[column].fillna(
                            transformed[column].median()
                        )
                        if source.min() >= 0:
                            transformed[column] = np.log1p(source)
                            valid_count += 1
                        else:
                            st.warning(
                                f"Skipped '{column}' because log1p requires non-negative values."
                            )
                    _set_working_df(transformed)
                    st.success(
                        f"Applied log1p to {valid_count} valid selected column(s)."
                    )
                else:
                    st.warning("Select at least one numeric column.")

            bin_column = st.selectbox(
                "Column to discretize", [""] + numeric_columns, key="fe_bin_column"
            )
            bin_count = st.slider("Number of bins", 2, 20, 5, key="fe_bin_count")
            if bin_column and st.button("Create binned feature", key="fe_apply_bin"):
                transformed = df.copy()
                transformed[f"{bin_column}_binned"] = pd.cut(
                    transformed[bin_column],
                    bins=bin_count,
                    labels=False,
                    duplicates="drop",
                )
                _set_working_df(transformed)
                st.success(f"Created '{bin_column}_binned'.")

            outlier_column = st.selectbox(
                "Column for IQR outlier handling",
                [""] + numeric_columns,
                key="fe_outlier_column",
            )
            outlier_action = st.radio(
                "Action",
                ["Cap", "Remove Rows"],
                horizontal=True,
                key="fe_outlier_action",
            )
            if outlier_column and st.button(
                "Apply IQR outlier action", key="fe_apply_outlier"
            ):
                source = df[outlier_column].dropna()
                q1 = source.quantile(0.25)
                q3 = source.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                if outlier_action == "Cap":
                    transformed = df.copy()
                    transformed[outlier_column] = transformed[outlier_column].clip(
                        lower, upper
                    )
                    _set_working_df(transformed)
                    st.success(f"Capped outliers in '{outlier_column}'.")
                else:
                    transformed = df[
                        df[outlier_column].isna()
                        | df[outlier_column].between(lower, upper)
                    ]
                    removed = len(df) - len(transformed)
                    _set_working_df(transformed)
                    st.success(f"Removed {removed} outlier row(s).")
        else:
            st.info("No numeric columns are available.")

    with tab_select:
        st.write("Select and remove features using automated statistical methods.")
        target_column = st.selectbox(
            "Target column",
            [""] + df.columns.tolist(),
            key="fe_selection_target",
        )
        X = df.drop(columns=[target_column]) if target_column else df
        Y = df[target_column] if target_column else None
        numeric_X = X.select_dtypes(include="number")

        if numeric_X.shape[1] == 0:
            st.warning("Feature selection needs at least one numeric feature.")
        else:
            selection_method = st.selectbox(
                "Selection method",
                [
                    "Variance Threshold",
                    "Correlation with Target",
                    "Mutual Information",
                    "ANOVA F-test",
                    "Chi-Square",
                    "Drop Highly Correlated Features",
                ],
                key="fe_selection_method",
            )

            if selection_method == "Variance Threshold":
                threshold = st.slider(
                    "Variance threshold", 0.0, 1.0, 0.0, key="fe_variance_threshold"
                )
                if st.button("Apply feature selection", key="fe_apply_selection"):
                    selector = VarianceThreshold(threshold=threshold)
                    selector.fit(_safe_numeric_df(numeric_X))
                    selected = numeric_X.columns[selector.get_support()].tolist()
                    st.session_state["selected_features"] = selected
                    st.success(
                        f"Selected {len(selected)} feature(s) with variance above {threshold}."
                    )
                    st.write(selected)

            elif selection_method == "Drop Highly Correlated Features":
                correlation_threshold = st.slider(
                    "Absolute correlation threshold",
                    0.5,
                    1.0,
                    0.85,
                    key="fe_correlation_threshold",
                )
                if st.button("Apply feature selection", key="fe_apply_selection"):
                    correlation = _safe_numeric_df(numeric_X).corr().abs()
                    upper = correlation.where(
                        np.triu(np.ones(correlation.shape), k=1).astype(bool)
                    )
                    selected = [
                        column
                        for column in upper.columns
                        if not any(upper[column] > correlation_threshold)
                    ]
                    st.session_state["selected_features"] = selected
                    st.success(
                        f"Kept {len(selected)} feature(s) below the correlation threshold."
                    )
                    st.write(selected)

            else:
                if Y is None:
                    st.info("Select a target column to run supervised feature selection.")
                else:
                    k = st.slider(
                        "Number of top features",
                        1,
                        numeric_X.shape[1],
                        min(10, numeric_X.shape[1]),
                        key="fe_selection_k",
                    )
                    if st.button("Apply feature selection", key="fe_apply_selection"):
                        source = _safe_numeric_df(numeric_X)
                        try:
                            if selection_method == "Correlation with Target":
                                correlation = source.apply(
                                    lambda column: abs(column.corr(Y))
                                ).fillna(0)
                                selected = (
                                    correlation.sort_values(ascending=False)
                                    .head(k)
                                    .index.tolist()
                                )
                            else:
                                if selection_method == "Mutual Information":
                                    score_function = mutual_info_classif
                                elif selection_method == "ANOVA F-test":
                                    score_function = f_classif
                                else:
                                    source = source.clip(lower=0)
                                    score_function = chi2

                                selector = SelectKBest(
                                    score_func=score_function, k=k
                                )
                                selector.fit(source, Y)
                                selected = numeric_X.columns[
                                    selector.get_support()
                                ].tolist()

                            st.session_state["selected_features"] = selected
                            st.success(
                                f"Selected {len(selected)} feature(s) using {selection_method}."
                            )
                            st.write(selected)
                        except (TypeError, ValueError) as error:
                            st.error(f"Feature selection could not be applied: {error}")

        if "selected_features" in st.session_state:
            selected = st.session_state["selected_features"]
            if target_column and Y is not None:
                export_df = pd.concat([df[selected], Y], axis=1)
            else:
                export_df = df[selected]
            st.download_button(
                "Download Selected Features",
                export_df.to_csv(index=False).encode("utf-8"),
                file_name="selected_features.csv",
                mime="text/csv",
                key="fe_download_selected",
            )

    st.divider()
    st.write("### Engineered Dataset")
    current_df = _get_working_df()
    st.dataframe(current_df, width="stretch")
    st.download_button(
        "Download Engineered CSV",
        current_df.to_csv(index=False).encode("utf-8"),
        file_name="engineered_features.csv",
        mime="text/csv",
        key="fe_download",
    )
