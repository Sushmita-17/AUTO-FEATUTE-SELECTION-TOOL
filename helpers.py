import pandas as pd
import streamlit as st


def analyse_csv_file(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df = st.session_state.get('df', df)
        st.write(df)


        if 'columns' not in st.session_state:
            st.write(f"**Columns**  {list(df.columns)}")
            selected_columns = st.multiselect("Select columns  to remove", options=df.columns)

            if st.button("Remove Selected Columns"):

                if selected_columns:
                    df.drop(columns=selected_columns)

                    st.session_state['df'] = df

                    st.session_state['columns_removed'] = True

                    st.success(f"columns removed:{','.join(selected_columns)}")
                    st.write("# dataframe after removing columns")
                    st.write(df)



        missing_values = df.isnull().sum()
        has_missing_values = missing_values.sum() > 0

        duplicate_count = df.duplicated().sum()
        has_duplicates = duplicate_count > 0

        if has_missing_values or has_duplicates:
            st.warning("Theare are missing values or duplicates with the uploaded csv.")


            if has_missing_values:
                st.write("### Missing Values:")
                st.write(missing_values[missing_values > 0])


                # options for handling missing values
                for column  in missing_values[missing_values > 0].index:
                    st.write(f"### Colum: {column}")



                    # Option to remove missing values
                    if st.button(f"Remove rows with missing values from {column}"):
                        
                        df.dropna(subset=[column], inplace=True)
                        st.session_state['df'] = df
                        st.success(f"Rows with missing values in  '{column}' have been removed Successfully.")
                        st.write("# Dataframe after removing rows with missing values")
                        st.write(df)