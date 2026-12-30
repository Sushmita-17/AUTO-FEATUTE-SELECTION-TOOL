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

            if st.button_("Remove Selected Columns"):

                if selected_columns:
                    df.drop(columns=selected_columns)

                    st.session_state['df'] = df

                    st.session_state['columns_removed'] = True
                    
                    st.success(f"columns removed:{','.join(selected_columns)}")
                    st.write("# dataframe after removing columns")
                    st.write(df)