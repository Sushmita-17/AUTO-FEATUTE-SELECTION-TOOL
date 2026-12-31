import pandas as pd
import streamlit as st
from helpers import *


def main():
    st.title("AUTO FEATURE SELECTION TOOL")

    #  File Uploader
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")


    if uploaded_file is not None:
        
        analyse_csv_file(uploaded_file)
        df = st.session_state.get('df')


        if df is not None:
            if st.button("Transform Object Columns"):
                df,label_encoders =  transform_object_columns(df)
                st.session_state['df'] = df
                st.success(f"Object columns transformed successfully using Label Encoding.")
                st.write(df)

if __name__ == "__main__":
    main()