import os
import pandas as pd
import plotly.express as px
import streamlit as st
from databricks import sql

st.set_page_config(page_title="Databricks Scale Demo", layout="wide")
st.title("Large-Scale Lakehouse Analytics on Posit Connect Cloud")

@st.cache_resource
def get_db_connection():
    host = os.environ["DATABRICKS_HOST"].replace("https://", "").rstrip("/")
    return sql.connect(
        server_hostname=host,
        http_path=os.environ["DATABRICKS_HTTP_PATH"],
        access_token=os.environ["DATABRICKS_TOKEN"],
    )

@st.cache_data(ttl=600)
def query_aggregated_trips(min_distance: float) -> pd.DataFrame:
    conn = get_db_connection()
    query = """
        SELECT 
            pickup_zip,
            COUNT(*) AS total_trips,
            ROUND(AVG(fare_amount), 2) AS avg_fare
        FROM samples.nyctaxi.trips
        WHERE trip_distance >= :min_dist
          AND pickup_zip IS NOT NULL
        GROUP BY pickup_zip
        ORDER BY total_trips DESC
        LIMIT 25
    """
    with conn.cursor() as cursor:
        cursor.execute(query, parameters={"min_dist": min_distance})
        return cursor.fetchall_arrow().to_pandas()

with st.sidebar:
    min_dist = st.slider("Minimum Trip Distance (miles)", 0.5, 20.0, 2.0, 0.5)

with st.spinner("Querying Unity Catalog..."):
    df = query_aggregated_trips(min_dist)

fig = px.bar(df, x="pickup_zip", y="total_trips", color="avg_fare")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(df, use_container_width=True)
