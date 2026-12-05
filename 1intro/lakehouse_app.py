import os
import pandas as pd
import plotly.express as px
import streamlit as st
from databricks.connect import DatabricksSession
from pyspark.sql import functions as F

st.set_page_config(page_title="Databricks Serverless Demo", layout="wide")
st.title("Large-Scale Lakehouse Analytics on Posit Connect Cloud")

# 1. Connect directly to Databricks Serverless Compute (no HTTP path needed)
@st.cache_resource
def get_spark_session():
    host = os.environ["DATABRICKS_HOST"].strip().rstrip("/")
    if not host.startswith("https://"):
        host = f"https://{host}"

    return DatabricksSession.builder.remote(
        host=host,
        token=os.environ["DATABRICKS_TOKEN"].strip(),
        serverless=True,
    ).getOrCreate()

# 2. Push down aggregation to Databricks Serverless & cache the small result
@st.cache_data(ttl=600)
def query_aggregated_trips(min_distance: float) -> pd.DataFrame:
    spark = get_spark_session()
    df_spark = (
        spark.read.table("samples.nyctaxi.trips")
        .filter((F.col("trip_distance") >= min_distance) & F.col("pickup_zip").isNotNull())
        .groupBy("pickup_zip")
        .agg(
            F.count("*").alias("total_trips"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
            F.round(F.avg("trip_distance"), 2).alias("avg_distance"),
        )
        .orderBy(F.desc("total_trips"))
        .limit(25)
    )
    return df_spark.toPandas()

# 3. Interactive UI Controls
with st.sidebar:
    st.header("Query Filters")
    min_dist = st.slider("Minimum Trip Distance (miles)", 0.5, 20.0, 2.0, 0.5)
    st.caption("Powered by Databricks Serverless Compute + Databricks Connect.")

# 4. Fetch & Display Data
with st.spinner("Running query on Databricks Serverless..."):
    df = query_aggregated_trips(min_dist)

col1, col2, col3 = st.columns(3)
col1.metric("Top Zip Codes Analyzed", len(df))
col2.metric("Total Filtered Trips", f"{df['total_trips'].sum():,}")
col3.metric("Mean Fare (Top 25 Zips)", f"${df['avg_fare'].mean():.2f}")

fig = px.bar(
    df,
    x="pickup_zip",
    y="total_trips",
    color="avg_fare",
    title=f"Top 25 Pickup Zip Codes (Trips >= {min_dist} miles)",
    labels={"pickup_zip": "Pickup ZIP", "total_trips": "Trip Count", "avg_fare": "Avg Fare ($)"},
)
st.plotly_chart(fig, use_container_width=True)
st.dataframe(df, use_container_width=True)
