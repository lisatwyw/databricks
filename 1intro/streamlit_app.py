
import os
import pandas as pd
import streamlit as st
from databricks import sql

st.set_page_config(page_title="Databricks Python Concepts", layout="wide")
st.title("Databricks + Python Architecture Demo")
st.caption("Hosted on Posit Connect Cloud • Powered by Databricks SQL Warehouse")

# ---------------------------------------------------------
# CONCEPT 1: Connection Pooling & Serverless SQL Execution
# ---------------------------------------------------------
@st.cache_resource
def get_connection():
    """Creates a cached connection to a Databricks SQL Warehouse."""
    return sql.connect(
        server_hostname=os.getenv("DATABRICKS_HOST"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_TOKEN"),
    )

@st.cache_data(ttl=600)
def run_query(query: str, params: dict = None) -> pd.DataFrame:
    """Executes SQL via Arrow for fast Pandas conversion."""
    conn = get_connection()
    with conn.cursor() as cursor:
        cursor.execute(query, parameters=params)
        # fetchall_arrow() transfers columnar data at high speed
        return cursor.fetchall_arrow().to_pandas()

# Verify credentials exist in Posit Connect Cloud environment
if not all([os.getenv("DATABRICKS_HOST"), os.getenv("DATABRICKS_HTTP_PATH"), os.getenv("DATABRICKS_TOKEN")]):
    st.error("Missing Databricks environment variables. Configure DATABRICKS_HOST, DATABRICKS_HTTP_PATH, and DATABRICKS_TOKEN in Posit Connect Cloud.")
    st.stop()

# Create tabs for each key Databricks concept
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Unity Catalog Explorer",
    "2. Parameterized Queries",
    "3. Delta Lake & Time Travel",
    "4. Pushdown Aggregation"
])

# ---------------------------------------------------------
# CONCEPT 2: Unity Catalog (3-Level Namespace)
# ---------------------------------------------------------
with tab1:
    st.subheader("Unity Catalog: Catalog.Schema.Table Governance")
    st.markdown("Databricks organizes all data assets using a three-level namespace (`catalog.schema.table`) with centralized lineage and access control.")
    
    col1, col2 = st.columns(2)
    with col1:
        catalogs_df = run_query("SHOW CATALOGS")
        selected_catalog = st.selectbox("Select Catalog", catalogs_df["catalog"].tolist(), index=0)
    with col2:
        schemas_df = run_query(f"SHOW SCHEMAS IN `{selected_catalog}`")
        selected_schema = st.selectbox("Select Schema", schemas_df["databaseName"].tolist(), index=0)

    tables_df = run_query(f"SHOW TABLES IN `{selected_catalog}`.`{selected_schema}`")
    st.dataframe(tables_df, use_container_width=True)

# ---------------------------------------------------------
# CONCEPT 3: Safe Parameterized Queries
# ---------------------------------------------------------
with tab2:
    st.subheader("Parameterized SQL Execution")
    st.markdown("Passing parameters via the connector prevents SQL injection and leverages Databricks query plan caching.")
    
    min_fare = st.slider("Minimum Fare Amount ($)", min_value=5, max_value=100, value=25)
    row_limit = st.number_input("Max Rows", min_value=5, max_value=500, value=20)

    query = """
        SELECT 
            tpep_pickup_datetime AS pickup_time,
            trip_distance,
            fare_amount,
            pickup_zip,
            dropoff_zip
        FROM samples.nyctaxi.trips
        WHERE fare_amount >= :min_fare
        LIMIT :row_limit
    """
    trips_df = run_query(query, params={"min_fare": min_fare, "row_limit": row_limit})
    st.dataframe(trips_df, use_container_width=True)

# ---------------------------------------------------------
# CONCEPT 4: Delta Lake Metadata & Architecture
# ---------------------------------------------------------
with tab3:
    st.subheader("Delta Lake Table Metadata (DESCRIBE DETAIL)")
    st.markdown("Every Databricks table uses **Delta Lake** under the hood, providing ACID transactions, schema enforcement, and versioned Parquet files.")
    
    detail_df = run_query("DESCRIBE DETAIL samples.nyctaxi.trips")
    st.json(detail_df.iloc[0].to_dict())

# ---------------------------------------------------------
# CONCEPT 5: Compute Pushdown (Lakehouse vs. App Memory)
# ---------------------------------------------------------
with tab4:
    st.subheader("Compute Pushdown Aggregation")
    st.markdown("Instead of pulling millions of raw rows into Streamlit memory, aggregate inside Databricks and return only the summary.")
    
    agg_query = """
        SELECT 
            pickup_zip,
            COUNT(*) AS total_trips,
            ROUND(AVG(fare_amount), 2) AS avg_fare,
            ROUND(AVG(trip_distance), 2) AS avg_distance
        FROM samples.nyctaxi.trips
        GROUP BY pickup_zip
        ORDER BY total_trips DESC
        LIMIT 10
    """
    summary_df = run_query(agg_query)
    st.bar_chart(summary_df.set_index("pickup_zip")["total_trips"])
    st.dataframe(summary_df, use_container_width=True)
