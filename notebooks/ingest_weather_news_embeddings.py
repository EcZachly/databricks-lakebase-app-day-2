# Databricks notebook source
# MAGIC %md
# MAGIC

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC # Ingest Weather News -> Vector Embeddings (Lakebase)
# MAGIC
# MAGIC This notebook is part of the **Context Engineering on Databricks** course.
# MAGIC
# MAGIC It:
# MAGIC 1. Reads the `locations` table in Lakebase to find out which cities
# MAGIC    are currently being tracked.
# MAGIC 2. Fetches recent news for those cities directly from the National Weather Service
# MAGIC    `https://api.weather.gov` endpoint (see `weather_client.py`)
# MAGIC 3. Computes a sentence embedding for each article (title + description)
# MAGIC    using Spark, distributed across the cluster via a pandas UDF, and
# MAGIC    writes them into a `weather_news_embeddings` table using the
# MAGIC    `pgvector` Postgres extension so downstream RAG / context-engineering
# MAGIC    exercises can run similarity search directly in Postgres.
# MAGIC 4. Fetches the full article body for each `article_url` (via
# MAGIC    `trafilatura`, which strips nav/ads/boilerplate from the raw HTML),
# MAGIC    splits it into overlapping text chunks, embeds each chunk, and writes
# MAGIC    them into a `weather_news_chunk_embeddings` table - so RAG exercises can
# MAGIC    retrieve fine-grained passages from article bodies, not just
# MAGIC    title/description.
# MAGIC
# MAGIC It re-uses the SAME Lakebase secret (scope `database`, key `lakebase-url`)
# MAGIC that `lakebase.py` uses in the Flask app, so no extra secrets need to be
# MAGIC created for this notebook.

# COMMAND ----------

# DBTITLE 1,Install all required packages
# MAGIC %pip uninstall -y psycopg2 psycopg2-binary
# MAGIC %pip install -q 'databricks-sdk>=0.118.0' sentence-transformers trafilatura requests pandas

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Config
# MAGIC
# MAGIC Widgets let you override the source/destination table names and the
# MAGIC embedding model without editing the notebook - useful when running this
# MAGIC as a scheduled Databricks Job.

# COMMAND ----------

dbutils.widgets.text("locations_table_name", "locations", "Source table (cities,latitude, longitude)")
dbutils.widgets.text("news_table_name", "weather_news_documents", "Destination table (raw news)")
dbutils.widgets.text("embeddings_table_name", "weather_news_embeddings", "Destination table (vectors)")
dbutils.widgets.text("chunk_embeddings_table_name", "weather_news_chunk_embeddings", "Destination table (chunk vectors)")
dbutils.widgets.text("embedding_model", "sentence-transformers/all-MiniLM-L6-v2", "Embedding model")
dbutils.widgets.text("weather_api_base_url", "https://api.weather.gov", "API base URL")
dbutils.widgets.text("max_requests_per_minute", "5", "API rate limit (requests per minute)")
dbutils.widgets.text("chunk_size", "800", "Article content chunk size (chars)")
dbutils.widgets.text("chunk_overlap", "100", "Article content chunk overlap (chars)")

LOCATIONS_TABLE_NAME = dbutils.widgets.get("locations_table_name")
NEWS_TABLE_NAME = dbutils.widgets.get("news_table_name")
EMBEDDINGS_TABLE_NAME = dbutils.widgets.get("embeddings_table_name")
CHUNK_EMBEDDINGS_TABLE_NAME = dbutils.widgets.get("chunk_embeddings_table_name")
EMBEDDING_MODEL_NAME = dbutils.widgets.get("embedding_model")
WEATHER_API_BASE_URL = dbutils.widgets.get("weather_api_base_url")
MAX_REQUESTS_PER_MINUTE = int(dbutils.widgets.get("max_requests_per_minute"))
CHUNK_SIZE = int(dbutils.widgets.get("chunk_size"))
CHUNK_OVERLAP = int(dbutils.widgets.get("chunk_overlap"))

# Different sentence-transformers models emit different vector sizes, and the
# pgvector column type (VECTOR(N)) must match exactly. Rather than hardcoding
# one dimension, switch on the model name so swapping EMBEDDING_MODEL_NAME via
# the widget above automatically resizes the destination table's vector column.
match EMBEDDING_MODEL_NAME:
    case "sentence-transformers/all-MiniLM-L6-v2":
        EMBEDDING_DIM = 384
    case "sentence-transformers/all-MiniLM-L12-v2":
        EMBEDDING_DIM = 384
    case "sentence-transformers/all-mpnet-base-v2":
        EMBEDDING_DIM = 768
    case "sentence-transformers/paraphrase-multilingual-mpnet-base-v2":
        EMBEDDING_DIM = 768
    case "BAAI/bge-small-en-v1.5":
        EMBEDDING_DIM = 384
    case "BAAI/bge-base-en-v1.5":
        EMBEDDING_DIM = 768
    case "BAAI/bge-large-en-v1.5":
        EMBEDDING_DIM = 1024
    case "text-embedding-3-small":
        EMBEDDING_DIM = 1536
    case "text-embedding-3-large":
        EMBEDDING_DIM = 3072
    case _:
        raise ValueError(
            f"Unknown embedding model {EMBEDDING_MODEL_NAME!r} - add its output "
            "dimension to the match/case block above before running this notebook."
        )

print(f"Using model {EMBEDDING_MODEL_NAME!r} -> {EMBEDDING_DIM}-dim vectors")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resolve the Lakebase connection URL
# MAGIC
# MAGIC Same secret, same decoding scheme as `lakebase.py`: a single base64-encoded
# MAGIC Postgres URL (`postgresql://role:password@host:5432/db?sslmode=require`)
# MAGIC stored in a Databricks secret scope. We parse it into the pieces psycopg3
# MAGIC needs for connection (host/port/dbname/user/password).

# COMMAND ----------

# DBTITLE 1,Parse Lakebase Connection Info
import base64
from urllib.parse import urlparse

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()


def get_lakebase_url() -> str:
    secret = w.secrets.get_secret(scope="database", key="lakebase-url")
    return base64.b64decode(secret.value).decode("utf-8")


lakebase_url = get_lakebase_url()
parsed = urlparse(lakebase_url)

# Extract connection details directly from the secret URL
db_host = parsed.hostname
db_port = parsed.port or 5432
db_name = parsed.path.lstrip('/')
db_user = parsed.username
db_password = parsed.password

print(f"Connection details:")
print(f"  Host: {db_host}:{db_port}")
print(f"  Database: {db_name}")
print(f"  User: {db_user}")
print(f"  Using raw credentials from secret (no OAuth)")

# COMMAND ----------

# DBTITLE 1,Test Psycopg2 connection
import psycopg2

print(f"Testing connection to {db_host}:{db_port}/{db_name}")
print(f"Using OAuth token authentication as user: {db_user}\n")

# Test psycopg3 connection with OAuth token
try:
    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        dbname=db_name,
        user=db_user,
        password=db_password,
        sslmode='require',
        connect_timeout=10
    )
    cursor = conn.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM {LOCATIONS_TABLE_NAME}")
    count = cursor.fetchone()[0]
    print(f"✅ Connection successful! Found {count} rows in {LOCATIONS_TABLE_NAME}")
    
    cursor.execute(f"SELECT * FROM {LOCATIONS_TABLE_NAME} LIMIT 5")
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    print(f"\nColumns: {colnames}")
    for row in rows:
        print(row)
    
    cursor.close()
    conn.close()
    print("\n✅ psycopg3 with OAuth authentication working correctly!")
except Exception as e:
    import traceback
    print(f"❌ Connection failed: {e}")
    print(f"\nFull traceback:")
    traceback.print_exc()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Database Setup Instructions
# MAGIC
# MAGIC Before running this notebook, you must manually create the required tables
# MAGIC in your Lakebase Postgres database:
# MAGIC
# MAGIC 1. Run `sql/05_setup_table.sql` to create `weather_news_documents`, `weather_news_embeddings` and `weather_news_embeddings`
# MAGIC
# MAGIC
# MAGIC This notebook uses psycopg2 with OAuth token authentication for all database operations.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fetch news from National Weather Service 
# MAGIC

# COMMAND ----------

# DBTITLE 1,Fetch news and sync using Lakebase SDK
import base64 as _b64
import json as _json
import time
from datetime import datetime

import psycopg2
import requests
import uuid




def get_locations() -> list[dict]:
    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        dbname=db_name,
        user=db_user,
        password=db_password,
        sslmode='require'
    )
    try:
        cursor = conn.cursor()
        cursor.execute(f"SELECT DISTINCT city, gridId, gridX, gridY FROM {LOCATIONS_TABLE_NAME} WHERE city IS NOT NULL")
        cities = cursor.fetchall()
        columns = [col[0] for col in cursor.description]
        list_of_dicts = [dict(zip(columns, row)) for row in cities]
        return list_of_dicts
    finally:
        cursor.close()
        conn.close()


def fetch_forecast_for_city(session: requests.Session, gridId:str, gridX: int, gridY: int) -> list[dict]:
    """Single GET /gridpoints/{wfo}/{x},{y}/forecast """
    resp = session.get(
        f"{WEATHER_API_BASE_URL}/gridpoints/{gridId}/{gridX},{gridY}/forecast",
        timeout=30,
    )
    return resp.json().get("properties", {}).get("periods", [])


def sync_news_to_lakebase(city: str, articles: list[dict]) -> int:
    """Convert Weather API response and insert via Lakebase SDK executeLakebasePostgresSql tool.
    Uses ON CONFLICT DO NOTHING for automatic deduplication."""
    if not articles:
        return 0
    
    rows = []
    for article in articles:
        unique_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{city}-{article.get('number')}"))
        rows.append({
            "id": unique_id,
            "location": city,
            "source_type":"forecast",
            "headline": article.get("shortForecast"),
            "narrative_text": article.get("detailedForecast"),
            "effective_at": article.get("endTime"),            
            "payload": _json.dumps(article),
        })

    # We'll collect these rows and write them via the assistant's executeLakebasePostgresSql tool
    # Store in a global so the next cell can access them
    return rows


print("NOTE: Before running this cell, ensure you've run sql/01_setup_table.sql")
print("      to create the ticker_news_documents table in your Lakebase database.\n")

cities = get_locations()
print(f"Found {len(cities)} distinct cities: {cities}")






# COMMAND ----------

_weather_session = requests.Session()
all_news_rows = []
for city in cities:
    try:
        articles = fetch_forecast_for_city(_weather_session, city['gridid'], city['gridx'], city['gridy'])
        batch_rows = sync_news_to_lakebase(city["city"], articles)
        if batch_rows:
            all_news_rows.extend(batch_rows)
    except Exception as exc:
        print(f"Error fetching forecast for {city['city']}: {exc}")
        continue  

print(f"\nCollected {len(all_news_rows)} news articles to insert via Lakebase SDK.")
print(f"Run the next cell to insert them using executeLakebasePostgresSql tool.")

# COMMAND ----------

# DBTITLE 1,Insert collected news articles using psycopg2

import psycopg2

# Build connection using psycopg2
conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    dbname=db_name,
    user=db_user,
    password=db_password,
    sslmode='require'
)

try:
    cursor = conn.cursor()
    
    # Prepare data tuples for batch insert
    insert_data = [
        (
            row['id'],
            row['location'],
            row['source_type'],
            row['headline'],
            row['narrative_text'],
            row['effective_at'],
            row['payload']
        )
        for row in all_news_rows
    ]
    
    # Batch insert with ON CONFLICT DO NOTHING for deduplication
    insert_sql = f"""
        INSERT INTO {NEWS_TABLE_NAME} (
            id, location, source_type, headline, narrative_text, effective_at, payload,synced_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s,CURRENT_TIMESTAMP)
        ON CONFLICT (id) DO NOTHING
    """
    
    # executemany in psycopg3 is much faster than individual INSERTs
    cursor.executemany(insert_sql, insert_data)
    
    conn.commit()
    inserted_count = cursor.rowcount
    print(f"✅ Successfully inserted {inserted_count} new news articles")
    print(f"   (Duplicates were skipped via ON CONFLICT DO NOTHING)")
finally:
    cursor.close()
    conn.close()
print(f"\nReady to compute embeddings! Run the cells below to continue.")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Load raw news documents
# MAGIC
# MAGIC Reads the whole `weather_news_documents` table (just synced from National Weather Service
# MAGIC above) using psycopg3 into a pandas DataFrame for embedding computation.

# COMMAND ----------

import pandas as pd
import psycopg2

# Load news documents using psycopg2
conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    dbname=db_name,
    user=db_user,
    password=db_password,
    sslmode='require'
)

try:
    # Query with embedding_text computed
    query = f"""
        SELECT 
            id,
            location,
            headline,
            narrative_text,
            effective_at,
            TRIM(CONCAT(COALESCE(headline, ''), '. ', COALESCE(narrative_text, ''))) AS embedding_text
        FROM {NEWS_TABLE_NAME}
        WHERE TRIM(CONCAT(COALESCE(headline, ''), '. ', COALESCE(narrative_text, ''))) IS NOT NULL
          AND TRIM(CONCAT(COALESCE(headline, ''), '. ', COALESCE(narrative_text, ''))) != ''
    """
    
    news_df = pd.read_sql_query(query, conn)
    print(f"Loaded {len(news_df)} news documents from {NEWS_TABLE_NAME}")
    display(news_df.head(5))
finally:
    conn.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Compute embeddings
# MAGIC
# MAGIC Loads the sentence-transformers model once and applies it in batches
# MAGIC to the news documents.

# COMMAND ----------

# DBTITLE 1,Compute embeddings (distributed pandas UDF)
import os
import pandas as pd
from sentence_transformers import SentenceTransformer

# Set up HuggingFace cache
os.environ["HF_HOME"] = "/tmp/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/.cache/huggingface"
os.environ["HF_HUB_CACHE"] = "/tmp/.cache/huggingface"

print(f"Loading embedding model {EMBEDDING_MODEL_NAME}...")
model = SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder="/tmp/.cache/huggingface")

# Compute embeddings in batches for memory efficiency
print("Computing embeddings...")
batch_size = 32
all_embeddings = []

for i in range(0, len(news_df), batch_size):
    batch = news_df.iloc[i:i+batch_size]
    vectors = model.encode(batch["embedding_text"].tolist(), show_progress_bar=False)
    all_embeddings.extend(vectors.tolist())
    if (i + batch_size) % 128 == 0:
        print(f"  Processed {min(i + batch_size, len(news_df))}/{len(news_df)} documents")

# Create embeddings DataFrame
embeddings_df = pd.DataFrame({
    "id": news_df["id"],
    "location": news_df["location"],
    "headline": news_df["headline"],
    "effective_at": news_df["effective_at"].astype(str),
    "embedding": all_embeddings,
})

print(f"Computed {len(embeddings_df)} embeddings using {EMBEDDING_MODEL_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ensure the pgvector destination table exists
# MAGIC
# MAGIC The `pgvector` extension must be enabled and the destination table
# MAGIC created with the correct vector dimension before inserting embeddings.

# COMMAND ----------

# Before running the cells below, ensure you've manually run:
#   sql/02_setup_embeddings_table.sql
# Replace {{EMBEDDING_DIM}} in that file with the value below:
print(f"Required EMBEDDING_DIM for SQL setup: {EMBEDDING_DIM}")
print(f"Table name: {EMBEDDINGS_TABLE_NAME}")
print("\nRun sql/02_setup_embeddings_table.sql in your Lakebase database before continuing.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upsert embeddings into Lakebase
# MAGIC
# MAGIC Written in batches via psycopg2's `executemany` for throughput.
# MAGIC Each embedding is cast to Postgres' `vector` type via `::vector`.

# COMMAND ----------

# DBTITLE 1,Insert embeddings using psycopg2
import psycopg2
from psycopg2.extras import execute_values
from datetime import datetime

# Add model_name and embedded_at columns
embeddings_df['model_name'] = EMBEDDING_MODEL_NAME
embeddings_df['embedded_at'] = datetime.now()

embeddings_rows = embeddings_df.to_dict('records')

if len(embeddings_rows) > 0:
    print(f"Inserting {len(embeddings_rows)} embeddings into {EMBEDDINGS_TABLE_NAME}...")
    
    # Build connection from parsed URL
    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        dbname=db_name,
        user=db_user,
        password=db_password,
        sslmode='require'
    )
    
    try:
        cursor = conn.cursor()
        
        # Prepare data tuples for batch insert
        # Format embedding as PostgreSQL array literal: '{val1,val2,...}'
        insert_data = [
            (
                row['id'],
                row['location'],
                row['headline'],
                str(row['effective_at']) if row['effective_at'] else None,
               '{' + ','.join(str(float(x)) for x in row['embedding']) + '}',
                row['model_name'],
                row['embedded_at']
            )
            for row in embeddings_rows
        ]
        
        # Batch insert with ON CONFLICT DO NOTHING for deduplication
        insert_sql = f"""
            INSERT INTO {EMBEDDINGS_TABLE_NAME} (
                id, location, headline, effective_at, embedding, model_name, embedded_at
            ) VALUES %s
            ON CONFLICT (id) DO NOTHING
        """
        
        # execute_values is much faster than individual INSERTs
        template = "(%s, %s, %s, %s, %s::double precision[], %s, %s)"
        execute_values(cursor, insert_sql, insert_data, template=template, page_size=100)
        
        conn.commit()
        inserted_count = cursor.rowcount
        print(f"✅ Successfully inserted {inserted_count} new embeddings")
        print(f"   (Duplicates were skipped via ON CONFLICT DO NOTHING)")
        print("\nIMPORTANT: Run this SQL in your Lakebase database to cast arrays to vectors:")
        print(f"  UPDATE {EMBEDDINGS_TABLE_NAME} SET embedding = embedding::vector WHERE embedding IS NOT NULL;")
        
    finally:
        cursor.close()
        conn.close()
else:
    print("No embeddings to write.")