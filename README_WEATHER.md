# Weather README

This is my submission for homework 2. Here is the required information:

- Which data source you chose and why.
I chose the weather forescast API because it had more text I could use for the embeddings.
- Your schema decisions (columns, chunking parameters, embedding model/dimensions). I created the following tables (with their corresponding schema)
 
    - weather_news_documents 
    ```
    id TEXT PRIMARY KEY,
    location VARCHAR(120) NOT NULL,
    source_type VARCHAR(50)NOT NULL,
    headline VARCHAR(200),
    narrative_text TEXT,
    effective_at TIMESTAMPTZ,
    payload JSONB NOT NULL,
    synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
    ```
    INDEX
    ```
    CREATE INDEX IF NOT EXISTS idx_weather_news_documents_city
    ON weather_news_documents (location);
    ```
ON weather_news_documents (location);
    - weather_news_embeddings 
```
    id TEXT PRIMARY KEY,
    location VARCHAR(120) NOT NULL,
    headline TEXT NOT NULL,
    effective_at TIMESTAMPTZ,
    embedding VECTOR({{EMBEDDING_DIM}}) NOT NULL,
    model_name TEXT NOT NULL,
    embedded_at TIMESTAMPTZ NOT NULL DEFAULT now()
```
INDEX
```
    CREATE INDEX IF NOT EXISTS idx_weather_news_embeddings_embedding
    ON weather_news_embeddings
    USING hnsw (embedding vector_cosine_ops)
```

- How to run the sync → embed → search pipeline end-to-end.

Step 1: Create the required tables and indexes: 
Tables
weather_news_documents
weather_news_embeddings

Source: 

databricks-lakebase-app-day-2/sql/01_setup_news_table.sql

Step 2: Run 

notebooks/ingest_weather_news_embeddings.py

Step 3: App

Search query: 
Example:What's the weather forecast for New York?

Response Examples:
Slight Chance Showers And Thunderstorms then Chance Showers And Thunderstorms
New York • 8/11/2026

Chance Showers And Thunderstorms
Chicago • 8/13/2026
Similarity score: 0.9835

- Any known limitations or things you'd improve given more time.
If I had more time, I’d add more text for the embeddings to have more information and so get more relevante results.


