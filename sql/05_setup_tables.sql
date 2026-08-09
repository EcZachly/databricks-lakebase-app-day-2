-- Setup script for ticker_news_documents table
-- Run this manually in your Lakebase Postgres database before running the notebook
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
--Step 0: Create the locations table
CREATE TABLE IF NOT EXISTS locations (
            latitude NUMERIC,
            longitude NUMERIC,
            city varchar(120),
            state varchar(120),
            gridId varchar(10),
            gridX INTEGER,
            gridY INTEGER,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (latitude, longitude)
);
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
-- Step 1: Create the news documents table
-- Create the news documents table
CREATE TABLE IF NOT EXISTS weather_news_documents (
    id TEXT PRIMARY KEY,
    location VARCHAR(120) NOT NULL,
    source_type VARCHAR(50)NOT NULL,
    headline VARCHAR(200),
    narrative_text TEXT,
    effective_at TIMESTAMPTZ,
    payload JSONB NOT NULL,
    synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Create index for ticker lookups
CREATE INDEX IF NOT EXISTS idx_weather_news_documents_city
ON weather_news_documents (location);

-- Verify the table was created
SELECT 
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE table_name = 'weather_news_documents'
ORDER BY ordinal_position;
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
-- Step 2: Create the chunk embeddings table
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS weather_news_embeddings (
    id TEXT PRIMARY KEY,
    location VARCHAR(120) NOT NULL,
    headline TEXT NOT NULL,
    effective_at TIMESTAMPTZ,
    embedding VECTOR({{EMBEDDING_DIM}}) NOT NULL,
    model_name TEXT NOT NULL,
    embedded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_weather_news_embeddings_embedding
ON weather_news_embeddings
USING hnsw (embedding vector_cosine_ops);

-- Verify the table was created
SELECT 
    table_name,
    column_name,
    data_type,
    udt_name
FROM information_schema.columns
WHERE table_name = 'weather_news_embeddings'
ORDER BY ordinal_position;
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
-- %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
-- Step 3: Create the chunk embeddings table

CREATE TABLE IF NOT EXISTS weather_news_chunk_embeddings (
    id TEXT PRIMARY KEY,
    article_id TEXT NOT NULL,
    location TEXT NOT NULL,
    chunk_index INT NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding VECTOR({{EMBEDDING_DIM}}) NOT NULL,
    model_name TEXT NOT NULL,
    embedded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Create HNSW index for fast cosine similarity search
CREATE INDEX IF NOT EXISTS idx_ticker_news_chunk_embeddings_embedding
ON ticker_news_chunk_embeddings
USING hnsw (embedding vector_cosine_ops);

-- Verify the table was created
SELECT 
    table_name,
    column_name,
    data_type,
    udt_name
FROM information_schema.columns
WHERE table_name = 'ticker_news_chunk_embeddings'
ORDER BY ordinal_position;