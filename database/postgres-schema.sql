CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE enterprise_documents (
    id BIGSERIAL PRIMARY KEY,
    document_title VARCHAR(255) NOT NULL,
    text_content TEXT NOT NULL,
    
    -- Native PostgreSQL Full-Text Search vector:
    -- Automatically parsed, stop-words stripped, and stemmed with Porter stemmer
    search_vector tsvector
        GENERATED ALWAYS AS (to_tsvector('english', text_content)) STORED,
    
    -- Dense semantic embedding vector (1024 dims for bge-large / 768 for nomic)
    embedding VECTOR(1024)
);

-- Index 1: Optimized for Vector Search (Dense Conceptual Closeness)
CREATE INDEX IF NOT EXISTS idx_doc_vectors 
ON enterprise_documents USING hnsw (embedding vector_cosine_ops);

-- Index 2: Generalized Inverted Index (GIN) for high-speed keyword lookups
CREATE INDEX idx_doc_fts 
ON enterprise_documents USING GIN (search_vector);