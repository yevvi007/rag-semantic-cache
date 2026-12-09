package com.enterprise.ragcache;

import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;
import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class PostgresDocStore implements AutoCloseable {
    private final HikariDataSource dataSource;

    private static final double DEFAULT_VECTOR_DISTANCE_CUTOFF = 0.45;
    private static final double DEFAULT_FTS_RANK_CUTOFF = 0.05;
    private static final int DEFAULT_RRF_CANDIDATE_LIMIT = 20;
    private static final int DEFAULT_FINAL_CONTEXT_LIMIT = 5;

    private static final Logger logger =
        LoggerFactory.getLogger(PostgresDocStore.class);

    private final double vectorDistanceCutoff;
    private final double ftsRankCutoff;
    private final int rrfCandidateLimit;
    private final int finalContextLimit;
    public record KnowledgeBlock(String title, String content) {}

    public PostgresDocStore() {
        logger.info("Instantiating internal Hikari connection pool...");
        HikariConfig hikariConfig = new HikariConfig();
        hikariConfig.setJdbcUrl(
            SystemConfig.getString(
                "POSTGRES_URL",
                "jdbc:postgresql://localhost:5432/knowledge_base"));
        hikariConfig.setUsername(
            SystemConfig.getString("POSTGRES_USER", "postgres"));
        hikariConfig.setPassword(
            SystemConfig.getString("POSTGRES_PASSWORD", "password"));
        
        // Optimizations
        hikariConfig.setMaximumPoolSize(10);
        hikariConfig.setMinimumIdle(2);
        hikariConfig.addDataSourceProperty("cachePrepStmts", "true");
        hikariConfig.addDataSourceProperty("prepStmtCacheSize", "250");
        hikariConfig.addDataSourceProperty("prepStmtCacheSqlLimit", "2048");

        this.dataSource = new HikariDataSource(hikariConfig);

        this.vectorDistanceCutoff = SystemConfig.getDouble(
            "RAG_VECTOR_DISTANCE_CUTOFF", DEFAULT_VECTOR_DISTANCE_CUTOFF);
        this.ftsRankCutoff = SystemConfig.getDouble("RAG_FTS_RANK_CUTOFF",
            DEFAULT_FTS_RANK_CUTOFF);
        this.rrfCandidateLimit = SystemConfig.getInt("RAG_RRF_CANDIDATE_LIMIT",
            DEFAULT_RRF_CANDIDATE_LIMIT);
        this.finalContextLimit = SystemConfig.getInt("RAG_FINAL_CONTEXT_LIMIT",
            DEFAULT_FINAL_CONTEXT_LIMIT);
    }

    public List<KnowledgeBlock> queryPostgresVectorStore(float[] vector,
        String rawUserPrompt) {
        List<KnowledgeBlock> contexts = new ArrayList<>();

        // Fetches Top 5 documents using Reciprocal Rank Fusion (RRF).
        // Blends top-20 semantic vector matches with top-20 exact keyword
        // matches.

        String rrfQuery = """
            WITH vector_matches AS (
                -- 1. Rank chunks by vector cosine proximity
                SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> ?::vector) \
                    as rank
                FROM enterprise_documents
                WHERE (embedding <=> ?::vector) <= ?
                ORDER BY embedding <=> ?::vector
                LIMIT ?
            ),
            fts_matches AS (
                -- 2. Rank chunks by native PostgreSQL Full-Text Search (ts_rank)
                SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank(search_vector, plainto_tsquery('english', ?)) DESC) as rank
                FROM enterprise_documents
                WHERE search_vector @@ plainto_tsquery('english', ?)
                AND ts_rank(search_vector, plainto_tsquery('english', ?)) >= ?
                LIMIT ?
            )
            -- 3. Merge ranks using Reciprocal Rank Fusion (k=60)
            SELECT 
                d.document_title,
                d.text_content,
                (COALESCE(1.0 / (60 + v.rank), 0.0) + \
                    COALESCE(1.0 / (60 + f.rank), 0.0)) AS rrf_score
            FROM vector_matches v
            FULL OUTER JOIN fts_matches f ON v.id = f.id
            JOIN enterprise_documents d ON d.id = COALESCE(v.id, f.id)
            ORDER BY rrf_score DESC
            LIMIT ?;
            """;

        try (Connection conn = dataSource.getConnection();
            PreparedStatement stmt = conn.prepareStatement(rrfQuery)) {
            
            String vectorParam = Arrays.toString(Utils.alignVector(vector));
            // --- Bind Vector CTE Parameters ---
            stmt.setString(1, vectorParam);
            stmt.setString(2, vectorParam);
            stmt.setDouble(3, vectorDistanceCutoff);
            stmt.setString(4, vectorParam);
            stmt.setInt(5, rrfCandidateLimit);
            
            // --- Bind Lexical Full-Text Search CTE Parameters ---
            stmt.setString(6, rawUserPrompt);
            stmt.setString(7, rawUserPrompt);
            stmt.setString(8, rawUserPrompt);
            stmt.setDouble(9, ftsRankCutoff);
            stmt.setInt(10, rrfCandidateLimit);
            
            // --- Bind Final Outer Combinator Limit ---
            stmt.setInt(11, finalContextLimit);            
            
            try (ResultSet rs = stmt.executeQuery()) {
                while (rs.next()) {
                    contexts.add(new KnowledgeBlock(
                        rs.getString("document_title"),
                        rs.getString("text_content")
                    ));
                }
            }
        } catch (Exception ex) {
            System.err.println("Database lookup failed : " + ex.getMessage());
            logger.error("[DATABASE ERROR] Postgres lookup failed : ", ex);
        }

        return contexts;
    }

    public void insertDocumentChunk(String title, String content,
        float[] embedding) {
        final String sql = """
            INSERT INTO enterprise_documents (document_title, text_content, \
            embedding) VALUES (?, ?, ?::vector);""";
        
        // Use the active database connection pool handle managed by your class
        try (java.sql.Connection conn = this.dataSource.getConnection();
            java.sql.PreparedStatement stmt = conn.prepareStatement(sql)) {
            stmt.setString(1, title);
            stmt.setString(2, content);
            stmt.setObject(3, Arrays.toString(Utils.alignVector(embedding)));
            stmt.executeUpdate();
        } catch(SQLException ex) {
            throw new DocumentStorageException(
                "Failed to insert document chunk for title: " + title, ex);
        }
    }

    @Override
    public void close() {
        if (dataSource != null) {
            logger.info("Disposing active Hikari connection pool...");
            dataSource.close();
        }
    }

    public static class DocumentStorageException extends RuntimeException {
    
        public DocumentStorageException(String message) {
            super(message);
        }

        public DocumentStorageException(String message, Throwable cause) {
            super(message, cause);
        }
    }
}
