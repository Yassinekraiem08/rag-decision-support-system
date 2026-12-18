"""Optional pgvector checks. Use a disposable DB in RAG_TEST_DATABASE_URL."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

with patch.dict(os.environ, DATABASE_URL="postgresql://localhost:1/unused"):
    from app.core.database import Base
    from app.models.document import Document
    from app.services import pgvector_store as store

TEST_URL = os.getenv("RAG_TEST_DATABASE_URL")
AXIS = [1.0, 0.0] + [0.0] * 1534
OTHER = [0.0, 1.0] + [0.0] * 1534


@unittest.skipUnless(TEST_URL, "Set RAG_TEST_DATABASE_URL to exercise PostgreSQL")
class PostgresTests(unittest.TestCase):
    def setUp(self):
        # Map even unqualified ORM tables to our own isolated schema.
        schema = "rag_test_" + uuid4().hex
        engine = create_engine(TEST_URL, execution_options={"schema_translate_map": {None: schema}})
        self.addCleanup(engine.dispose)
        with engine.begin() as db:
            db.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            db.execute(CreateSchema(schema))

        def drop_schema():
            with engine.begin() as db:
                db.execute(DropSchema(schema, cascade=True))

        self.addCleanup(drop_schema)
        Base.metadata.create_all(engine)
        self.enterContext(patch.object(store, "SessionLocal", sessionmaker(bind=engine)))
        self.embed = self.enterContext(
            patch.object(store, "generate_embeddings", return_value=[AXIS])
        )
        self.query = self.enterContext(patch.object(store, "generate_embedding", return_value=AXIS))

    def search(self):
        return store.search_chunks_in_db("robot", domain_filter="technical", min_cosine=0.43)

    def test_literary_match_cannot_unlock_weak_technical_documents(self):
        store.store_document_chunks("pg12.txt", ["robot"], domain="literary")
        self.embed.return_value = [OTHER]
        store.store_document_chunks("a.pdf", ["robot " * 100])
        self.assertEqual(self.search(), [])
        self.query.assert_called_once()
        self.assertEqual(store.get_max_vector_score("robot", "technical"), 0.0)
        self.assertEqual(store.get_max_vector_score("robot"), 1.0)

    def test_replacement_and_clear_are_visible_on_repeated_queries(self):
        store.store_document_chunks("a.pdf", ["first"])
        self.assertEqual(self.search()[0][0], "first")
        store.store_document_chunks("a.pdf", ["second"])
        self.assertEqual([r[0] for r in self.search()], ["second"])
        store.clear_database()
        self.assertEqual(self.search(), [])

    def test_incomplete_batch_rolls_back_replacement(self):
        store.store_document_chunks("a.pdf", ["saved"])
        with self.assertRaises(ValueError):
            store.store_document_chunks("a.pdf", ["partial", "missing"])
        self.assertEqual(self.search()[0][0], "saved")
        self.embed.side_effect = RuntimeError("provider offline")
        with self.assertRaises(RuntimeError):
            store.store_document_chunks("a.pdf", ["unavailable"])
        self.assertEqual(self.search()[0][0], "saved")

    def test_concurrent_first_uploads_do_not_create_duplicate_documents(self):
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(lambda n: store.store_document_chunks("a.pdf", [str(n)]), range(4)))
        with store.SessionLocal() as db:
            self.assertEqual(db.scalars(select(Document.filename)).all(), ["a.pdf"])
        self.assertEqual(len(self.search()), 1)
