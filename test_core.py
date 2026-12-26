"""Offline tests of CourseAtlas logic; test doubles do not measure model quality."""
import tempfile
import unittest
from pathlib import Path
from ingest import chunk_text, load_documents, make_records, index_documents, corpus_fingerprint
from search import distance_to_similarity, search
from evaluate import EVAL_SET, evaluate, matching_evidence, save_report, validate_gold


class Array(list):
    def tolist(self):
        return list(self)


class FakeModel:
    """Deterministic test double, not a semantic embedding model."""
    max_seq_length = 256
    calls = 0

    def tokenizer(self, text, **kwargs):
        return {"input_ids": text.split() + ["CLS", "SEP"]}

    def encode(self, texts, **kwargs):
        self.calls += 1
        return Array([[1.0, 0.0] for text in texts])


class FakeCollection:
    """In-memory implementation of the ChromaDB contract used by this app."""
    def __init__(self, name):
        self.name = name
        self.rows = {}

    def get(self, include, where=None):
        ids = [ident for ident, (_, meta) in self.rows.items()
               if not where or meta["source"] in where["source"]["$in"]]
        return {"ids": ids}

    def upsert(self, ids, documents, metadatas, embeddings):
        self.rows.update({ident: (doc, meta) for ident, doc, meta in zip(ids, documents, metadatas)})

    def delete(self, ids):
        for ident in ids:
            del self.rows[ident]

    def count(self):
        return len(self.rows)

    def query(self, n_results, query_embeddings, include, where=None):
        ids = self.get([], where)["ids"][:n_results]
        return {"ids": [ids],
                "documents": [[self.rows[i][0] for i in ids]],
                "metadatas": [[self.rows[i][1] for i in ids]],
                "distances": [[0.8] * len(ids)]}


class FakeClient:
    def __init__(self):
        self.collections = {}

    def get_or_create_collection(self, name, embedding_function=None):
        if name not in self.collections:
            self.collections[name] = FakeCollection(name)
        return self.collections[name]


class CoreTests(unittest.TestCase):
    def test_chunk_offsets_and_overlap(self):
        self.assertEqual(chunk_text("abcdefghij", 4, 1),
                         [(0, 4, "abcd"), (3, 7, "defg"), (6, 10, "ghij")])
        with self.assertRaises(ValueError):
            chunk_text("abc", 4, 4)
        self.assertEqual(chunk_text("", 4, 1), [])

    def test_corpus_and_labels(self):
        docs = load_documents()
        self.assertGreaterEqual(len(docs), 8)
        self.assertGreater(sum(len(d["text"].split()) for d in docs), 2500)
        validate_gold(docs)
        self.assertNotEqual(corpus_fingerprint(docs, 200, 50),
                            corpus_fingerprint(docs, 500, 50))
        for size in (200, 500):
            rows = make_records(docs, size, 50)
            self.assertEqual(len(rows), len({r["id"] for r in rows}))
            self.assertTrue(all(len(r["text"]) <= size for r in rows))
            for item in EVAL_SET:
                spans = set().union(*(matching_evidence(r, item["evidence"]) for r in rows))
                self.assertTrue(spans)

    def test_reindex_and_filters(self):
        docs = load_documents()
        model, client = FakeModel(), FakeClient()
        collection, rows = index_documents(client, model, docs, 500, 50)
        self.assertEqual(collection.count(), len(rows))
        calls = model.calls
        collection_again, _ = index_documents(client, model, docs, 500, 50)
        self.assertIs(collection_again, collection)
        self.assertEqual(model.calls, calls)
        index_documents(client, model, docs, 500, 50, force=True)
        self.assertGreater(model.calls, calls)
        self.assertEqual(collection.count(), len(rows))

        self.assertEqual(search(collection, model, " ", 5, .25), [])
        self.assertEqual(search(collection, model, "search", 5, .9), [])
        self.assertEqual(search(collection, model, "search", 5, .25, ["missing"]), [])
        results = search(collection, model, "search", 5, .25, [docs[0]["source"]])
        self.assertTrue(results)
        self.assertTrue(all(r["metadata"]["source"] == docs[0]["source"] for r in results))
        self.assertLessEqual(len(results), 5)
        self.assertAlmostEqual(results[0]["similarity"], .6)
        self.assertEqual(distance_to_similarity(0), 1)
        self.assertEqual(distance_to_similarity(4), -1)
        self.assertAlmostEqual(distance_to_similarity(2), 0)

    def test_evaluate_and_write_report(self):
        docs = load_documents()
        client, model = FakeClient(), FakeModel()
        runs = []
        for size in (200, 500):
            c, rows = index_documents(client, model, docs, size, 50)
            result = evaluate(c, rows, model, size, 50)
            self.assertEqual(len(result["queries"]), 5)
            self.assertTrue(all(len(q["results"]) == 3 for q in result["queries"]))
            self.assertTrue(0 <= result["precision"] <= 1)
            self.assertTrue(0 <= result["evidence_recall"] <= 1)
            runs.append(result)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            readme = root / "README.md"
            readme.write_text("before\n<!-- EXPERIMENT_START -->\npending\n<!-- EXPERIMENT_END -->\nafter")
            save_report(runs, docs, root)
            self.assertTrue((root / "experiment_results.json").is_file())
            self.assertIn("200 chars", readme.read_text())
            self.assertIn("500 chars", readme.read_text())
            self.assertIn("after", readme.read_text())


if __name__ == "__main__":
    unittest.main()
