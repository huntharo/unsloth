import threading
import time

from pinned import matches
from stream import Stopped, process


def install(metrics, model, fake, active, pack):
    import traceback

    from core.rag import account_db as db
    from core.rag import config, store
    from core.rag import embeddings as e
    from core.rag import reembed as r
    from core.rag.embed_llama_server import LlamaServerBackend as B

    def worker(job):
        try:
            owner = threading.get_ident()
            limit = e.max_tokens(model)
            ident = e.embedding_identity(model)
            backend = e._backend
            if not fake:
                assert isinstance(backend, B) and 0 < limit <= 512
                server = backend._process
                url = backend._base_url
                assert url.startswith("http://127.0.0.1:")
            if not fake:
                pinned = (
                    backend._model_path,
                    backend._model_repo,
                    backend._model_pooling,
                )

            def valid():
                return (
                    not job.stop.is_set()
                    and not r.account_is_retired()
                    and (
                        fake
                        or (
                            backend is e._backend
                            and server is backend._process
                            and not backend._closed
                        )
                    )
                    and config.effective_embedding_model() == model
                    and matches(
                        threading.get_ident() == owner,
                        fake
                        or pinned
                        == (
                            backend._model_path,
                            backend._model_repo,
                            backend._model_pooling,
                        ),
                        lambda: e.embedding_identity(model) == ident,
                    )
                )

            class Tokenizer:
                def _post(self, path, payload, model_name):
                    assert path == "/tokenize" and model_name == model
                    with backend._operation():
                        if not valid():
                            raise Stopped
                        start = time.monotonic()
                        response = backend._client.post(
                            url + path, json=payload, headers=backend._auth_headers()
                        )
                        response.raise_for_status()
                        result = response.json()
                        metrics["tokenSeconds"] += time.monotonic() - start
                        metrics["tokenCalls"] += 1
                        metrics["tokenDoneDuringEmbed"] += int(active.is_set())
                        if not valid():
                            raise Stopped
                        return result

            metrics.update(
                tokenSeconds=0.0, tokenCalls=0, tokenDoneDuringEmbed=0, oversized=0
            )
            con = db.get_connection()
            try:
                docs = r._stale_documents(con, ident)
                assert len({d["scope"] for d in docs}) == 1
                snapshot = store.VectorRowidSnapshot(con, docs[0]["scope"])
            finally:
                con.close()
            job.remaining = len(docs)

            def rows():
                con = db.get_connection()
                try:
                    for doc in docs:
                        if not valid():
                            raise Stopped
                        assert r._stale_document(con, doc["id"], ident) == doc
                        n = con.execute(
                            "select count(*) from chunks where document_id=?",
                            (doc["id"],),
                        ).fetchone()[0]
                        assert 0 < n <= 8192
                        cur = con.execute(
                            "select id,text,kind from chunks where document_id=? order by chunk_index",
                            (doc["id"],),
                        )
                        for j, (key, text, kind) in enumerate(cur, 1):
                            assert kind == "text"
                            yield doc, key, text, j == n
                finally:
                    con.close()

            def clip(texts):
                count = len if fake else B.token_counter(Tokenizer(), model_name=model)
                return e.clip_many_to_limit(texts, count, limit)

            def encode(texts):
                return r.ingestion._embed_all(texts, model, None)

            def write(item):
                doc, ids, vs, identity, cut = item
                con = db.get_connection()
                try:
                    if not valid() or not store.replace_document_vectors(
                        con,
                        doc["id"],
                        doc["embedding_model"],
                        ids,
                        vs,
                        identity,
                        model,
                        snapshot,
                    ):
                        raise Stopped
                finally:
                    con.close()
                job.done += 1
                job.remaining -= 1
                job.clipped_chunks += cut

            process(rows, clip, encode, write, valid, ident, pack, metrics)
            con = db.get_connection()
            try:
                assert not r._stale_documents(con, ident)
            finally:
                con.close()
            job.status = "completed"
        except Exception as ex:
            metrics.update(
                pipelineError=type(ex).__name__,
                locations=[
                    x.lineno for x in traceback.extract_tb(ex.__traceback__)[-5:]
                ],
            )
            job.status = "failed"

    r._run = worker
