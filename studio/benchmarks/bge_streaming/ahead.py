"""Offline benchmark only. Fixed local server and immutable source corpus."""

import contextvars
from concurrent.futures import ThreadPoolExecutor


class Stopped(Exception):
    pass


def fits(n, b):
    return n <= 256 and b <= 1048576


def run(docs, prepare, encode, write, valid, async_ok=lambda _: True):
    def check():
        if not valid():
            raise Stopped

    def save(result):
        check()
        write(result)

    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:
        pending = ready = None
        for i, doc in enumerate(docs):
            check()
            item = ready.result() if ready else None
            ready = None
            if item is None:
                item = prepare(doc)
            check()
            if i + 1 < len(docs):
                ready = reader.submit(
                    contextvars.copy_context().run, prepare, docs[i + 1]
                )
            result = encode(item)
            del item
            if pending:
                pending.result()
            check()
            if async_ok(result):
                pending = writer.submit(contextvars.copy_context().run, save, result)
            else:
                pending = None
                save(result)
            del result
        if pending:
            pending.result()
