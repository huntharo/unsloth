import contextvars
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from ahead import Stopped


def process(rows, clip, encode, write, valid, identity, pack, stats):
    def check():
        if not valid():
            raise Stopped

    def batches():
        batch = []
        size = 0
        for row in rows():
            n = len(row[2].encode())
            assert n <= 1048576
            if size + n > 1048576:
                yield batch
                batch = []
                size = 0
            batch.append(row)
            size += n
            if len(batch) == 64 or (not pack and row[3]):
                yield batch
                batch = []
                size = 0
        if batch:
            yield batch

    it = batches()

    def get():
        wall = time.monotonic()
        cpu = time.thread_time()
        try:
            return prepare()
        finally:
            stats["readerCPU"] += time.thread_time() - cpu
            stats["readerTime"] += time.monotonic() - wall

    def prepare():
        check()
        batch = next(it, None)
        if not batch:
            return None
        texts = clip([x[2] for x in batch])
        assert len(batch) == len(texts)
        return batch, texts

    def save(items):
        for item in items:
            check()
            write(item)

    stats.update(
        readerCPU=0.0, readerTime=0.0, readerWait=0.0, writerWait=0.0, maxDoc=0
    )
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:

        def submit():
            return reader.submit(contextvars.copy_context().run, get)

        ready = deque([submit(), submit()])
        pending = None
        ids = []
        vs = []
        cut = 0
        try:
            while True:
                check()
                start = time.monotonic()
                data = ready.popleft().result()
                stats["readerWait"] += time.monotonic() - start
                if data is None:
                    break
                ready.append(submit())
                batch, clips = data
                check()
                vectors, served = encode([x[0] for x in clips])
                if served != identity:
                    raise Stopped
                check()
                complete = []
                for (doc, key, _, last), (_, flag), v in zip(
                    batch, clips, vectors, strict=True
                ):
                    ids.append(key)
                    vs.append(v)
                    cut += flag
                    if last:
                        stats["maxDoc"] = max(stats["maxDoc"], len(ids))
                        complete.append((doc, ids, vs, identity, cut))
                        ids = []
                        vs = []
                        cut = 0
                if complete:
                    start = time.monotonic()
                    if pending:
                        pending.result()
                    stats["writerWait"] += time.monotonic() - start
                    pending = writer.submit(
                        contextvars.copy_context().run, save, complete
                    )
            if pending:
                pending.result()
            assert not ids
        finally:
            for f in ready:
                f.cancel()
            reader.submit(it.close).result()
