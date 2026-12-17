import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path as P

os.umask(0o077)
MODEL = "unsloth/bge-small-en-v1.5"
REPO = MODEL + "-GGUF"
STUDIO_REV = "696367d7677193b40c7787da9faa747358206d89"


def emit(**d):
    print("AGG " + json.dumps(d), file=sys.__stdout__, flush=True)


def start(mode):
    assert mode in ("mock", "full", "smoke")
    if len(sys.argv) != 4 or not re.fullmatch("[0-9a-f]{40}", sys.argv[3]):
        raise SystemExit(
            "Expected mode, trusted local Git repository and full commit SHA"
        )
    source_rev = sys.argv[3]
    os.environ["GIT_NO_LAZY_FETCH"] = "1"
    h = P.home()
    py = h / ".unsloth/studio/unsloth_studio/bin/python"
    server = h / ".unsloth/llama.cpp/build/bin/llama-server"
    assert server.is_file()
    name = "models--" + REPO.replace("/", "--")
    w = next(
        x
        for x in (h / ".cache/huggingface/hub" / name / "snapshots").glob("*/*")
        if x.name.lower().endswith("f16.gguf") and x.is_file()
    )
    with tempfile.TemporaryDirectory(prefix="isolated-bge-", dir=h) as d:
        root = P(d).resolve()
        cache = root / "hub" / name
        snap = cache / "snapshots" / w.parent.name
        snap.mkdir(parents=True)
        (snap / w.name).symlink_to(w.resolve())
        (cache / "refs").mkdir()
        (cache / "refs/main").write_text(w.parent.name)
        source = root / "source"
        source.mkdir()
        with subprocess.Popen(
            ["git", "-C", sys.argv[2], "archive", source_rev], stdout=subprocess.PIPE
        ) as p:
            subprocess.run(
                ["tar", "-xf", "-", "-C", str(source)], stdin=p.stdout, check=True
            )
            assert p.wait() == 0
        for i in (-1, 0, 1):
            sha = STUDIO_REV
            leg = root / str(i)
            leg.mkdir()
            with subprocess.Popen(
                ["git", "archive", sha, "studio/backend"], stdout=subprocess.PIPE
            ) as p:
                subprocess.run(
                    ["tar", "-xf", "-", "-C", str(leg)], stdin=p.stdout, check=True
                )
                assert p.wait() == 0
            env = dict(
                PATH="/usr/bin:/bin:/opt/homebrew/bin",
                HOME=str(leg),
                TMPDIR=str(leg),
                HF_HUB_OFFLINE="1",
                HF_HUB_CACHE=str(root / "hub"),
                HF_HUB_DISABLE_TELEMETRY="1",
                HF_HOME=str(leg / "hf"),
                XDG_CACHE_HOME=str(leg / "cache"),
                UNSLOTH_IS_PRESENT="1",
                UNSLOTH_ALLOW_CPU="1",
                RAG_EMBED_BACKEND="llama-server",
                RAG_EMBED_DEVICE="auto",
                RAG_EMBED_HOST="127.0.0.1",
                RAG_EMBED_PORT="0",
                RAG_EMBEDDING_MODEL=MODEL,
                RAG_EMBED_GGUF_REPO=REPO,
                RAG_EMBED_GGUF_VARIANT="F16",
                LLAMA_SERVER_PATH=str(server),
                OPENBLAS_NUM_THREADS="2",
                OMP_NUM_THREADS="2",
                UNSLOTH_HOME=str(leg / "us"),
                UNSLOTH_STUDIO_HOME=str(leg / "us/studio"),
                PYTHONPATH=str(leg / "studio/backend"),
            )
            run = subprocess.Popen(
                [str(py), "-B", str(P(__file__).resolve()), "worker", mode, str(i)],
                env=env,
                cwd=leg,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            for line in run.stdout:
                if line.startswith("AGG "):
                    print(line, flush=True, end="")
            run.wait()
            if run.returncode:
                sys.exit(run.returncode)


def worker(mode, i):
    sys.stdout = open(os.devnull, "w")
    logging.disable(logging.CRITICAL)
    import sqlite3

    import numpy as np
    import psutil
    import sqlite_vec
    from core.rag import account_db as db
    from core.rag import config, store
    from core.rag import embeddings as e
    from core.rag import reembed as r
    from core.rag.embed_llama_server import LlamaServerBackend as B

    home = P.home()
    assert db.rag_db_path().is_relative_to(home) and P(r.__file__).is_relative_to(home)
    assert config.effective_embedding_model(fresh=True) == MODEL
    assert B._resolve_cached_gguf(REPO)
    fake = mode == "mock"
    import shutil

    from core.rag import chunking, folder_sync, parsers

    seed = home.parent / "seed.db"
    if i == -1:
        source = home.parent / "source"
        candidates = sorted(folder_sync._scan(str(source))[0])
        con = db.get_connection()
        scope = store.kb_scope("bench")
        n = total = skipped = 0
        try:
            counter = len if fake else e.token_counter(MODEL)
            limit = 500 if fake else e.chunk_tokens(MODEL)
            for rel in candidates:
                path = source / rel
                if not path.resolve().is_relative_to(source):
                    continue
                if path.suffix.lower() not in (
                    set(config.SOURCE_TEXT_EXTS)
                    | {".txt", ".md", ".markdown", ".html", ".htm"}
                ):
                    skipped += 1
                    continue
                try:
                    pages = parsers.parse(str(path))
                except (ValueError, UnicodeError):
                    skipped += 1
                    continue
                pieces = chunking.chunk_pages(
                    pages, max_tokens=limit, overlap=config.CHUNK_OVERLAP, count=counter
                )
                if not pieces:
                    skipped += 1
                    continue
                k = "d" + str(n)
                con.execute(
                    "insert into documents(id,scope,filename,sha256,status,num_chunks,created_at,embedding_model) values(?,?,?,?,'completed',?,?, 'stale')",
                    (k, scope, k, k, len(pieces), 1700000000 + n),
                )
                con.executemany(
                    "insert into chunks(id,document_id,scope,chunk_index,text,token_count,kind) values(?,?,?,?,?,?,'text')",
                    (
                        (k + ":" + str(a), k, scope, a, ch.text, ch.token_count)
                        for a, ch in enumerate(pieces)
                    ),
                )
                total += len(pieces)
                n += 1
                if n % 500 == 0:
                    con.commit()
                    emit(seeded=n, chunks=total)
                if n % 25 == 0:
                    assert psutil.virtual_memory().available >= 6 * 2**30
                if mode in ("mock", "smoke") and n == 5:
                    break
            con.commit()
            emit(eligible=n, chunks=total, skipped=skipped, scanned=len(candidates))
            assert n >= 5 if mode in ("mock", "smoke") else n > 0
            with sqlite3.connect(seed) as out:
                con.backup(out)
        finally:
            con.close()
            e.release_backend()
        return
    db.rag_db_path().parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(seed, db.rag_db_path())
    con = db.get_connection()
    n, total = con.execute("select count(*),sum(num_chunks) from documents").fetchone()
    con.close()
    target = 2048
    metrics = dict(
        leg=i,
        mock=fake,
        launches=0,
        usage=0,
        requests=0,
        offload=None,
        oom=False,
        rssMiB=0,
    )
    build = B._build_cmd
    post = B._post

    def cmd(self, *a, **kw):
        assert not fake and kw["use_gpu"]
        args = build(self, *a, **kw)
        u = args.index("-ub") + 1
        args[u] = str(target)
        metrics.update(ub=int(args[u]), launches=metrics["launches"] + 1)
        return args + ["--log-verbosity", "4"]

    active = threading.Event()
    import pin_worker

    pin_worker.install(metrics, MODEL, fake, active, i == 1)
    metrics.update(gaps=0.0, http=0.0)
    end = None

    def request(self, path, *args, **kw):
        nonlocal end
        load = (
            path == "/v1/embeddings"
            and threading.current_thread() != threading.main_thread()
        )
        if load:
            start = time.monotonic()
            if end is not None:
                metrics["gaps"] += start - end
            active.set()
        try:
            out = post(self, path, *args, **kw)
        finally:
            if load:
                active.clear()
                end = time.monotonic()
                metrics["http"] += end - start
        if (
            path == "/v1/embeddings"
            and threading.current_thread() != threading.main_thread()
        ):
            metrics["usage"] += out["usage"]["prompt_tokens"]
            metrics["requests"] += 1
        return out

    B._build_cmd = cmd
    B._post = request
    if fake:
        e.max_tokens = lambda *a, **k: None
        e.token_counter = lambda *a, **k: len
        e.encode = lambda texts, **k: np.ones((len(texts), 8), np.float32)

    def ram():
        return psutil.virtual_memory().available / 2**30

    avail = ram()
    swap = psutil.swap_memory()
    low = avail
    peak = swap.used
    if not fake:
        assert avail >= 8
    durations = []
    orig = r.ingestion._embed_all

    def timed(*a, **kw):
        ts = time.monotonic()
        try:
            return orig(*a, **kw)
        finally:
            durations.append(time.monotonic() - ts)

    r.ingestion._embed_all = timed
    mark = 60
    util = []
    sample = 0
    lat = []
    begin = time.monotonic()
    last = begin
    try:
        r.start()
        while True:
            st = r.status()
            now = time.monotonic()
            low = min(low, ram())
            peak = max(peak, psutil.swap_memory().used)
            b = e._backend
            proc = getattr(b, "_process", None)
            if proc and proc.poll() is None:
                metrics["rssMiB"] = max(
                    metrics["rssMiB"],
                    psutil.Process(proc.pid).memory_info().rss // 2**20,
                )
                for line in list(b._stdout_lines):
                    m = re.search(r"offloaded (\d+/\d+) layers to GPU", line)
                    if m:
                        metrics["offload"] = m[1]
                    ub = re.search(r"\bn_ubatch\s*=\s*(\d+)", line)
                    if ub:
                        metrics["effectiveUb"] = int(ub[1])
                    if re.search("out of memory|failed to allocate", line, re.I):
                        metrics["oom"] = True
            if st["status"] != "running":
                break
            if now > sample and not fake:
                sample = now + 2
                util.extend(
                    map(
                        int,
                        re.findall(
                            r'"Device Utilization %"=(\d+)',
                            subprocess.check_output(
                                [
                                    "/usr/sbin/ioreg",
                                    "-r",
                                    "-c",
                                    "AGXAccelerator",
                                    "-d",
                                    "1",
                                ],
                                text=True,
                            ),
                        ),
                    )
                )
                if util:
                    metrics.update(
                        gpuMean=round(float(np.mean(util)), 2), gpuSamples=len(util)
                    )
            if now - begin > mark:
                emit(
                    leg=i,
                    elapsed=round(now - begin),
                    done=st["done"],
                    errors=st["failed"],
                    minGiB=round(low, 2),
                    swapGrowthMiB=round((peak - swap.used) / 2**20),
                )
                mark += 120
            if (
                low < 6
                or peak - swap.used > 128 * 2**20
                or now - begin > 5400
                or metrics["oom"]
                or st["failed"]
            ):
                r.cancel()
            elif not fake and now - last > 5 and e.backend_is_loaded(MODEL):
                last = time.monotonic()
                e.encode(["benchmark"], model_name=MODEL)
                lat.append((time.monotonic() - last) * 1000)
            time.sleep(0.05)
        elapsed = now - begin
        metrics.update(
            chunks=total,
            embedding_s=round(sum(durations), 3),
            status=st["status"],
            docs=st["done"],
            failed=st["failed"],
            clipped=st["clipped_chunks"],
            s=round(elapsed, 3),
            docs_s=round(st["done"] / elapsed, 2),
            chunks_s=round(total / elapsed, 2),
            tokens_s=round(metrics["usage"] / elapsed),
            queries=len(lat),
            latency_ms=np.percentile(lat, [50, 95]).round(2).tolist() if lat else [],
            minGiB=round(low, 3),
            startGiB=round(avail, 3),
            swapGrowthMiB=round((peak - swap.used) / 2**20, 3),
            swapOutMiB=round((psutil.swap_memory().sout - swap.sout) / 2**20, 3),
            gpu=bool(getattr(b, "_on_gpu", False)),
        )
        if st["status"] != "completed" or st["done"] != n or st["failed"]:
            for key in ("chunks_s", "tokens_s", "docs_s"):
                metrics.pop(key, None)
        emit(**metrics)
        assert st["done"] == n and not st["failed"] and st["status"] == "completed"
        assert fake or (
            metrics["gpu"] and metrics["requests"] and metrics["launches"] == 1
        )
        con = db.get_connection()

        def rows(c):
            return c.execute(
                "select chunk_id,embedding from chunks_vec order by chunk_id"
            )

        assert con.execute("select count(*) from chunks_vec").fetchone()[0] == total
        ref = home.parent / "ref.db"
        if not i:
            dst = sqlite3.connect(ref)
            con.backup(dst)
            dst.close()
        else:
            dst = sqlite3.connect(ref.as_uri() + "?immutable=1", uri=True)
            dst.enable_load_extension(True)
            sqlite_vec.load(dst)
            minimum = 1.0
            cnt = 0
            for (ka, x), (kb, y) in zip(rows(con), rows(dst), strict=True):
                assert ka == kb
                x, y = np.frombuffer(x, np.float32), np.frombuffer(y, np.float32)
                cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
                assert np.isfinite(cos)
                minimum = min(minimum, cos)
                cnt += 1
            dst.close()
            emit(compared=cnt, minCos=minimum)
        con.close()
    finally:
        e.release_backend()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        if P.home() != P.cwd() or os.getenv("UNSLOTH_HOME") != str(P.cwd() / "us"):
            raise SystemExit("Worker requires an isolated benchmark directory")
        try:
            worker(sys.argv[2], int(sys.argv[3]))
        except BaseException as ex:
            emit(
                error=type(ex).__name__,
                frames=[
                    (P(f.filename).name, f.lineno)
                    for f in traceback.extract_tb(ex.__traceback__)[-4:]
                ],
            )
            sys.exit(1)
    elif len(sys.argv) == 4:
        start(sys.argv[1])
    else:
        raise SystemExit("Usage: pin_run.py {mock,smoke,full} LOCAL_REPO COMMIT_SHA")
