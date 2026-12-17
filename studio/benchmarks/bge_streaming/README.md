# BGE re-embedding experiment

This standalone experiment runs a replacement re-embedding worker in a temporary Studio export pinned to 696367d7. It does not change the installed worker. It assumes one immutable text corpus, one scope and one fixed BGE-small F16 server per run. Keep it out of live Studio.

- `stream.py` prepares up to two batches ahead, each limited to 64 chunks and 1 MiB of UTF-8 input. One inference owner consumes them. One writer saves completed documents in order. Partial document vectors still accumulate until the document is complete. The harness rejects documents above 8,192 chunks.
- `pin_worker.py` and `pinned.py` keep full identity checks on the inference owner. The reader and writer check the pinned model path, repository, pooling, process and backend without taking the serving lock for a fresh pooling snapshot. These checks cannot guarantee safe concurrent model changes.
- `ahead.py` preserves the earlier document-level scheduling control and its tests. The measured pair uses the chunk scheduler for both runs.

## Reproduction

Run from the repository root on an idle Apple Silicon Mac. Use a trusted local Git repository and an already available full commit SHA. The harness requires the Studio Python environment, bundled llama-server, cached BGE-small F16 GGUF and pinned Studio commit. Reserve CPU and Metal before benchmarking. Check memory pressure before starting. The benchmark forces a 2048 microbatch and retains the 512-token input ceiling.

```sh
dir=studio/benchmarks/bge_streaming
python3 -B -m unittest discover -s "$dir" -p 'check_*.py'
python3 -B "$dir/pin_run.py" mock "$LOCAL_REPO" "$SOURCE_SHA"
python3 -B "$dir/pin_run.py" smoke "$LOCAL_REPO" "$SOURCE_SHA"
python3 -B "$dir/pin_run.py" full "$LOCAL_REPO" "$SOURCE_SHA"
```

Mock uses fake embeddings. Smoke runs five eligible documents. Full uses the eligible text files from the local archive. Each invocation creates a private seed and two database copies, then removes them on normal exit. The first leg respects document boundaries and the second packs across them. Both write a document only after all its vectors are ready.

Only compare completed runs with equal counts. Elapsed time excludes seeding and parity checks. Prompt throughput uses server-reported indexing usage, excluding query probes. GPU activity is sampled system-wide. Producer time includes waiting on native tokenization. Reader and writer waits measure time blocked on futures in the inference loop.

Before integration, validate backend replacement, account retirement, cancellation and resume, concurrent mutations, media handling and interactive latency. The test doubles cover scheduler behavior only.
