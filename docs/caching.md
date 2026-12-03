# Caching

Three layers, three different problems:

1. **Response cache** (exact request hash: model+messages+temperature+max_tokens).
   Redis when available, in-memory LRU with TTL otherwise. Saves a full inference.
2. **Prefix cache** (SHA-256 of system+context prefix). Reuses computed prefix
   state; measured as tokens_saved and prefill-time avoided.
3. **KV cache manager**: fixed pool of 16-token blocks per GPU worker, LRU
   eviction, allocation/release/fragmentation accounting, OOM as a structured
   error.

Difference from production (PagedAttention/vLLM): real systems page KV at block
granularity with reference counting and copy-on-write prefix sharing across
sequences; this pool models allocation and eviction but does NOT share blocks
between sequences. That is labeled EXPERIMENTAL/SIMPLIFIED on purpose.
