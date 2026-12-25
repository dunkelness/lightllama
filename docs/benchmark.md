# Benchmark notes

Machine: Linux x86_64 VM, 4 cores, 7.8 GiB RAM, CPU only.

LightLlama executable: 5.8 MB Go binary.

Qwen4-35B-A3B pull: mapped 16,777,216 CDN header bytes, did not download 21.27 GB model.
Qwen4 run: mapped from CDN; full MoE generation pending router-trace expert fetch.

Ollama Linux amd64 release asset at test time: 1,757,318,934 bytes tar.zst before model download.
