# LightLlama con DSH

> **Development update (2026-12-30):** For file-agent work, the native CLI can also be used independently of DSH: `lightllama agent qwen4:35b-a3b --files ~/proyecto --permission ask`, or `files:<dir> [task]` in the REPL. Keep permissions at ask unless deliberately changed. See [current status and roadmap](current-status.md) and [source map](source-map.md).

DSH solo ve los modelos del daemon al que apunta. Si Ollama u otro
proceso ocupa `127.0.0.1:11434`, `lightllama serve` no puede usar ese
puerto y DSH seguirá viendo la lista de Ollama, no `lightllama list`.

## Arranque recomendado

```bash
lightllama pull qwen4:35b-a3b
lightllama serve
```

Si 11434 está ocupado, LightLlama identifica al ocupante (PID/proceso
si el sistema lo expone; nunca lo mata), prueba 11435–11444 y avisa
con la URL exacta. Configura DSH con la URL impresa, por ejemplo:

- Ollama provider: `http://127.0.0.1:11435`
- OpenAI provider: `http://127.0.0.1:11435/v1` (API key dummy)

Si 11434 está libre, usa `http://127.0.0.1:11434` y
`http://127.0.0.1:11434/v1`. Usa `127.0.0.1`, no `localhost`: en
algunos Mac `localhost` resuelve primero a IPv6 `::1`, donde puede
estar escuchando Ollama.

## Diagnóstico

```bash
lightllama doctor   # sección dsh_*: ocupante, daemon, tags=models=list
lightllama list     # modelos instalados (pull)
lightllama ps       # daemon + cargados + instalados
curl -s http://127.0.0.1:11434/
curl -s http://127.0.0.1:11434/api/tags
curl -s http://127.0.0.1:11434/v1/models
lsof -nP -iTCP:11434 -sTCP:LISTEN   # macOS: quién ocupa el puerto
```

`/` debe decir `LightLlama is running`. Si dice `Ollama is running`,
DSH está hablando con Ollama. Opciones: cerrar Ollama tú mismo o
dejar LightLlama en el puerto alternativo que imprime `serve`.

## Puertos explícitos

```bash
lightllama serve --host 127.0.0.1 --port 11435
lightllama ps --port 11435
lightllama stop --port 11435 qwen4:35b-a3b
```

Un `--port` explícito se respeta: si está ocupado, error con el
ocupante y la alternativa, sin fallback silencioso. Añade
`--fallback` o `--fallback-port 11440` si quieres fallback también
con puerto explícito; `--no-fallback` lo desactiva siempre.

`ps` muestra tres cosas: daemon verificado LightLlama, modelos
cargados en RAM (semántica Ollama: vacío hasta la primera petición o
tras `keep_alive`) y modelos instalados de `lightllama list`, que son
los que DSH descubre en `/api/tags` y `/v1/models`.

CORS: DSH de escritorio (sin Origin), orígenes loopback y Tauri están
permitidos. Un DSH web en otro origen necesita
`LIGHTLLAMA_SERVE_ORIGINS=https://tu-origen lightllama serve`.

## Keepalive (no "deep diving" silencioso)

En streaming, `serve` envía headers y un primer chunk válido vacío
(role/empty delta en OpenAI; message/response vacío en Ollama) de
inmediato, antes de cola/prefill/CDN. Después, cada
`LIGHTLLAMA_STREAM_KEEPALIVE_MS` (defecto 5000; `0` lo apaga):

- OpenAI SSE: comentario `: lightllama keepalive phase=... elapsed=...
  eta=...` más un delta vacío válido.
- Ollama NDJSON: chunk `done:false` con content/thinking vacíos y
  `lightllama.progress` (phase/elapsed/eta/layer/generated).

Ningún keepalive añade texto a la respuesta final. En no-stream, tras
el primer intervalo se flushea whitespace JSON válido antes del objeto
final. Si DSH sigue cortando, sube su timeout: el keepalive evita
timeouts de inactividad, no acorta un prefill frío de minutos.
