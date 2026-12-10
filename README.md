# RAG local con Ollama y Chroma

Ejemplo mínimo de **RAG** (Retrieval-Augmented Generation) que corre 100 % en tu equipo:

- **Ollama** genera los embeddings y las respuestas del modelo de chat.
- **Chroma** guarda la base vectorial en disco (`./chroma_db`).
- No se envía nada a internet y **no se necesitan API keys**.

## Documentación

- [Tutorial: RAG local con Ollama y Chroma](docs/tutorial-rag.md): conceptos, recorrido por el código y ejercicios.
- [Guía: modelo de chat local con 4 GB de VRAM](docs/guia-modelo-local.md): instalar Ollama, elegir modelo y cuantización, medir velocidad.

## Requisitos

- Python 3.10 o superior
- [Ollama](https://ollama.com/download) instalado y en ejecución
- Unos 4 GB de VRAM (o RAM) para el modelo de chat por defecto

## Instalación

```bash
git clone <url-del-repo>
cd rag

# 1. Descarga los modelos en Ollama
ollama pull gemma4:e2b
ollama pull embeddinggemma

# 2. Crea y activa un entorno virtual
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Instala las dependencias
pip install -r requirements.txt
```

## Variables de entorno

No hacen falta. La configuración está al inicio de `rag.py` (modelos, tamaño de fragmento, solape, `TOP_K`, prefijos de embeddings). Si Ollama corre en otra máquina o puerto, define `OLLAMA_HOST` (por ejemplo `http://localhost:11434`), que la librería `ollama` lee automáticamente.

## Generar la base vectorial

Coloca tus archivos `.md` o `.txt` en `./documentos` (ya incluye tres de ejemplo) y ejecuta:

```bash
python rag.py indexar
```

Esto borra y recrea la colección en `./chroma_db`. Vuelve a ejecutarlo cada vez que cambies los documentos o el modelo de embeddings. La carpeta `chroma_db/` no se sube al repo.

## Uso

```bash
# Pregunta única
python rag.py preguntar "¿Cuánto cuesta el Lunático?"

# Ver qué fragmentos se recuperaron
python rag.py preguntar "¿A qué hora abre la cafetería el sábado?" --ver-contexto

# Comparar con la respuesta del modelo sin RAG
python rag.py preguntar "¿A qué hora abre la cafetería el sábado?" --sin-rag

# Cambiar cuántos fragmentos se recuperan
python rag.py preguntar "..." --k 5

# Modo conversación (escribe 'salir' para terminar)
python rag.py chat
python rag.py chat --ver-contexto
```

`test_embeding.py` es un script aparte para ver cómo se ven los embeddings y la similitud coseno entre frases:

```bash
python test_embeding.py
```

## Configuración

Valores principales en `rag.py`:

| Variable | Por defecto | Descripción |
|---|---|---|
| `MODELO_CHAT` | `gemma4:e2b` | Modelo de chat (alternativas: `qwen3.5:4b`, `llama3.2:3b`) |
| `MODELO_EMBEDDINGS` | `embeddinggemma` | Modelo de embeddings (alternativas: `nomic-embed-text`, `qwen3-embedding:0.6b`) |
| `TAM_FRAGMENTO` | `500` | Caracteres máximos por fragmento |
| `SOLAPE` | `100` | Caracteres repetidos entre fragmentos consecutivos |
| `TOP_K` | `3` | Fragmentos recuperados por pregunta |
| `PREFIJO_DOC` / `PREFIJO_CONSULTA` | prefijos de EmbeddingGemma | Déjalos en `""` si cambias de modelo de embeddings |

Si cambias el modelo de embeddings, vuelve a ejecutar `python rag.py indexar`.

## Estructura

```
.
├── documentos/        # Documentos fuente (.md / .txt)
├── rag.py             # Indexado, recuperación y generación
├── test_embeding.py   # Demo de embeddings y similitud
├── docs/              # Tutoriales
├── requirements.txt
└── chroma_db/         # Base vectorial generada (ignorada por git)
```

## Problemas comunes

- **`La base está vacía`**: ejecuta primero `python rag.py indexar`.
- **Error de conexión con Ollama**: asegúrate de que Ollama esté abierto (`ollama serve`) y de haber descargado ambos modelos (`ollama list`).
- **Resultados raros tras cambiar de modelo**: reindexa; los vectores de modelos distintos no son compatibles.
