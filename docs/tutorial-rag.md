# Tutorial: RAG local con Ollama y Chroma

## Qué es RAG

RAG (Retrieval-Augmented Generation, generación aumentada por recuperación) hace que un modelo responda con información que no aprendió en su entrenamiento: antes de preguntarle, buscas en tus documentos los trozos relevantes y se los pegas en el prompt.

Un modelo de chat solo sabe lo que vio al entrenarse. No conoce el manual de tu empresa, tus notas ni nada posterior a su fecha de corte. Tienes dos caminos para darle ese conocimiento:

- **Ajuste fino**: reentrenar el modelo con tus datos. Es caro, lento y hay que repetirlo cada vez que cambian los datos.
- **RAG**: dejar el modelo como está y darle el contexto en cada pregunta. Es barato, los datos se actualizan con solo reindexar y puedes ver de qué documento salió cada respuesta.

En una laptop con 4 GB de VRAM, RAG es la forma más práctica de que un modelo pequeño responda bien sobre tus propios documentos, porque el modelo no necesita "saber" el dato: solo leerlo y redactar.

## Las cinco piezas

RAG tiene dos fases: la indexación prepara tus documentos una sola vez, y la consulta se repite en cada pregunta.

```mermaid
flowchart LR
    subgraph Indexación["Indexación (una vez)"]
        D[Documentos] --> F[Fragmentación] --> E1[Embeddings] --> DB[(Base vectorial)]
    end
    subgraph Consulta["Consulta (cada pregunta)"]
        P[Pregunta] --> E2[Embeddings] --> R[Recuperación top-k]
        DB --> R
        R --> PA[Prompt aumentado] --> M[Modelo de chat] --> A[Respuesta]
    end
    E1 -. mismo modelo .- E2
```

La línea punteada es la regla más importante: documentos y preguntas se convierten en vectores con el mismo modelo de embeddings. Si cambias de modelo, tienes que reindexar.

| Pieza | Qué es | En el código |
| --- | --- | --- |
| Fragmentación (chunking) | Cortar cada documento en trozos pequeños. Un trozo grande mezcla temas y gasta contexto; uno muy chico pierde el sentido. El solape repite el final de un trozo al inicio del siguiente para no partir una idea. | `fragmentar()`, `TAM_FRAGMENTO`, `SOLAPE` |
| Embeddings | Un modelo que convierte texto en una lista de números (un vector; 768 con embeddinggemma). Textos con significado parecido quedan cerca, aunque usen palabras distintas: "¿a qué hora cierran?" queda cerca de "Horario: 7:00 a 20:00". | `embeber()`, `MODELO_EMBEDDINGS` |
| Base vectorial | Guarda los vectores junto con el texto y metadatos (de qué archivo vino) y encuentra rápido los más cercanos a un vector dado. Chroma la guarda en la carpeta `chroma_db`. | `abrir_coleccion()`, `indexar()` |
| Recuperación | Convertir la pregunta en vector y pedir a la base los k fragmentos más cercanos. La distancia coseno va de 0 (idénticos) a 2 (opuestos). | `recuperar()`, `TOP_K` |
| Prompt aumentado | Armar un mensaje con instrucciones, los fragmentos recuperados y la pregunta, y dárselo al modelo de chat. Las instrucciones le piden usar solo ese contexto y decir "no lo sé" si no está ahí. | `construir_mensajes()`, `INSTRUCCIONES` |

### Embeddings, con más calma

Un embedding es la "dirección" de un texto en un espacio de significados: una lista de números (768 con embeddinggemma) donde textos que dicen lo mismo apuntan hacia el mismo lado.

Piensa en un mapa de ciudades. Cada ciudad tiene dos números, latitud y longitud, y con ellos sabes qué ciudades están cerca sin leer sus nombres. Un embedding hace lo mismo con frases, pero en 768 dimensiones en lugar de 2. Nadie decide qué mide cada dimensión: el modelo lo aprendió leyendo millones de pares de textos parecidos y distintos.

Por eso funciona aunque las palabras no coincidan:

| Texto A | Texto B | ¿Cerca? |
| --- | --- | --- |
| ¿A qué hora cierran el sábado? | Sábado: 8:00 a 14:00 | Sí: mismo tema, casi sin palabras en común |
| ¿Cuántos días de vacaciones me tocan? | Tercer año: 16 días hábiles | Sí |
| ¿A qué hora cierran el sábado? | Riego a las 7:30 de la mañana | No: ambos hablan de horas, pero no del mismo asunto |

Para medir "cerca" se usa la similitud coseno: compara el ángulo entre dos vectores. Vale 1 si apuntan igual y baja hacia 0 si no tienen relación. Chroma reporta la distancia, que es 1 menos la similitud, así que en `--ver-contexto` un número más bajo es mejor.

Dos límites que conviene saber: un embedding resume el significado general, así que no distingue bien números exactos ("12 días" frente a "14 días"), y solo sirve comparar vectores del mismo modelo.

Para verlo tú mismo, ejecuta el script `test_embeding.py` incluido en el repo:

```python
import ollama

frases = [
    "¿A qué hora cierran el sábado?",
    "Sábado: 8:00 a 14:00",
    "Riego a las 7:30 de la mañana",
    "Me gusta el café de olla",
]
vectores = ollama.embed(model="embeddinggemma", input=frases)["embeddings"]
print("Cada vector tiene", len(vectores[0]), "números. Los primeros 5:", vectores[0][:5])

# Los vectores de Ollama ya vienen con longitud 1, así que el producto punto es la similitud coseno.
for i in range(1, len(frases)):
    sim = sum(a * b for a, b in zip(vectores[0], vectores[i]))
    print(f"{sim:.3f}  {frases[0]}  <->  {frases[i]}")
```

Cambia las frases y busca casos donde el resultado te sorprenda: así se entiende rápido qué captura un embedding y qué no.

## Instalación en Windows

Son cuatro pasos y unos 8 GB de descarga en total (gemma4:e2b pesa de 4.6 a 7.5 GB según la variante y embeddinggemma menos de 1 GB). Versiones verificadas el 8 de diciembre de 2026.

| Componente | Versión | Para qué |
| --- | --- | --- |
| [Ollama](https://ollama.com/download) | 0.40.x (rama estable) | Corre los modelos en tu GPU y expone una API local |
| Python | 3.12 recomendado (Chroma pide 3.9 o más) | Ejecuta el ejemplo |
| [ollama (librería Python)](https://pypi.org/project/ollama/) | 0.6.5 | Habla con Ollama desde Python |
| [chromadb](https://pypi.org/project/chromadb/) | 1.5.9 | Base vectorial en disco |
| [gemma4:e2b](https://ollama.com/library/gemma4) | modelo de chat | El más pequeño de Gemma 4; en 4 GB de VRAM puede ir parte en GPU y parte en CPU |
| [embeddinggemma](https://docs.ollama.com/capabilities/embeddings) | modelo de embeddings | 300 M de parámetros, multilingüe, vectores de 768 |

1. **Instala Ollama.** Descarga el instalador para Windows de [ollama.com/download](https://ollama.com/download) y ejecútalo. Queda corriendo en segundo plano (icono junto al reloj). Comprueba en PowerShell:

   ```powershell
   ollama --version
   ```
2. **Descarga los modelos.**

   ```powershell
   ollama pull gemma4:e2b
   ollama pull embeddinggemma
   ollama run gemma4:e2b "Hola, ¿en qué idioma te hablo?"
   ```

   La última línea confirma que el modelo responde. Sal del chat con `/bye`.
3. **Instala Python** desde [python.org](https://www.python.org/downloads/) y marca "Add python.exe to PATH" en el instalador.
4. **Prepara la carpeta del proyecto** con un entorno virtual:

   ```powershell
   cd rag
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   Si PowerShell bloquea `Activate.ps1`, ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Para confirmar que Ollama usa la GPU, ejecuta `ollama ps` mientras el modelo responde: la columna PROCESSOR debe decir `100% GPU`. Si dice algo como `40%/60% CPU/GPU`, el modelo no cupo completo en los 4 GB y va más lento.

## El ejemplo mínimo

El repo trae un solo script, `rag.py` (unas 150 líneas), y tres documentos ficticios en `documentos/`: el manual de una cafetería, una política de vacaciones y notas de un huerto. Son inventados a propósito: el modelo no puede conocer esos datos, así que si responde bien es gracias a RAG.

```
rag/
├── rag.py
├── test_embeding.py
├── requirements.txt
└── documentos/
    ├── cafeteria_luna.md
    ├── politica_vacaciones.md
    └── huerto_azotea.md
```

**Córrelo así** (con el entorno virtual activado):

```powershell
python rag.py indexar
python rag.py preguntar "¿Cuánto cuesta el Lunático y con qué café se hace?"
python rag.py preguntar "¿Cuántos días de vacaciones tengo en mi cuarto año?" --ver-contexto
python rag.py preguntar "¿Cuánto cuesta el Lunático?" --sin-rag
python rag.py chat
```

- `indexar` lee `documentos/`, fragmenta, calcula embeddings y guarda todo en `chroma_db/`. Vuelve a correrlo cada vez que cambies un documento.
- `--ver-contexto` imprime los fragmentos recuperados con su distancia antes de la respuesta. Es la mejor herramienta para entender por qué el modelo respondió lo que respondió.
- `--sin-rag` manda la pregunta sola, sin contexto. Compara: sin RAG el modelo inventa o dice que no sabe.

**Recorrido por el código.** Cada concepto es una función, en el mismo orden del diagrama:

1. `cargar_documentos()` lee los `.md` y `.txt`.
2. `fragmentar()` junta párrafos hasta 500 caracteres y repite unos 100 del final en el siguiente fragmento.
3. `embeber()` llama a `ollama.embed()`. Antepone un prefijo distinto a documentos (`title: none | text:`) y a preguntas (`task: search result | query:`), que es como embeddinggemma rinde mejor.
4. `indexar()` guarda en Chroma cada fragmento con su vector y su archivo de origen; la colección usa distancia coseno.
5. `recuperar()` busca los 3 fragmentos más cercanos a la pregunta.
6. `construir_mensajes()` arma el prompt aumentado: instrucciones de sistema más contexto más pregunta.
7. `responder()` llama a `ollama.chat(..., stream=True)` y va imprimiendo la respuesta conforme se genera.

Todos los valores para experimentar están en constantes al inicio del archivo: modelos, tamaño de fragmento, solape, `TOP_K` y las instrucciones.

## Ejercicios

Hazlos en orden: cada uno aísla una pieza. Usa siempre `--ver-contexto` para ver qué se recuperó, y anota qué cambió.

- [ ] **1. Con y sin RAG.** Haz 3 preguntas sobre los documentos con y sin `--sin-rag`. ¿El modelo inventa cuando no tiene contexto?
- [ ] **2. Preguntas fuera de tema.** Pregunta algo que no está en los documentos ("¿Quién ganó el Mundial 2022?"). ¿Dice que no sabe o usa su propio conocimiento? Ajusta `INSTRUCCIONES` hasta que se comporte como quieres.
- [ ] **3. Sinónimos.** Pregunta "¿a qué hora cierran los sábados?" aunque el texto dice "Horario" y no "cierran". Así se ve la búsqueda semántica frente a buscar palabras exactas.
- [ ] **4. Tamaño de fragmento.** Prueba `TAM_FRAGMENTO = 150` y luego `1500` (reindexa cada vez). Con 150 la respuesta pierde contexto; con 1500 cada fragmento mezcla temas y las distancias se parecen entre sí.
- [ ] **5. Cuántos fragmentos.** Cambia `--k 1` y `--k 6`. ¿Cuándo le falta información y cuándo le sobra ruido?
- [ ] **6. Pregunta que cruza documentos.** "¿Qué hago en mayo, tanto en el huerto como para pedir vacaciones?" necesita fragmentos de dos archivos. ¿Los recupera ambos?
- [ ] **7. Sin prefijos.** Deja `PREFIJO_DOC` y `PREFIJO_CONSULTA` vacíos, reindexa y compara las distancias de las mismas preguntas.
- [ ] **8. Otro modelo de embeddings.** `ollama pull nomic-embed-text`, cambia `MODELO_EMBEDDINGS`, vacía los prefijos y reindexa. Sin reindexar verás un error de dimensiones: ese es el motivo de la regla del mismo modelo.
- [ ] **9. Otro modelo de chat.** Prueba `qwen3.5:4b` (ver la [guía de modelo de chat local](guia-modelo-local.md)) o `llama3.2:3b` y compara calidad y velocidad. Mira `ollama ps` para ver cuánto cabe en la GPU.
- [ ] **10. Tus documentos.** Copia a `documentos/` notas tuyas en `.md` o `.txt` (por ejemplo, apuntes de un curso) y hazle preguntas reales.

Para después, cuando esto quede claro: metadatos para filtrar por archivo, leer PDFs, búsqueda híbrida (palabras clave más vectores) y reordenar resultados con un reranker.

## Supuestos y problemas comunes

**Supuestos**

- Usas PowerShell y Python 3.12 en Windows, sin WSL (en macOS/Linux los comandos son equivalentes; ver el README).
- El modelo de chat por defecto es `gemma4:e2b`. Es el más reciente que puede correr en 4 GB, pero quizá no quepa completo en la GPU. Si va lento, `llama3.2:3b` (~2 GB) sí cabe entero.
- Los documentos son `.md` o `.txt`; PDFs y Word quedan para una segunda versión.
- Fragmentación por caracteres, no por tokens, porque es más fácil de entender.

**Problemas comunes**

| Síntoma | Causa probable | Solución |
| --- | --- | --- |
| `ConnectionError` o "Failed to connect to Ollama" | Ollama no está corriendo | Abre la app de Ollama o ejecuta `ollama serve` |
| `model "..." not found` | Falta descargar el modelo | `ollama pull <modelo>` |
| Error de dimensión al preguntar | Cambiaste el modelo de embeddings sin reindexar | `python rag.py indexar` |
| "La base está vacía" | No has indexado | `python rag.py indexar` |
| Respuestas muy lentas | El modelo no cupo en la GPU | `ollama ps`; usa un modelo más chico |
| `Activate.ps1` bloqueado | Política de ejecución de PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

## Fuentes

- [Ollama: embeddings](https://docs.ollama.com/capabilities/embeddings)
- [Ollama: gemma4](https://ollama.com/library/gemma4)
- [ollama en PyPI](https://pypi.org/project/ollama/)
- [chromadb en PyPI](https://pypi.org/project/chromadb/)
- [Versiones de Ollama](https://releases.sh/ollama.md)
- [Modelos para 4 GB de VRAM](https://lmsa.app/blog/running-local-ai-on-a-4gb-vram-gpu-in-2026-the-real-world-guide-that-actually-works/)
