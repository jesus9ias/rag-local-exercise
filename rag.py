"""
RAG mínimo y local: Ollama (chat + embeddings) + Chroma (base vectorial).

Uso:
    python rag.py indexar                        # lee ./documentos y crea la base vectorial
    python rag.py preguntar "¿A qué hora abre la cafetería el sábado?"
    python rag.py preguntar "..." --ver-contexto # muestra qué fragmentos se recuperaron
    python rag.py preguntar "..." --sin-rag      # pregunta al modelo SIN contexto, para comparar
    python rag.py chat                           # modo conversación (escribe 'salir' para terminar)

Todo corre en tu equipo: no se envía nada a internet.
"""

import argparse
import sys
from pathlib import Path

import chromadb
import ollama

# ---------------------------------------------------------------------------
# Configuración: cambia estos valores para experimentar (ver ejercicios).
# ---------------------------------------------------------------------------
CARPETA_DOCS = Path(__file__).parent / "documentos"
CARPETA_DB = Path(__file__).parent / "chroma_db"
COLECCION = "mis_documentos"

MODELO_CHAT = "gemma4:e2b"          # alternativas para 4 GB de VRAM: "qwen3.5:4b", "llama3.2:3b"
MODELO_EMBEDDINGS = "embeddinggemma"  # alternativa: "nomic-embed-text", "qwen3-embedding:0.6b"

TAM_FRAGMENTO = 500   # caracteres máximos por fragmento
SOLAPE = 100          # caracteres que se repiten entre fragmentos consecutivos
TOP_K = 3             # cuántos fragmentos se recuperan por pregunta

# EmbeddingGemma funciona mejor si le dices si el texto es un documento o una consulta.
# Si cambias de modelo de embeddings, deja ambos prefijos vacíos ("").
PREFIJO_DOC = "title: none | text: "
PREFIJO_CONSULTA = "task: search result | query: "

INSTRUCCIONES = (
    "Eres un asistente que responde en español usando SOLO el contexto proporcionado. "
    "Si la respuesta no está en el contexto, di claramente que no lo sabes. "
    "Al final indica entre corchetes el archivo de donde sacaste la información."
)


# ---------------------------------------------------------------------------
# 1. Cargar documentos
# ---------------------------------------------------------------------------
def cargar_documentos(carpeta: Path) -> list[tuple[str, str]]:
    """Devuelve una lista de (nombre_de_archivo, texto) para cada .md o .txt."""
    docs = []
    for ruta in sorted(carpeta.glob("*")):
        if ruta.suffix.lower() in (".md", ".txt"):
            docs.append((ruta.name, ruta.read_text(encoding="utf-8")))
    return docs


# ---------------------------------------------------------------------------
# 2. Fragmentar (chunking)
# ---------------------------------------------------------------------------
def fragmentar(texto: str, tam: int = TAM_FRAGMENTO, solape: int = SOLAPE) -> list[str]:
    """Corta el texto en trozos de hasta `tam` caracteres, respetando párrafos
    cuando se puede, y repitiendo los últimos `solape` caracteres al inicio del
    siguiente trozo para no perder el contexto en los cortes."""
    parrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]
    fragmentos, actual = [], ""
    for p in parrafos:
        # Un párrafo gigante se corta a la fuerza.
        while len(p) > tam:
            fragmentos.append(p[:tam])
            p = p[tam - solape:]
        if len(actual) + len(p) + 2 <= tam:
            actual = f"{actual}\n\n{p}" if actual else p
        else:
            if actual:
                fragmentos.append(actual)
            cola = actual[-solape:] if solape and actual else ""
            cola = cola.split(" ", 1)[-1]  # empieza la cola en una palabra completa
            actual = f"{cola}\n\n{p}" if cola else p
    if actual:
        fragmentos.append(actual)
    return fragmentos


# ---------------------------------------------------------------------------
# 3. Embeddings: texto -> vector de números
# ---------------------------------------------------------------------------
def embeber(textos: list[str], es_consulta: bool = False) -> list[list[float]]:
    prefijo = PREFIJO_CONSULTA if es_consulta else PREFIJO_DOC
    respuesta = ollama.embed(model=MODELO_EMBEDDINGS, input=[prefijo + t for t in textos])
    return respuesta["embeddings"]


# ---------------------------------------------------------------------------
# 4. Base vectorial (Chroma, guardada en disco en ./chroma_db)
# ---------------------------------------------------------------------------
def abrir_coleccion(reiniciar: bool = False):
    cliente = chromadb.PersistentClient(path=str(CARPETA_DB))
    if reiniciar and COLECCION in [c.name for c in cliente.list_collections()]:
        cliente.delete_collection(COLECCION)
    # "cosine": la distancia se mide por el ángulo entre vectores (0 = idénticos).
    return cliente.get_or_create_collection(
        COLECCION, configuration={"hnsw": {"space": "cosine"}}
    )


def indexar() -> None:
    docs = cargar_documentos(CARPETA_DOCS)
    if not docs:
        sys.exit(f"No hay archivos .md o .txt en {CARPETA_DOCS}")
    coleccion = abrir_coleccion(reiniciar=True)
    total = 0
    for nombre, texto in docs:
        fragmentos = fragmentar(texto)
        coleccion.add(
            ids=[f"{nombre}#{i}" for i in range(len(fragmentos))],
            documents=fragmentos,
            embeddings=embeber(fragmentos),
            metadatas=[{"fuente": nombre, "n": i} for i in range(len(fragmentos))],
        )
        print(f"  {nombre}: {len(fragmentos)} fragmentos")
        total += len(fragmentos)
    print(f"Listo: {total} fragmentos de {len(docs)} documentos en {CARPETA_DB}")


# ---------------------------------------------------------------------------
# 5. Recuperar los fragmentos más parecidos a la pregunta
# ---------------------------------------------------------------------------
def recuperar(pregunta: str, k: int = TOP_K) -> list[dict]:
    coleccion = abrir_coleccion()
    if coleccion.count() == 0:
        sys.exit("La base está vacía. Ejecuta primero: python rag.py indexar")
    r = coleccion.query(query_embeddings=embeber([pregunta], es_consulta=True), n_results=k)
    return [
        {"texto": t, "fuente": m["fuente"], "distancia": d}
        for t, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]


# ---------------------------------------------------------------------------
# 6. Prompt aumentado + generación
# ---------------------------------------------------------------------------
def construir_mensajes(pregunta: str, fragmentos: list[dict]) -> list[dict]:
    contexto = "\n\n---\n\n".join(f"[{f['fuente']}]\n{f['texto']}" for f in fragmentos)
    return [
        {"role": "system", "content": INSTRUCCIONES},
        {"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"},
    ]


def responder(pregunta: str, k: int = TOP_K, ver_contexto: bool = False, sin_rag: bool = False) -> None:
    if sin_rag:
        mensajes = [{"role": "user", "content": pregunta}]
    else:
        fragmentos = recuperar(pregunta, k)
        if ver_contexto:
            print("\n=== Fragmentos recuperados ===")
            for f in fragmentos:
                print(f"\n[{f['fuente']}] distancia={f['distancia']:.3f}\n{f['texto']}")
            print("\n=== Respuesta ===")
        mensajes = construir_mensajes(pregunta, fragmentos)

    for trozo in ollama.chat(model=MODELO_CHAT, messages=mensajes, stream=True):
        print(trozo["message"]["content"], end="", flush=True)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG local con Ollama y Chroma")
    sub = parser.add_subparsers(dest="comando", required=True)
    sub.add_parser("indexar", help="Lee ./documentos y crea la base vectorial")
    p = sub.add_parser("preguntar", help="Hace una pregunta")
    p.add_argument("pregunta")
    p.add_argument("--k", type=int, default=TOP_K, help="Fragmentos a recuperar")
    p.add_argument("--ver-contexto", action="store_true", help="Muestra los fragmentos recuperados")
    p.add_argument("--sin-rag", action="store_true", help="Pregunta sin contexto, para comparar")
    c = sub.add_parser("chat", help="Modo conversación")
    c.add_argument("--ver-contexto", action="store_true")
    args = parser.parse_args()

    if args.comando == "indexar":
        indexar()
    elif args.comando == "preguntar":
        responder(args.pregunta, args.k, args.ver_contexto, args.sin_rag)
    else:
        print("Escribe tu pregunta ('salir' para terminar).")
        while (pregunta := input("\n> ").strip()).lower() not in ("salir", "exit", "q"):
            if pregunta:
                responder(pregunta, ver_contexto=args.ver_contexto)


if __name__ == "__main__":
    main()
