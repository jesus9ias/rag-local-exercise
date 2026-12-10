# Guía: modelo de chat local en una laptop con RTX 3050 (4 GB)

## Resumen

Instala **Ollama**, usa la terminal (PowerShell) y, para resumir textos, empieza con **Gemma 4 E2B** en **Q4\_K\_M**, comparándolo con **Qwen3.5 4B**. Ambos deberían ir a unos 30 a 50 tokens por segundo en una RTX 3050 de laptop.

- **Herramienta:** Ollama (gratis, ligera, se usa desde la terminal y tiene una API local que reutiliza el proyecto RAG).
- **Modelos:** Gemma 4 E2B (ligero y bueno redactando resúmenes; deja memoria libre para textos largos), Qwen3.5 4B (el más listo que cabe) y Qwen3.5 9B solo como experimento de descarga parcial a RAM.
- **Cuantización:** Q4\_K\_M como base; sube a Q5/Q6/Q8 solo en modelos pequeños donde sobre memoria.
- **Para resumir:** para textos de unas 1 000 palabras basta el contexto de 4 096 tokens (caben hasta unas 2 500 palabras); solo baja la temperatura a 0.3. La sección "Resumir textos desde la terminal" lo deja listo en un modelo propio llamado `resumidor`.
- Las velocidades son **estimaciones** a partir del ancho de banda de la GPU, no mediciones.

## Equipo de referencia y supuestos

La guía se escribió para este escenario; ajusta lo que no aplique a tu equipo.

- NVIDIA RTX 3050 de 4 GB de VRAM y 16 GB de RAM.
- Windows 10 22H2 o Windows 11, con el controlador de NVIDIA actualizado (versión 551.61 o más nueva).
- Uso sobre todo en español y con textos cortos o medianos (no documentos enormes todavía).
- Gráficos híbridos: la pantalla la maneja el gráfico integrado de Intel y la RTX 3050 queda casi libre para el modelo.
- Los textos a resumir son archivos .txt o texto copiado. Los PDF y Word habría que convertirlos a texto primero.
- Los modelos se guardan en el disco C:. Si tienes un segundo disco, se puede cambiar.
- La laptop está conectada a la corriente al usarla: en batería la GPU baja mucho su rendimiento.

## Conceptos clave

Lo que decide si un modelo corre bien en tu laptop es cuánta memoria ocupa y dónde vive esa memoria.

**Parámetros.** Un modelo es una lista enorme de números (pesos). "4B" significa unos 4 mil millones de números. Más parámetros suele dar más conocimiento y mejor razonamiento, pero ocupa más memoria y va más lento.

**VRAM vs RAM.** La VRAM son los 4 GB de memoria propia de la RTX 3050; es rápida (unos 192 GB/s). La RAM son los 16 GB del sistema; es varias veces más lenta para esta tarea. Para generar cada palabra, el modelo tiene que leer casi todos sus pesos, así que la velocidad depende sobre todo de qué tan rápido se lee esa memoria.

**Cuantización.** Es guardar cada número con menos bits, como bajar la calidad de una foto para que pese menos. Originalmente cada peso usa 16 bits (2 bytes). Una cuantización de 4 bits ocupa cerca de la cuarta parte, con una pérdida de calidad pequeña.

$$
\text{Memoria aprox. (GB)} = \frac{\text{parámetros (miles de millones)} \times \text{bits por peso}}{8} + \text{caché de contexto} + 0.5
$$

Ejemplo: 4B en 16 bits = unos 8 GB (no cabe). En Q4\_K\_M (unos 4.8 bits por peso) = unos 2.4 GB más la caché: sí cabe.

**Nombres de cuantización.** El número tras la Q son los bits: Q4 = 4 bits, Q8 = 8 bits. "K" indica un método más inteligente que da más bits a las partes importantes, y la letra final es el tamaño de la variante (S pequeña, M mediana, L grande). Q4\_K\_M es el punto de equilibrio más usado: por debajo de Q4 (Q3, Q2) la calidad cae rápido, y por encima (Q5, Q6, Q8) mejora poco a cambio de bastante más memoria.

**GGUF.** Es el formato de archivo de los modelos cuantizados que usan Ollama y LM Studio (ambos se apoyan en el motor llama.cpp). Un archivo GGUF trae los pesos ya cuantizados.

**Contexto y caché KV.** El contexto es cuántos tokens recuerda el modelo en una conversación (un token es más o menos tres cuartos de palabra). Cada token del contexto ocupa memoria en la "caché KV". Un contexto de 4 000 tokens cuesta poco; uno de 128 000 puede ocupar 1 a 2 GB extra y sacar el modelo de la VRAM.

**Descarga parcial a CPU (offload).** Si el modelo no cabe entero en VRAM, la herramienta pone algunas capas en la GPU y el resto en la RAM, donde las calcula el procesador. Funciona, pero la parte en RAM frena todo: con la mitad del modelo fuera, la velocidad puede bajar 5 a 10 veces.

**Tokens por segundo.** La medida de velocidad. Leer cómodo es unos 5 a 8 tokens por segundo; por encima de 20 se siente instantáneo.

## Herramienta: Ollama (y LM Studio como alternativa)

Recomiendo Ollama porque es ligera, gratuita y expone una API local en `http://localhost:11434` que usa el proyecto RAG. LM Studio es mejor si quieres todo con clics.

|  | Ollama | LM Studio |
| --- | --- | --- |
| Forma de uso | Terminal (PowerShell), más una app sencilla de chat | App de escritorio con chat y buscador de modelos |
| Facilidad para empezar | Media: un par de comandos | Alta: todo con clics |
| Control de GPU | Automático; decide cuántas capas van a la GPU | Deslizador "GPU Offload" para elegir las capas a mano |
| Elegir cuantización | Por etiqueta del modelo (por ejemplo `:4b`, `-q8_0`) | Lista visual de archivos GGUF de Hugging Face |
| API para tus programas | Sólida, muy usada en tutoriales de RAG | Disponible, compatible con el formato de OpenAI |
| Consumo extra | Bajo | Algo mayor por la interfaz |
| Requisitos en Windows | Windows 10 22H2+, controlador NVIDIA 551.61+, 4 GB de disco más los modelos | Similar |

Puedes instalar ambas sin conflicto; solo cierra una cuando uses la otra para no repartir los 4 GB de VRAM entre las dos. Fuentes: [documentación de Ollama para Windows](https://docs.ollama.com/windows) y [comparativa de Digital Citizen](https://www.digitalcitizen.life/ollama-vs-lm-studio-on-windows-which-is-better-for-local-ai/).

## Modelos recomendados

Para resumir, empieza con Gemma 4 E2B y compáralo con Qwen3.5 4B usando el mismo texto; quédate con el que dé mejores resúmenes a una velocidad que te guste. Deja el 9B para ver en vivo qué pasa cuando un modelo no cabe.

| Modelo | Comando en Ollama | Cuantización | Descarga (GB) | Memoria en uso (GB) | Velocidad estimada (tokens/s) | Para qué |
| --- | --- | --- | --- | --- | --- | --- |
| [Qwen3.5 4B](https://ollama.com/library/qwen3.5) | `ollama run qwen3.5:4b` | Q4\_K\_M | 3.3 a 4.0 | \~3.4 (cabe en GPU) | 30 a 50 | El más capaz que cabe: razonamiento, programación, chat general |
| [Gemma 4 E2B](https://ollama.com/library/gemma4:e2b) | `ollama run gemma4:e2b` | Q4\_K\_M | \~4.6 | \~2 en GPU, parte en RAM | 30 a 50 | Redacción y resúmenes, muy ligero |
| [Qwen3.5 2B](https://ollama.com/library/qwen3.5) | `ollama run qwen3.5:2b` | Q4\_K\_M (o Q8 si quieres más calidad) | 2.7 a 3.1 | \~2.5 | 50 a 80 | Respuestas rápidas, pruebas, RAG ligero |
| [Qwen3.5 9B](https://ollama.com/library/qwen3.5) (experimento) | `ollama run qwen3.5:9b` | Q4\_K\_M | 6.6 a 7.6 | \~6.6: mitad GPU, mitad RAM | 4 a 8 | Ver la descarga parcial en acción; más listo pero lento |

Cómo leer la tabla:

- **Velocidad:** son estimaciones. [llmrun.dev](https://llmrun.dev/gpu/rtx-3050-laptop) estima 50.7 tokens/s para Qwen3.5 4B en esta GPU; bajo el rango porque en laptop la GPU suele ir con límite de energía. Mídelo en la sección de pruebas.
- **Descarga mayor que la memoria:** los Qwen3.5 y Gemma 4 traen también un módulo de visión (pueden leer imágenes). Gemma 4 E2B usa "embeddings por capa" que pueden quedarse en RAM sin frenar mucho, por eso ocupa poca VRAM aunque el archivo pese más.
- **Modo de pensamiento:** Qwen3.5 puede "pensar en voz alta" antes de responder. Mejora problemas difíciles pero gasta muchos tokens y tiempo; para chat normal apágalo (ver la sección de pruebas). [Artificial Analysis](https://artificialanalysis.ai/articles/qwen3-5-small-models) señala que estos modelos generan muchos tokens al razonar.
- **Por qué no un 7B u 8B clásico:** a Q4\_K\_M necesitan unos 5 a 8 GB contando la caché, así que quedan a medias en RAM y bajan a 4 o 5 tokens/s ([MayhemCode](https://www.mayhemcode.com/2026/06/best-local-llms-for-4gb-6gb-and-8gb.html)). Hoy un 4B moderno rinde parecido o mejor: Qwen3.5 4B supera a varios modelos de 7B a 9B en el índice de Artificial Analysis.
- **Licencias:** Qwen3.5 es Apache 2.0 (uso libre, incluso comercial).

## Instalación paso a paso en Windows

Toma unos 15 minutos más el tiempo de descarga del modelo (3 a 4 GB).

1. **Actualiza el controlador de NVIDIA.** Abre la app de NVIDIA (o GeForce Experience) y busca actualizaciones del controlador. Necesitas la versión 551.61 o más nueva. Para ver la actual, abre PowerShell y escribe `nvidia-smi`; arriba aparece "Driver Version".
2. **Conecta la laptop a la corriente** y elige el perfil de alto rendimiento en la utilidad del fabricante (por ejemplo MSI Center). En batería la GPU rinde mucho menos.
3. **(Opcional) Elige dónde guardar los modelos.** Por defecto van a `C:\Users\<tu usuario>\.ollama`. Para otro disco, busca "variables de entorno" en Windows, entra a "Editar las variables de entorno de tu cuenta" y crea `OLLAMA_MODELS` con la carpeta que quieras (por ejemplo `D:\modelos-ia`).
4. **Descarga Ollama** desde [ollama.com/download](https://ollama.com/download) y ejecuta `OllamaSetup.exe`. No pide permisos de administrador. Al terminar, Ollama queda corriendo en segundo plano (verás su icono junto al reloj).
5. **Comprueba la instalación.** Abre una PowerShell nueva y escribe `ollama --version`.
6. **Descarga y abre tu primer modelo:** `ollama run qwen3.5:4b`. La primera vez descarga el archivo; después abre un chat en la terminal. Escribe tu mensaje y pulsa Enter. Para salir, escribe `/bye`.
7. **Prueba los demás:** `ollama run gemma4:e2b` y `ollama run qwen3.5:2b`. Para ver lo que tienes descargado, `ollama list`; para borrar uno, `ollama rm <nombre>`.

Truco de terminal: en PowerShell, la flecha hacia arriba repite el último comando, y `cd` seguido de una carpeta (por ejemplo `cd $HOME\Documents`) te mueve a donde tienes tus textos.

## Cómo probarlo y medirlo

La prueba tiene tres partes: ver la velocidad real, confirmar que el modelo está en la GPU y comparar la calidad con las mismas preguntas.

**1. Velocidad.** Abre el modelo con `ollama run qwen3.5:4b --verbose`. Después de cada respuesta Ollama imprime estadísticas; la línea `eval rate` son los tokens por segundo de generación. `prompt eval rate` es qué tan rápido "lee" tu pregunta.

**2. ¿Está en la GPU?** Con el modelo abierto, en otra PowerShell escribe `ollama ps`. La columna PROCESSOR debe decir `100% GPU`. Si dice algo como `48%/52% CPU/GPU`, parte del modelo está en RAM y por eso irá más lento. También puedes abrir el Administrador de tareas, pestaña Rendimiento, GPU 1 (NVIDIA), y ver la "Memoria de GPU dedicada".

**3. Pensamiento y contexto.** Dentro del chat:

- `/set nothink` apaga el modo de pensamiento (respuestas directas y rápidas); `/set think` lo vuelve a encender. También puedes abrir con `ollama run qwen3.5:4b --think=false`.
- `/set parameter num_ctx 8192` sube el contexto a 8 000 tokens. Ollama usa 4 096 por defecto. Súbelo solo si lo necesitas y revisa `ollama ps` después: si deja de decir 100% GPU, bájalo.

**4. Preguntas de prueba.** Usa las mismas en cada modelo para comparar:

1. "Explícame qué es la cuantización de modelos de IA como si tuviera 15 años, en 5 líneas." (claridad en español)
2. "Un tren sale a las 14:35 y tarda 2 h 50 min. ¿A qué hora llega? Explica el cálculo." (razonamiento simple)
3. "Escribe una función en Python que cuente las palabras de un texto y devuelva las 5 más frecuentes." (programación)
4. "Resume en 3 viñetas este párrafo: …" (pega un texto tuyo; resumen)
5. "¿Quién ganó el último Mundial de fútbol?" (para ver la fecha de corte y si inventa datos)

**Tabla para tus resultados:**

| Modelo | eval rate (tokens/s) | PROCESSOR en ollama ps | Calidad en español (1 a 5) | Notas |
| --- | --- | --- | --- | --- |
| qwen3.5:4b |  |  |  |  |
| gemma4:e2b |  |  |  |  |
| qwen3.5:2b |  |  |  |  |
| qwen3.5:9b |  |  |  |  |

## Resumir textos desde la terminal

Crea un modelo propio llamado `resumidor` con contexto fijo de 4 096 tokens y menos "creatividad", y pásale tus archivos de texto desde PowerShell.

**Por qué importa el contexto.** Todo el texto que quieres resumir tiene que caber en el contexto del modelo, junto con la respuesta. En español, una palabra son unos 1.3 a 1.5 tokens. Con el contexto por defecto de Ollama (4 096 tokens) caben unas 2 500 palabras; con 8 192, unas 5 000 (de 10 a 12 páginas). Si el texto es más largo, Ollama recorta parte de él sin avisar claramente y el resumen sale incompleto.

**Por qué bajar la temperatura.** La temperatura controla qué tan arriesgadas son las palabras que elige el modelo. Para resumir conviene baja (0.2 a 0.3): el resumen se pega más al texto e inventa menos.

**Paso 1: crea el archivo Modelfile.** Un Modelfile es una receta que parte de un modelo descargado y le cambia ajustes. Crea una carpeta, por ejemplo `C:\Users\<tu usuario>\resumidor`, y dentro un archivo de texto llamado `Modelfile` (sin extensión) con esto:

```
FROM gemma4:e2b
PARAMETER num_ctx 4096
PARAMETER temperature 0.3
SYSTEM """Eres un asistente que resume textos en español. Usa solo la información del texto. No inventes datos. Si algo no está claro en el texto, dilo."""
```

**Paso 2: créalo en Ollama.** En PowerShell, dentro de esa carpeta: `ollama create resumidor -f Modelfile`. No descarga nada nuevo; reutiliza Gemma 4 E2B con tus ajustes.

**Paso 3: resume un archivo.** Guarda tu texto como `texto.txt` y ejecuta:

```powershell
$texto = Get-Content .\texto.txt -Raw -Encoding UTF8
ollama run resumidor "Resume el siguiente texto en 5 viñetas y una frase final con la idea principal: $texto"
```

`-Encoding UTF8` evita que se rompan los acentos y la ñ. Para guardar el resumen en un archivo, añade al final `| Out-File resumen.txt -Encoding utf8`.

**Paso 4: revisa que siga en la GPU.** Corre `ollama ps`; debe decir `100% GPU`. Textos de unas 1 000 palabras usan cerca de 2 000 tokens contando instrucciones y respuesta, así que 4 096 sobra. Si resumes textos de más de 2 500 palabras, cambia a `num_ctx 8192` en el Modelfile, repite el paso 2 y vuelve a revisar `ollama ps`.

**Paso 5: compara con Qwen3.5 4B.** Copia el Modelfile, cambia la primera línea por `FROM qwen3.5:4b`, crea `resumidor-qwen` y resume el mismo texto. Para que Qwen no se ponga a "pensar" en voz alta, ábrelo con `--think=false`. Con 4 096 de contexto, Qwen3.5 4B debería caber entero en la GPU.

**Textos más largos que el contexto.** Divídelos en partes de unas 3 000 palabras, resume cada parte y luego pide un resumen de los resúmenes. Esta técnica de "dividir y combinar" es el primer paso hacia RAG (ver el [tutorial de RAG](tutorial-rag.md)).

**Cómo juzgar un resumen.** Revisa tres cosas: que no aparezcan datos que no estén en el texto, que no falte la idea principal y que respete la longitud que pediste. Anota lo que veas en la columna "Notas" de la tabla de resultados.

## Problemas comunes y siguiente paso

| Síntoma | Causa probable | Qué hacer |
| --- | --- | --- |
| `ollama ps` dice 100% CPU | Controlador viejo u Ollama no ve la RTX | Actualiza el controlador NVIDIA, reinicia Ollama desde el icono junto al reloj |
| Va lento aunque el modelo es pequeño | Laptop en batería o en modo ahorro | Conecta la corriente y usa el perfil de alto rendimiento |
| Se ve un reparto CPU/GPU en un modelo de 4B | Contexto demasiado grande o LM Studio abierto a la vez | Baja `num_ctx` a 4096 y cierra la otra app |
| Respuestas larguísimas antes de contestar | Modo de pensamiento activo | `/set nothink` |
| Errores raros con Vulkan o la GPU integrada | Gráficos híbridos | Variable `OLLAMA_VULKAN=0` para que use solo CUDA de NVIDIA |
| Se acaba el disco | Muchos modelos descargados | `ollama list` y `ollama rm <nombre>` |

**Siguiente paso: RAG.** Cuando tengas un modelo corriendo, el siguiente concepto es RAG (generación aumentada por recuperación): darle al modelo trozos de tus propios documentos para que responda con ellos. Para eso se usa la API de Ollama y un modelo de embeddings pequeño, que también cabe en la GPU junto a Qwen3.5 2B o 4B. Sigue con el [tutorial de RAG](tutorial-rag.md).

## Fuentes

Consultadas el 8 de diciembre de 2026.

- [Ollama: instalación en Windows](https://docs.ollama.com/windows): requisitos, controlador 551.61, `OLLAMA_MODELS`.
- [Ollama: modo de pensamiento](https://docs.ollama.com/capabilities/thinking)
- [Ollama: biblioteca Qwen3.5](https://ollama.com/library/qwen3.5): etiquetas y tamaños de descarga.
- [Ollama: Gemma 4 E2B](https://ollama.com/library/gemma4:e2b): cuantización Q4\_K\_M y contexto de 128K.
- [Artificial Analysis: modelos pequeños de Qwen3.5](https://artificialanalysis.ai/articles/qwen3-5-small-models): comparación de inteligencia y licencia.
- [llmrun.dev: RTX 3050 Laptop](https://llmrun.dev/gpu/rtx-3050-laptop): ancho de banda de 192 GB/s y velocidades estimadas.
- [Botmonster: Gemma 4 en Ollama](https://botmonster.com/ai/run-gemma-4-locally-ollama-all-model-sizes-compared/): memoria necesaria de E2B y E4B.
- [MayhemCode: modelos para 4, 6 y 8 GB](https://www.mayhemcode.com/2026/06/best-local-llms-for-4gb-6gb-and-8gb.html)
- [LMSA: IA local con 4 GB de VRAM](https://lmsa.app/blog/running-local-ai-on-a-4gb-vram-gpu-in-2026-the-real-world-guide-that-actually-works/): contexto y descarga parcial.
- [LLM Hardware: Ollama en Windows](https://llmhardware.io/guides/ollama-windows-setup): `ollama ps`, `num_ctx` y gráficos híbridos.
- [Digital Citizen: Ollama vs LM Studio](https://www.digitalcitizen.life/ollama-vs-lm-studio-on-windows-which-is-better-for-local-ai/)
