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