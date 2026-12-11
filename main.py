from encoder import extract_embedding

embedding = extract_embedding("jab.mp4")

print(embedding.shape)
print(embedding)