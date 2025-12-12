from sentence_transformers import SentenceTransformer
import numpy as np
import umap
import plotly.graph_objects as go
# from torch import values_copy

# model we are using for embeddings
model = SentenceTransformer("all-mpnet-base-v2")
query = "Is there some kind of bee or wasp creature in the story?"


def loadBook(path="book.txt"):
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def chunckBook(text, maxChars=500):
    # creates chunks at around 500 characters per chunck
    # if adding a new line goes over maxChars, we make a new
    # chunck and add that line
    chunks = []
    current = []
    for line in text.split("\n"):
        if len(" ".join(current)) + len(line) < maxChars:
            current.append(line)
        else:
            chunks.append(" ".join(current).strip())
            current = [line]
    if current:
        chunks.append(" ".join(current).strip())
    return chunks


def embedChunks(chunks):
    embeddedVectors = []
    statusBar = 0
    for c in chunks:
        print("Embedding chunck " + str(statusBar) + " out of " + str(len(chunks)))
        embeddedVectors.append(model.encode(c, convert_to_numpy=True))
        statusBar = statusBar + 1
    return np.vstack(embeddedVectors)


def normalize(vectors):
    normalizedVectors = []

    # calculates distance of each vector
    # norm = sqrt(a^2 + b^2 + c^2 ...) -> a,b,c are all individual values in the vector
    for vector in vectors:
        total = 0
        for val in vector:
            total += val * val
        norm = total**0.5

        # divide each component by the vectors norm
        vec = []
        for value in vector:
            vec.append(value / norm)

        normalizedVectors.append(vec)

    return normalizedVectors


def normalizedCosineSimilarity(vecA, vecB):
    total = 0
    for i in range(len(vecA)):
        total += vecA[i] * vecB[i]
    return total


def nMostSimilar(vectors, queryString, chunks, n=3):
    # convert query to embedding
    # normailze it
    # compute cosine similarity with all vectors
    # return the top n most similar vectors
    # print out the plain-text chunks that correspond to those vectors
    queryVector = model.encode(queryString, convert_to_numpy=True)
    nomralizedQueryVector = queryVector / np.linalg.norm(queryVector)
    scores = []
    for i in range(len(vectors)):
        similarity = normalizedCosineSimilarity(nomralizedQueryVector, vectors[i])
        scores.append((i, similarity))
    scores.sort(key=lambda x: x[1], reverse=True)

    mostSimilar = []
    for i in range(n):
        mostSimilar.append(scores[i])
    print("Top " + str(n) + " most similar chunks:")
    for index, score in mostSimilar:
        print("Chunk index: " + str(index) + " with similarity score: " + str(score))
        print("Chunk text: " + chunks[index])
        print("-----")
    return mostSimilar


def instantiateEmbeddingsFromChunks(chunks_):
    print("Creating embeddings from chunks...")
    chunks = chunks_
    numpyEmbeddedVectors = embedChunks(chunks)
    print(numpyEmbeddedVectors)

    # normalizing vectors to have length = 1 for all

    normVectors = normalize(numpyEmbeddedVectors)
    print(normVectors)

    # saves to an .npy file that is an optimized file for saving vectors with numpy
    np.save("bookEmbeddings.npy", numpyEmbeddedVectors)
    print("Saved embeddings to .npy file")


def plotting3D(embeddings):
    print("Reducing 768 dimensional -> 3 dimensional with UMAP")
    reduced = umap.UMAP(n_components=3, random_state=42, n_neighbors=15, min_dist=0.1)
    coords3D = reduced.fit_transform(embeddings)

    # calculate similarity scores for graph coloring
    # calculates sim scores against the query

    queryVector = model.encode(query, convert_to_numpy=True)
    normQuery = queryVector / np.linalg.norm(queryVector)

    similarityScores = []
    for embedding in embeddings:
        normalized_emb = embedding / np.linalg.norm(embedding)
        score = normalizedCosineSimilarity(normQuery, normalized_emb)
        similarityScores.append(score)

    similarityScores = np.array(similarityScores)

    print("Printing 3D Plot")

    figure = go.Figure(
        data=[
            go.Scatter3d(
                x=coords3D[:, 0],
                y=coords3D[:, 1],
                z=coords3D[:, 2],
                mode="markers",
                marker=dict(
                    size=5,
                    color=similarityScores,
                    colorscale="RdYlBu_r",
                    showscale=True,
                    colorbar=dict(title="Similarity"),
                    opacity=0.8,
                ),
            )
        ]
    )

    figure.update_layout(
        title="3D UMAP Reduction of Book Chunk Similarity",
        scene=dict(xaxis_title="UMAP 1", yaxis_title="UMAP 2", zaxis_title="UMAP 3"),
    )
    figure.show()


def main():
    hungerGames = loadBook("book.txt")
    chunks = chunckBook(hungerGames)

    # instantiateEmbeddingsFromChunks(chunks)# Comment out if embeddings already created

    vectors = np.load("bookEmbeddings.npy")

    # 3D UMAP reduction projection with similarity coloring
    plotting3D(vectors)

    print("Query: " + query)
    nMostSimilar(vectors, query, chunks, n=3)


if __name__ == "__main__":
    main()
