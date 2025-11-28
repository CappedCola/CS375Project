from sentence_transformers import SentenceTransformer
import numpy as np
from torch import values_copy

# model we are using for embeddings
model = SentenceTransformer("all-mpnet-base-v2")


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


def main():
    hungerGames = loadBook("book.txt")
    chuncks = chunckBook(hungerGames)

    numpyEmbeddedVector = embedChunks(chuncks)
    print(numpyEmbeddedVector)

    # normalizing vectors to have length = 1 for all

    normVector = normalize(numpyEmbeddedVector)
    print(normVector)

    # saves to an .npy file that is an optimized file for saving vectors with numpy
    np.save("bookEmbeddings.npy", numpyEmbeddedVector)
    print("Saved embeddings to .npy file")


if __name__ == "__main__":
    main()
