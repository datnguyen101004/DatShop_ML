from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv
from qdrant_client.models import PointStruct, VectorParams, Distance
import numpy as np
from qdrant_client.http.models import CountRequest

load_dotenv()

qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")

qdrant_client = QdrantClient(
    url=qdrant_url, 
    api_key=qdrant_api_key,
)

# create new collection
if not qdrant_client.collection_exists("clothes_collection"):
   qdrant_client.create_collection(
      collection_name="clothes_collection",
      vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
   )

# load features and file
features = np.load("features.npy")
filenames = np.load("filenames.npy")

# insert vector into collection
points = []
for idx, (vector, fname) in enumerate(zip(features, filenames)):
   points.append(
      PointStruct(
            id=idx,
            vector=vector.tolist(),
            payload={"filename": str(fname)}
      )
   )

qdrant_client.upsert(
   collection_name="clothes_collection",
   points=points
)

query_vector = np.random.rand(2048)
hits = qdrant_client.query_points(
   collection_name="clothes_collection",
   query=query_vector,
   limit=5  # Return 5 closest points
).points

# print(hits)

print("Top 5 closest images:")
for hit in hits:
   print(f"Image ID: {hit.id}, Score: {hit.score:.4f}, Filename: {hit.payload['filename']}")