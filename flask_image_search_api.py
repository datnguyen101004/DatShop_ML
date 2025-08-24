from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import ResNet50
import numpy as np
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import base64
from io import BytesIO
from PIL import Image
import tempfile

# Load environment variables
load_dotenv('local.env')

# Disable CUDA để dùng CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

class ImageSearchEngine:
    def __init__(self):
        # Initialize ResNet50 model
        self.base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
        
        # Initialize Qdrant client
        self.qdrant_url = os.getenv("QDRANT_URL")
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY")
        self.collection_name = "clothes_collection"
        
        self.qdrant_client = QdrantClient(
            url=self.qdrant_url, 
            api_key=self.qdrant_api_key,
        )
        
        # Create collection if not exists
        self._setup_collection()
    
    def _setup_collection(self):
        """Setup Qdrant collection if not exists"""
        if not self.qdrant_client.collection_exists(self.collection_name):
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
            )
    
    def extract_features(self, img_path):
        """Extract features from image using ResNet50"""
        img = image.load_img(img_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        features = self.base_model.predict(x, verbose=0)
        return features[0]
    
    def extract_features_from_base64(self, base64_string):
        """Extract features from base64 encoded image"""
        # Decode base64 image
        image_data = base64.b64decode(base64_string)
        img = Image.open(BytesIO(image_data))
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
            img.save(temp_file.name)
            features = self.extract_features(temp_file.name)
            os.unlink(temp_file.name)  # Delete temp file
        
        return features
    
    def search_similar_images(self, query_vector, limit=5):
        """Search for similar images in Qdrant"""
        hits = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            limit=limit
        ).points
        
        results = []
        for hit in hits:
            results.append({
                "id": hit.id,
                "score": float(hit.score),
                "filename": hit.payload['filename']
            })
        
        return results
    
    def upload_features_to_qdrant(self, features, filenames):
        """Upload features directly to Qdrant without saving to file"""
        try:
            # Create points for Qdrant
            points = []
            for idx, (vector, fname) in enumerate(zip(features, filenames)):
                points.append(
                    PointStruct(
                        id=idx,
                        vector=vector.tolist(),
                        payload={"filename": str(fname)}
                    )
                )
            
            # Upload to Qdrant
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            return {"success": True, "message": f"Uploaded {len(points)} images to Qdrant"}
        
        except Exception as e:
            return {"success": False, "error": str(e)}

# Initialize search engine
search_engine = ImageSearchEngine()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "message": "Image search API is running"})

@app.route('/search/upload', methods=['POST'])
def search_by_upload():
    """Search similar images by uploading an image file"""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Get search limit from query params
        limit = request.args.get('limit', 5, type=int)
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
            file.save(temp_file.name)
            
            # Extract features
            query_features = search_engine.extract_features(temp_file.name)
            
            # Clean up temp file
            os.unlink(temp_file.name)
        
        # Search similar images
        results = search_engine.search_similar_images(query_features, limit)
        
        return jsonify({
            "success": True,
            "query_info": {
                "filename": file.filename,
                "feature_vector_size": len(query_features)
            },
            "results": results,
            "total_results": len(results)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/search/base64', methods=['POST'])
def search_by_base64():
    """Search similar images by base64 encoded image"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({"error": "No base64 image data provided"}), 400
        
        base64_string = data['image']
        limit = data.get('limit', 5)
        
        # Extract features from base64 image
        query_features = search_engine.extract_features_from_base64(base64_string)
        
        # Search similar images
        results = search_engine.search_similar_images(query_features, limit)
        
        return jsonify({
            "success": True,
            "query_info": {
                "feature_vector_size": len(query_features)
            },
            "results": results,
            "total_results": len(results)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/process-and-upload-dataset', methods=['POST'])
def process_and_upload_dataset():
    """Process images in dataset folder, extract features and upload directly to Qdrant"""
    try:
        data = request.get_json() or {}
        dataset_path = data.get('dataset_path', 'dataset/clothes/Clothes_Dataset/Polo')
        
        if not os.path.exists(dataset_path):
            return jsonify({"error": f"Dataset path {dataset_path} does not exist"}), 400
        
        features = []
        filenames = []
        processed_count = 0
        
        # Process all images in the dataset folder
        for fname in os.listdir(dataset_path):
            file_path = os.path.join(dataset_path, fname)
            
            # Check if it's an image file
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                try:
                    feat = search_engine.extract_features(file_path)
                    features.append(feat)
                    filenames.append(fname)
                    processed_count += 1
                except Exception as img_error:
                    print(f"Error processing {fname}: {img_error}")
                    continue
        
        if processed_count == 0:
            return jsonify({"error": "No valid images found in dataset"}), 400
        
        # Upload directly to Qdrant
        upload_result = search_engine.upload_features_to_qdrant(features, filenames)
        
        if not upload_result['success']:
            return jsonify(upload_result), 500
        
        return jsonify({
            "success": True,
            "message": f"Processed and uploaded {processed_count} images to Qdrant",
            "dataset_path": dataset_path,
            "feature_vector_size": len(features[0]),
            "upload_result": upload_result['message']
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/collection/info', methods=['GET'])
def collection_info():
    """Get information about the Qdrant collection"""
    try:
        collection_info = search_engine.qdrant_client.get_collection(search_engine.collection_name)
        
        # Get count of points in collection
        count_result = search_engine.qdrant_client.count(
            collection_name=search_engine.collection_name
        )
        
        return jsonify({
            "collection_name": search_engine.collection_name,
            "vector_size": collection_info.config.params.vectors.size,
            "distance_metric": collection_info.config.params.vectors.distance.value,
            "total_images": count_result.count
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/process-dataset', methods=['POST'])
def process_dataset():
    """Process images in dataset folder and extract features (for testing/validation only)"""
    try:
        data = request.get_json() or {}
        dataset_path = data.get('dataset_path', 'dataset/clothes/Clothes_Dataset/Polo')
        
        if not os.path.exists(dataset_path):
            return jsonify({"error": f"Dataset path {dataset_path} does not exist"}), 400
        
        features = []
        filenames = []
        processed_count = 0
        
        # Process all images in the dataset folder
        for fname in os.listdir(dataset_path):
            file_path = os.path.join(dataset_path, fname)
            
            # Check if it's an image file
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                try:
                    feat = search_engine.extract_features(file_path)
                    features.append(feat)
                    filenames.append(fname)
                    processed_count += 1
                except Exception as img_error:
                    print(f"Error processing {fname}: {img_error}")
                    continue
        
        if processed_count == 0:
            return jsonify({"error": "No valid images found in dataset"}), 400
        
        return jsonify({
            "success": True,
            "message": f"Processed {processed_count} images (features not saved)",
            "dataset_path": dataset_path,
            "feature_vector_size": len(features[0]),
            "note": "Use /process-and-upload-dataset to upload directly to Qdrant"
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Starting Image Search API...")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Collection name: {search_engine.collection_name}")
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)
