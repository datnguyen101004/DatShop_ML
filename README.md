# Image Search API với Flask, CNN Pretrained và Qdrant

API tìm kiếm hình ảnh tương tự sử dụng ResNet50 pretrained và Qdrant vector database.

## Tính năng

- **Trích xuất đặc trưng**: Sử dụng ResNet50 pretrained để trích xuất features vector 2048 chiều
- **Tìm kiếm tương tự**: Sử dụng Qdrant để tìm kiếm hình ảnh tương tự dựa trên cosine similarity
- **Upload hình ảnh**: Hỗ trợ upload file hoặc base64 để tìm kiếm
- **Xử lý dataset**: Tự động xử lý folder chứa hình ảnh và trích xuất features

## Cài đặt

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Cấu hình Qdrant

Tạo file `local.env` với thông tin Qdrant của bạn:

```
QDRANT_URL=https://your-qdrant-cluster.aws.cloud.qdrant.io
QDRANT_API_KEY=your_api_key_here
QDRANT_CLUSTER_ID=your_cluster_id
```

### 3. Chuẩn bị dữ liệu

Nếu bạn có sẵn dataset, hãy đặt trong folder `dataset/` hoặc chỉ định đường dẫn khác.

## Chạy API

```bash
python flask_image_search_api.py
```

API sẽ chạy tại: http://localhost:5000

## API Endpoints

### 1. Health Check
```
GET /health
```

### 2. Thông tin Collection
```
GET /collection/info
```

### 3. Xử lý và Upload Dataset lên Qdrant
```
POST /process-and-upload-dataset
Content-Type: application/json

{
    "dataset_path": "dataset/clothes/Clothes_Dataset/Polo"
}
```

### 4. Xử lý Dataset (chỉ để test)
```
POST /process-dataset
Content-Type: application/json

{
    "dataset_path": "dataset/clothes/Clothes_Dataset/Polo"
}
```

### 5. Tìm kiếm bằng Upload File
```
POST /search/upload
Content-Type: multipart/form-data

Form data:
- image: file upload
- limit: số lượng kết quả (optional, default=5)
```

### 6. Tìm kiếm bằng Base64
```
POST /search/base64
Content-Type: application/json

{
    "image": "base64_encoded_image_string",
    "limit": 5
}
```

## Workflow sử dụng

### 1. Lần đầu sử dụng với dataset mới:

1. **Xử lý và upload dataset trực tiếp**: 
   ```bash
   curl -X POST http://localhost:5000/process-and-upload-dataset \
   -H "Content-Type: application/json" \
   -d '{"dataset_path": "dataset/clothes/Clothes_Dataset/Polo"}'
   ```

### 2. Tìm kiếm hình ảnh:

**Upload file:**
```bash
curl -X POST http://localhost:5000/search/upload \
-F "image=@path/to/your/image.jpg" \
-F "limit=5"
```

**Base64:**
```bash
curl -X POST http://localhost:5000/search/base64 \
-H "Content-Type: application/json" \
-d '{"image": "base64_string_here", "limit": 5}'
```

## Test API

Sử dụng script test:

```bash
python test_api.py
```

## Cấu trúc Response

### Search Response:
```json
{
    "success": true,
    "query_info": {
        "filename": "test.jpg",
        "feature_vector_size": 2048
    },
    "results": [
        {
            "id": 0,
            "score": 0.9876,
            "filename": "similar_image_1.jpg"
        },
        {
            "id": 1,
            "score": 0.9654,
            "filename": "similar_image_2.jpg"
        }
    ],
    "total_results": 2
}
```

## Lưu ý

- API sử dụng CPU (CUDA_VISIBLE_DEVICES="-1") để tránh conflict GPU
- ResNet50 model sẽ được tải xuống tự động lần đầu chạy (~100MB)
- Features vector có kích thước 2048 chiều
- Qdrant collection sử dụng cosine similarity

## Troubleshooting

1. **Lỗi import**: Kiểm tra đã cài đặt đủ dependencies
2. **Lỗi Qdrant**: Kiểm tra kết nối và API key trong file `.env`
3. **Lỗi tensorflow**: Có thể cần cài phiên bản tương thích với Python version
