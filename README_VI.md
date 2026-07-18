# API Nhận diện Giọng nói 3D-Speaker

[简体中文](README.md) | [English](README_EN.md) | [Tiếng Việt](README_VI.md)

Dịch vụ nhận diện giọng nói (voiceprint / speaker recognition) dựa trên mô hình 3D-Speaker, cung cấp các chức năng đăng ký, nhận diện và xóa giọng nói.

Hiện được dùng để nhận diện người nói cho xiaozhi — xem [xiaozhi-esp32-server](https://github.com/xinnan-tech/xiaozhi-esp32-server).

## 🛠️ Cài đặt & Cấu hình

### 1. Cài đặt phụ thuộc
```bash
conda remove -n voiceprint-api --all -y
conda create -n voiceprint-api python=3.10 -y
conda activate voiceprint-api
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

pip install -r requirements.txt
```

### 2. Cấu hình cơ sở dữ liệu
Tạo database và bảng MySQL:
```sql
CREATE DATABASE voiceprint_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE voiceprint_db;

CREATE TABLE voiceprints (
    id INT AUTO_INCREMENT PRIMARY KEY,
    speaker_id VARCHAR(255) NOT NULL UNIQUE,
    feature_vector LONGBLOB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_speaker_id (speaker_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
```

### 3. Tệp cấu hình
Sao chép `voiceprint.yaml` vào thư mục `data` và chỉnh sửa `data/.voiceprint.yaml`:
```yaml
mysql:
  host: "127.0.0.1"
  port: 3306
  user: "root"
  password: "your_password"
  database: "voiceprint_db"
```

> Token truy cập `server.authorization` sẽ được sinh tự động nếu để trống (hoặc ngắn hơn 32 ký tự). Hãy lưu giữ token này cẩn thận.

## 🚀 Khởi động dịch vụ

### Môi trường phát triển
```bash
python -m app.main
```

### Môi trường production
```bash
python start_server.py
```

## 📚 Tài liệu API

Sau khi khởi động, truy cập tài liệu API tại:
- Swagger UI: http://localhost:8005/voiceprint/docs
- ReDoc: http://localhost:8005/voiceprint/redoc

### Các endpoint
| Phương thức | Đường dẫn | Mô tả |
| --- | --- | --- |
| `POST` | `/voiceprint/register` | Đăng ký giọng nói (form: `speaker_id`, tệp WAV `file`) |
| `POST` | `/voiceprint/identify` | Nhận diện người nói (form: `speaker_ids` ngăn cách bằng dấu phẩy, tệp WAV `file`) |
| `DELETE` | `/voiceprint/{speaker_id}` | Xóa giọng nói |
| `GET` | `/voiceprint/health?key=<token>` | Kiểm tra tình trạng dịch vụ |

Tất cả endpoint (trừ `/health`) yêu cầu header `Authorization` chứa token truy cập. Riêng `/health` nhận token qua tham số query `key`.
