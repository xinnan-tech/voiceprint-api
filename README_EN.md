# 3D-Speaker Voiceprint Recognition API

[简体中文](README.md) | [English](README_EN.md) | [Tiếng Việt](README_VI.md)

A voiceprint (speaker) recognition service based on the 3D-Speaker model, providing voiceprint registration, identification, and deletion.

Currently used for speaker identification in xiaozhi — see [xiaozhi-esp32-server](https://github.com/xinnan-tech/xiaozhi-esp32-server).

## 🛠️ Installation & Configuration

### 1. Install dependencies
```bash
conda remove -n voiceprint-api --all -y
conda create -n voiceprint-api python=3.10 -y
conda activate voiceprint-api
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

pip install -r requirements.txt
```

### 2. Database configuration
Create the MySQL database and table:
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

### 3. Configuration file
Copy `voiceprint.yaml` into the `data` directory and edit `data/.voiceprint.yaml`:
```yaml
mysql:
  host: "127.0.0.1"
  port: 3306
  user: "root"
  password: "your_password"
  database: "voiceprint_db"
```

> The `server.authorization` access token is generated automatically if left empty (or shorter than 32 characters). Keep the generated token safe.

## 🚀 Starting the service

### Development
```bash
python -m app.main
```

### Production
```bash
python start_server.py
```

## 📚 API Documentation

After starting the service, browse the API docs at:
- Swagger UI: http://localhost:8005/voiceprint/docs
- ReDoc: http://localhost:8005/voiceprint/redoc

### Endpoints
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/voiceprint/register` | Register a voiceprint (form: `speaker_id`, WAV `file`) |
| `POST` | `/voiceprint/identify` | Identify a speaker (form: `speaker_ids` comma-separated, WAV `file`) |
| `DELETE` | `/voiceprint/{speaker_id}` | Delete a voiceprint |
| `GET` | `/voiceprint/health?key=<token>` | Health check |

All endpoints except `/health` require the `Authorization` header with the access token. `/health` takes the token via the `key` query parameter.
