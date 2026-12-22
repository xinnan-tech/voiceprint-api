import os
import yaml
import uuid
import logging
from typing import Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


def _to_bool(value: Any) -> bool:
    """将配置值转换为布尔值。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "on"}


class Settings:
    """应用配置管理类"""

    def __init__(self):
        self._config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """
        加载配置文件，优先读取环境变量（适合Docker部署），否则读取本地yaml。
        如果authorization不足32位或为空，自动生成UUID并更新配置文件。
        """
        config_path = Path("data/.voiceprint.yaml")
        if not config_path.exists():
            config = {}
        else:
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)

        # 设置日志级别，优先环境变量
        logging_level = os.environ.get("LOGGING_LEVEL", config.get("logging", {}).get("level", "INFO"))
        logging_level = logging_level.upper()

        if logging_level not in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            logger.warning(f"无效的日志级别: {logging_level}，默认使用INFO")
            logging_level = "INFO"

        logging_dir = os.environ.get("LOGGING_DIR", config.get("logging", {}).get("path", "logs"))

        config["logging"] = {
            **config.get("logging", {}),
            "level": logging_level,
            "path": logging_dir,
        }

        # 检查authorization字段
        if "server" not in config:
            config["server"] = {}

        listen_port = os.environ.get("LISTEN_PORT", config["server"].get("port", 8005))
        config["server"]["port"] = int(listen_port)

        # 获取认证
        authorization = os.environ.get(
            "ACCESS_APIKEY", config["server"].get("authorization", "")
        )

        # 设置数据库类型
        database_type = os.environ.get("DATABASE_TYPE", 
            config.get("database", {}).get("type", "postgresql")
        ).lower()

        database_pool_size = os.environ.get(
            "DATABASE_POOL_SIZE", config.get("database", {}).get("pool_size", 5)
        )
        database_max_overflow = os.environ.get(
            "DATABASE_MAX_OVERFLOW", config.get("database", {}).get("max_overflow", 10)
        )
        database_echo = os.environ.get(
            "DATABASE_ECHO", config.get("database", {}).get("echo", False)
        )

        # 根据数据库类型加载对应的配置
        if database_type == "postgresql":
            database_url = os.environ.get(
                "DATABASE_URL",
                config.get("postgresql", {}).get(
                    "url", "postgresql://user:password@localhost:5432/voiceprint_db"
                )
            )
            config["database"] = {
                "type": "postgresql",
                "url": database_url,
                "pool_size": int(database_pool_size),
                "max_overflow": int(database_max_overflow),
                "echo": database_echo in ["true", "1", "yes"]
            }
        elif database_type == "mysql":
            mysql_url = os.environ.get(
                "DATABASE_URL",
                config.get("database", {}).get("url", "")
            )
            if mysql_url:
                config["database"] = {
                    "type": "mysql",
                    "url": mysql_url,
                    "pool_size": int(database_pool_size),
                    "max_overflow": int(database_max_overflow),
                    "echo": database_echo in ["true", "1", "yes"]
                }
            else:
                mysql_config = config.get("mysql", {})
                mysql_config["host"] = os.environ.get(
                    "MYSQL_HOST", mysql_config.get("host", "localhost")
                )
                mysql_config["port"] = int(os.environ.get(
                    "MYSQL_PORT", mysql_config.get("port", 3306)
                ))
                mysql_config["user"] = os.environ.get(
                    "MYSQL_USER", mysql_config.get("user", "root")
                )
                mysql_config["password"] = os.environ.get(
                    "MYSQL_PASSWORD", mysql_config.get("password", "")
                )
                mysql_config["database"] = os.environ.get(
                    "MYSQL_DATABASE", mysql_config.get("database", "voiceprint_db")
                )
                config["database"] = {
                    "type": "mysql",
                    "url": f"mysql+pymysql://{mysql_config['user']}:{mysql_config['password']}@{mysql_config['host']}:{mysql_config['port']}/{mysql_config['database']}",
                    "pool_size": int(database_pool_size),
                    "max_overflow": int(database_max_overflow),
                    "echo": database_echo in ["true", "1", "yes"]
                }
        else:
            logger.error(f"不支持的数据库类型: {database_type}")
            raise ValueError(f"不支持的数据库类型: {database_type}")

        similarity_threshold = os.environ.get(
            "SIMILARITY_THRESHOLD",
            config.get("voiceprint", {}).get("similarity_threshold", 0.2)
        )
        sample_similarity_threshold = os.environ.get(
            "SAMPLE_SIMILARITY_THRESHOLD",
            config.get("voiceprint", {}).get(
                "sample_similarity_threshold",
                0.4,
            ),
        )

        target_sample_rate = os.environ.get(
            "TARGET_SAMPLE_RATE",
            config.get("voiceprint", {}).get("target_sample_rate", 16000)
        )
        temp_voiceprint_cleanup_enabled = os.environ.get(
            "TEMP_VOICEPRINT_CLEANUP_ENABLED",
            config.get("voiceprint", {}).get(
                "temp_voiceprint_cleanup_enabled",
                True,
            ),
        )
        temp_voiceprint_retention_days = os.environ.get(
            "TEMP_VOICEPRINT_RETENTION_DAYS",
            config.get("voiceprint", {}).get(
                "temp_voiceprint_retention_days",
                10,
            ),
        )
        temp_voiceprint_cleanup_hour = os.environ.get(
            "TEMP_VOICEPRINT_CLEANUP_HOUR",
            config.get("voiceprint", {}).get(
                "temp_voiceprint_cleanup_hour",
                3,
            ),
        )
        temp_voiceprint_cleanup_minute = os.environ.get(
            "TEMP_VOICEPRINT_CLEANUP_MINUTE",
            config.get("voiceprint", {}).get(
                "temp_voiceprint_cleanup_minute",
                0,
            ),
        )
        torch_num_threads = os.environ.get(
            "TORCH_NUM_THREADS",
            config.get("voiceprint", {}).get("torch_num_threads", 4),
        )
        inference_backend = os.environ.get(
            "INFERENCE_BACKEND",
            config.get("voiceprint", {}).get("inference_backend", "onnx_pool"),
        ).lower()
        if inference_backend not in {"onnx_pool", "modelscope"}:
            logger.warning(
                f"无效的 inference_backend: {inference_backend}，回退为 onnx_pool"
            )
            inference_backend = "onnx_pool"
        onnx_model_path = os.environ.get(
            "ONNX_MODEL_PATH",
            config.get("voiceprint", {}).get(
                "onnx_model_path", "data/models/campplus_cn_3dspeaker.onnx"
            ),
        )
        inference_pool_size = os.environ.get(
            "INFERENCE_POOL_SIZE",
            config.get("voiceprint", {}).get("inference_pool_size", 2),
        )
        onnx_num_threads = os.environ.get(
            "ONNX_NUM_THREADS",
            config.get("voiceprint", {}).get("onnx_num_threads", 1),
        )
        config["voiceprint"] = {
            "similarity_threshold": float(similarity_threshold),
            "sample_similarity_threshold": float(sample_similarity_threshold),
            "target_sample_rate": int(target_sample_rate),
            "temp_voiceprint_cleanup_enabled": _to_bool(
                temp_voiceprint_cleanup_enabled
            ),
            "temp_voiceprint_retention_days": int(
                temp_voiceprint_retention_days
            ),
            "temp_voiceprint_cleanup_hour": int(temp_voiceprint_cleanup_hour),
            "temp_voiceprint_cleanup_minute": int(
                temp_voiceprint_cleanup_minute
            ),
            "torch_num_threads": int(torch_num_threads),
            "inference_backend": inference_backend,
            "onnx_model_path": str(onnx_model_path),
            "inference_pool_size": int(inference_pool_size),
            "onnx_num_threads": int(onnx_num_threads),
        }

        config["server"] = {
            **config.get("server", {}),
            "authorization": authorization
        }

        return config

    @property
    def server(self) -> Dict[str, Any]:
        """服务器配置"""
        return self._config.get("server", {})

    @property
    def database_url(self) -> str:
        """数据库URL配置"""
        return self._config.get("database", {}).get("url", "")

    @property
    def pool_size(self) -> int:
        """数据库连接池大小"""
        return self._config.get("database", {}).get("pool_size", 5)

    @property
    def max_overflow(self) -> int:
        """数据库连接池最大溢出数量"""
        return self._config.get("database", {}).get("max_overflow", 10)

    @property
    def database_echo(self) -> bool:
        """数据库引擎是否输出SQL语句"""
        return self._config.get("database", {}).get("echo", False)

    @property
    def voiceprint(self) -> Dict[str, Any]:
        """声纹识别配置"""
        return self._config.get("voiceprint", {})

    @property
    def logging(self) -> Dict[str, Any]:
        """日志配置"""
        return self._config.get("logging", {})

    @property
    def api_token(self) -> str:
        """API访问令牌"""
        return self.server.get("authorization", "")

    @property
    def host(self) -> str:
        """服务器监听地址"""
        return self.server.get("host", "0.0.0.0")

    @property
    def port(self) -> int:
        """服务器监听端口"""
        return self.server.get("port", 8005)

    @property
    def similarity_threshold(self) -> float:
        """声纹相似度阈值"""
        return self.voiceprint.get("similarity_threshold", 0.2)

    @property
    def sample_similarity_threshold(self) -> float:
        """声纹注册自动关联阈值"""
        return self.voiceprint.get(
            "sample_similarity_threshold",
            self.similarity_threshold,
        )

    @property
    def target_sample_rate(self) -> int:
        """目标音频采样率"""
        return self.voiceprint.get("target_sample_rate", 16000)

    @property
    def torch_num_threads(self) -> int:
        """PyTorch CPU 推理线程数（1-64，非法值回退为4）"""
        num_threads = self.voiceprint.get("torch_num_threads", 4)
        if not 1 <= num_threads <= 64:
            logger.warning(f"无效的 torch_num_threads: {num_threads}，回退为4")
            return 4
        return num_threads

    @property
    def inference_backend(self) -> str:
        """推理后端：onnx_pool（默认，spawn进程池+ONNX）或 modelscope（回退）。"""
        backend = self.voiceprint.get("inference_backend", "onnx_pool")
        if backend not in {"onnx_pool", "modelscope"}:
            return "onnx_pool"
        return backend

    @property
    def onnx_model_path(self) -> str:
        """ONNX 声纹模型文件路径。"""
        return self.voiceprint.get(
            "onnx_model_path", "data/models/campplus_cn_3dspeaker.onnx"
        )

    @property
    def inference_pool_size(self) -> int:
        """推理 worker 进程数（1-16，非法值回退为2）。"""
        pool_size = self.voiceprint.get("inference_pool_size", 2)
        if not 1 <= pool_size <= 16:
            logger.warning(f"无效的 inference_pool_size: {pool_size}，回退为2")
            return 2
        return pool_size

    @property
    def onnx_num_threads(self) -> int:
        """每个推理 worker 的 ONNX Runtime intra-op 线程数（1-16，非法回退1）。"""
        num_threads = self.voiceprint.get("onnx_num_threads", 1)
        if not 1 <= num_threads <= 16:
            logger.warning(f"无效的 onnx_num_threads: {num_threads}，回退为1")
            return 1
        return num_threads

    @property
    def tmp_dir(self) -> str:
        """临时文件目录"""
        return self.voiceprint.get("tmp_dir", "tmp")

    @property
    def temp_voiceprint_cleanup_enabled(self) -> bool:
        """是否启用临时声纹自动清理。"""
        return self.voiceprint.get("temp_voiceprint_cleanup_enabled", True)

    @property
    def temp_voiceprint_retention_days(self) -> int:
        """临时声纹保留天数。"""
        return self.voiceprint.get("temp_voiceprint_retention_days", 10)

    @property
    def temp_voiceprint_cleanup_hour(self) -> int:
        """临时声纹清理任务执行小时。"""
        return self.voiceprint.get("temp_voiceprint_cleanup_hour", 3)

    @property
    def temp_voiceprint_cleanup_minute(self) -> int:
        """临时声纹清理任务执行分钟。"""
        return self.voiceprint.get("temp_voiceprint_cleanup_minute", 0)


# 全局配置实例
settings = Settings()
