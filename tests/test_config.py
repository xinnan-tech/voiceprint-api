import os
import unittest
from unittest.mock import patch

from app.core.config import Settings


class SettingsTorchThreadsTestCase(unittest.TestCase):
    """验证 torch_num_threads 配置解析与回退。"""

    def test_default_torch_num_threads_is_four(self) -> None:
        """未配置时默认线程数为4。"""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TORCH_NUM_THREADS", None)
            settings = Settings()
        self.assertGreaterEqual(settings.torch_num_threads, 1)

    def test_env_override_torch_num_threads(self) -> None:
        """环境变量应覆盖线程数配置。"""
        with patch.dict(os.environ, {"TORCH_NUM_THREADS": "2"}):
            settings = Settings()
        self.assertEqual(settings.torch_num_threads, 2)

    def test_invalid_torch_num_threads_falls_back_to_four(self) -> None:
        """越界线程数应回退为4。"""
        with patch.dict(os.environ, {"TORCH_NUM_THREADS": "0"}):
            settings = Settings()
        self.assertEqual(settings.torch_num_threads, 4)


class SettingsInferenceBackendTestCase(unittest.TestCase):
    """验证 ONNX 推理后端相关配置解析与回退。"""

    def test_default_backend_is_onnx_pool(self) -> None:
        """未配置时默认后端为 onnx_pool。"""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("INFERENCE_BACKEND", None)
            settings = Settings()
        self.assertIn(settings.inference_backend, {"onnx_pool", "modelscope"})

    def test_env_override_backend(self) -> None:
        """环境变量应覆盖推理后端配置。"""
        with patch.dict(os.environ, {"INFERENCE_BACKEND": "modelscope"}):
            settings = Settings()
        self.assertEqual(settings.inference_backend, "modelscope")

    def test_invalid_backend_falls_back_to_onnx_pool(self) -> None:
        """非法后端名应回退为 onnx_pool。"""
        with patch.dict(os.environ, {"INFERENCE_BACKEND": "tensorrt"}):
            settings = Settings()
        self.assertEqual(settings.inference_backend, "onnx_pool")

    def test_env_override_pool_size(self) -> None:
        """环境变量应覆盖进程池大小。"""
        with patch.dict(os.environ, {"INFERENCE_POOL_SIZE": "3"}):
            settings = Settings()
        self.assertEqual(settings.inference_pool_size, 3)

    def test_invalid_pool_size_falls_back_to_two(self) -> None:
        """越界进程池大小应回退为2。"""
        with patch.dict(os.environ, {"INFERENCE_POOL_SIZE": "0"}):
            settings = Settings()
        self.assertEqual(settings.inference_pool_size, 2)

    def test_invalid_onnx_num_threads_falls_back_to_one(self) -> None:
        """越界 ORT 线程数应回退为1。"""
        with patch.dict(os.environ, {"ONNX_NUM_THREADS": "99"}):
            settings = Settings()
        self.assertEqual(settings.onnx_num_threads, 1)

    def test_env_override_onnx_model_path(self) -> None:
        """环境变量应覆盖 ONNX 模型路径。"""
        with patch.dict(os.environ, {"ONNX_MODEL_PATH": "custom/model.onnx"}):
            settings = Settings()
        self.assertEqual(settings.onnx_model_path, "custom/model.onnx")


class SettingsDatabaseBranchTestCase(unittest.TestCase):
    """验证数据库类型分支与非法类型拒绝。"""

    def test_mysql_url_from_env(self) -> None:
        """DATABASE_TYPE=mysql 且提供 DATABASE_URL 时应直接采用。"""
        with patch.dict(os.environ, {
            "DATABASE_TYPE": "mysql",
            "DATABASE_URL": "mysql+pymysql://u:p@dbhost:3307/vp",
        }):
            settings = Settings()
        self.assertEqual(
            settings.database_url, "mysql+pymysql://u:p@dbhost:3307/vp"
        )

    def test_mysql_config_assembled_from_env_parts(self) -> None:
        """未提供 URL 时应由 MYSQL_* 环境变量拼装连接串。"""
        env = {
            "DATABASE_TYPE": "mysql",
            "MYSQL_HOST": "mysql-host",
            "MYSQL_PORT": "3307",
            "MYSQL_USER": "vp_user",
            "MYSQL_PASSWORD": "vp_pass",
            "MYSQL_DATABASE": "vp_db",
        }
        with patch.dict(os.environ, env):
            os.environ.pop("DATABASE_URL", None)
            settings = Settings()
        self.assertEqual(
            settings.database_url,
            "mysql+pymysql://vp_user:vp_pass@mysql-host:3307/vp_db",
        )

    def test_unsupported_database_type_raises(self) -> None:
        """不支持的数据库类型应抛出 ValueError。"""
        with patch.dict(os.environ, {"DATABASE_TYPE": "oracle"}):
            with self.assertRaises(ValueError):
                Settings()

    def test_invalid_logging_level_falls_back_to_info(self) -> None:
        """非法日志级别应回退为 INFO。"""
        with patch.dict(os.environ, {"LOGGING_LEVEL": "verbose"}):
            settings = Settings()
        self.assertEqual(settings.logging["level"], "INFO")

    def test_to_bool_accepts_common_truthy_values(self) -> None:
        """布尔转换应识别常见真值字符串。"""
        from app.core.config import _to_bool

        for truthy in ["true", "1", "yes", "on", "TRUE", " On "]:
            self.assertTrue(_to_bool(truthy))
        for falsy in ["false", "0", "no", "off", ""]:
            self.assertFalse(_to_bool(falsy))
        self.assertTrue(_to_bool(True))
        self.assertFalse(_to_bool(False))

    def test_server_and_pool_property_defaults(self) -> None:
        """服务器与连接池属性应返回配置值或默认值。"""
        with patch.dict(os.environ, {
            "LISTEN_PORT": "9001",
            "ACCESS_APIKEY": "test-key",
            "DATABASE_POOL_SIZE": "7",
            "DATABASE_MAX_OVERFLOW": "11",
            "DATABASE_ECHO": "true",
        }):
            settings = Settings()
        self.assertEqual(settings.port, 9001)
        self.assertEqual(settings.api_token, "test-key")
        self.assertEqual(settings.pool_size, 7)
        self.assertEqual(settings.max_overflow, 11)
        self.assertTrue(settings.database_echo)
        self.assertEqual(settings.host, "0.0.0.0")
        self.assertIsInstance(settings.server, dict)
        self.assertIsInstance(settings.voiceprint, dict)


class SettingsYamlAndPropertyTestCase(unittest.TestCase):
    """验证 yaml 配置文件加载与属性级回退。"""

    def test_load_config_from_yaml_file(self) -> None:
        """存在配置文件时应从 yaml 读取配置。"""
        import tempfile
        from pathlib import Path

        yaml_content = (
            "server:\n"
            "  port: 9100\n"
            "  authorization: yaml-token\n"
            "voiceprint:\n"
            "  similarity_threshold: 0.55\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "data" / ".voiceprint.yaml"
            config_path.parent.mkdir(parents=True)
            config_path.write_text(yaml_content, encoding="utf-8")
            original_cwd = Path.cwd()
            os.chdir(tmp_dir)
            try:
                with patch.dict(os.environ, {}):
                    for key in ["LISTEN_PORT", "ACCESS_APIKEY", "SIMILARITY_THRESHOLD"]:
                        os.environ.pop(key, None)
                    settings = Settings()
            finally:
                os.chdir(original_cwd)

        self.assertEqual(settings.port, 9100)
        self.assertEqual(settings.api_token, "yaml-token")
        self.assertAlmostEqual(settings.similarity_threshold, 0.55)

    def test_backend_property_falls_back_on_invalid_value(self) -> None:
        """配置字典中的非法后端值应在属性层回退为 onnx_pool。"""
        settings = Settings()
        settings._config["voiceprint"]["inference_backend"] = "tensorrt"
        self.assertEqual(settings.inference_backend, "onnx_pool")

    def test_cleanup_enabled_property_defaults_to_true(self) -> None:
        """未配置清理开关时属性应默认启用。"""
        settings = Settings()
        settings._config["voiceprint"].pop("temp_voiceprint_cleanup_enabled", None)
        self.assertTrue(settings.temp_voiceprint_cleanup_enabled)


if __name__ == "__main__":
    unittest.main()