"""接口令牌校验与控制台过滤参数解析测试。"""

import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException

os.environ["VOICEPRINT_SKIP_MODEL_INIT"] = "1"

from app.api.dependencies import get_authorization_token
from app.api.v1.console import _parse_filter_speaker_ids
from app.core.security import get_token_dependency, verify_token


class VerifyTokenTestCase(unittest.TestCase):
    """验证 verify_token 的令牌校验分支。"""

    def test_valid_token_passes(self) -> None:
        """令牌与配置一致时应通过。"""
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.api_token = "secret-token"
            self.assertTrue(verify_token("secret-token"))

    def test_wrong_token_raises_401(self) -> None:
        """令牌不匹配时应抛出401。"""
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.api_token = "secret-token"
            with self.assertRaises(HTTPException) as context:
                verify_token("wrong-token")
        self.assertEqual(context.exception.status_code, 401)

    def test_missing_token_raises_401(self) -> None:
        """配置了令牌但请求未携带时应抛出401。"""
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.api_token = "secret-token"
            with self.assertRaises(HTTPException) as context:
                verify_token(None)
        self.assertEqual(context.exception.status_code, 401)

    def test_empty_config_token_allows_any_request(self) -> None:
        """未配置令牌时应放行所有请求。"""
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.api_token = ""
            self.assertTrue(verify_token(None))
            self.assertTrue(verify_token("anything"))

    def test_get_token_dependency_returns_verify_token(self) -> None:
        """依赖工厂应返回 verify_token 函数。"""
        self.assertIs(get_token_dependency(), verify_token)


class GetAuthorizationTokenTestCase(unittest.TestCase):
    """验证 Bearer 凭证依赖的令牌提取与校验。"""

    def test_returns_credentials_token(self) -> None:
        """合法凭证应返回令牌字符串。"""
        from fastapi.security import HTTPAuthorizationCredentials

        credentials = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials="secret-token"
        )
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.api_token = "secret-token"
            self.assertEqual(get_authorization_token(credentials), "secret-token")

    def test_missing_credentials_raises_401(self) -> None:
        """配置了令牌但凭证缺失时应抛出401。"""
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.api_token = "secret-token"
            with self.assertRaises(HTTPException) as context:
                get_authorization_token(None)
        self.assertEqual(context.exception.status_code, 401)


class ConsoleFilterParseTestCase(unittest.TestCase):
    """验证控制台列表过滤参数解析。"""

    def test_none_and_blank_return_none(self) -> None:
        """未提供或空白参数应返回 None 表示不过滤。"""
        self.assertIsNone(_parse_filter_speaker_ids(None))
        self.assertIsNone(_parse_filter_speaker_ids("   "))

    def test_comma_separated_ids_are_deduped(self) -> None:
        """逗号分隔参数应去重去空白。"""
        self.assertEqual(
            _parse_filter_speaker_ids(" a , b ,a, "), ["a", "b"]
        )

    def test_only_commas_return_none(self) -> None:
        """仅含逗号与空白时应返回 None。"""
        self.assertIsNone(_parse_filter_speaker_ids(" , , "))


if __name__ == "__main__":
    unittest.main()
