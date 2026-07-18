import secrets
from fastapi import HTTPException, Header
from typing import Optional
from .config import settings
from .logger import get_logger

logger = get_logger(__name__)


def verify_token(authorization: str = Header(..., description="接口令牌")) -> bool:
    """
    验证API访问令牌

    使用 ``secrets.compare_digest`` 进行常量时间比较，避免定时攻击；且不将令牌
    内容写入日志，防止密钥泄露。

    Args:
        authorization: 请求头中的授权令牌

    Returns:
        bool: 验证是否通过

    Raises:
        HTTPException: 令牌无效时抛出401错误
    """
    expected_token = f"{settings.api_token}"

    if not secrets.compare_digest(str(authorization), expected_token):
        logger.warning("接口令牌验证失败")  # 不记录令牌内容
        raise HTTPException(status_code=401, detail="无效的接口令牌")

    return True


def get_token_dependency():
    """
    获取令牌验证依赖函数

    Returns:
        function: 令牌验证函数
    """
    return verify_token
