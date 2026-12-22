from datetime import timedelta, timezone, datetime
import os

_timezone_map = {
	"Asia/Shanghai": timezone(timedelta(hours=8)),
}

def current_timezone():
    """获取当前时区，未知 TZ 时回退 Asia/Shanghai。"""
    zone_name = os.getenv("TZ", "Asia/Shanghai")
    return _timezone_map.get(zone_name, _timezone_map["Asia/Shanghai"])

def current_timezone_now():
    return datetime.now(current_timezone())
