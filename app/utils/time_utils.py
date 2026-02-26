from datetime import timedelta, timezone, datetime
import os

_timezone_map = {
	"Asia/Shanghai": timezone(timedelta(hours=8)),
}

def current_timezone():
    zone_name = os.getenv("TZ", "Asia/Shanghai")
    return _timezone_map[zone_name] if _timezone_map[zone_name] else current_timezone()

def current_timezone_now():
    return datetime.now(current_timezone())
