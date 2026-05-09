"""临时脚本：验证 config.py 能正常加载 .env。运行后可删。"""
from autotuber.config import settings

# 打印关键字段，但脱敏处理密码和 API key
print(f"PG host:      {settings.pg_host}")
print(f"PG port:      {settings.pg_port}     ({type(settings.pg_port).__name__})")
print(f"PG user:      {settings.pg_user}")
print(f"PG database:  {settings.pg_database}")
print(f"PG password:  {'***设置了***' if settings.pg_password else '***空***'}")
print(f"DeepSeek key: {settings.deepseek_api_key[:6]}...{settings.deepseek_api_key[-4:]}")
print(f"DeepSeek URL: {settings.deepseek_base_url}")
print(f"Log level:    {settings.log_level}")
print(f"Data dir:     {settings.data_dir}")
print()
print("✓ 配置加载成功")