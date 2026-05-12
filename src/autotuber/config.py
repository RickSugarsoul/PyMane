"""
配置加载模块。

从 .env 文件 + 环境变量加载所有配置项，通过 `settings` 单例对外提供。
所有环境变量必须以 AUTOTUBER_ 前缀开头（避免污染全局命名空间）。

使用方式：
    from autotuber.config import settings
    print(settings.pg_host)
    print(settings.database_url)
"""


from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

from pathlib import Path
from dotenv import load_dotenv

# 显式把项目根的 .env 加载到 os.environ
# (pydantic-settings 只装 Settings 对象,不写 os.environ,这里补一刀)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# 项目根目录(repo 顶层)
# 本文件位于 src/autotuber/config.py:
#   parents[0] = autotuber/
#   parents[1] = src/
#   parents[2] = 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    """项目运行时配置。
    
    字段从 .env 文件读取（系统环境变量优先级更高，会覆盖 .env）。
    没有默认值的字段在缺失时会让程序启动失败（fail fast）。
    """
    
    # === 基础路径 ===
    # Path 是 Python 标准库的路径类型，比字符串更安全（自动处理 / vs \）
    data_dir: Path = Path("./data")
    log_dir: Path = Path("./data/logs")
    
    # === DeepSeek LLM API ===
    deepseek_api_key: str  # 必填，无默认值，缺失则启动失败
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    default_chat_model: str = "deepseek-chat"
    
    # === PostgreSQL ===
    pg_host: str = "localhost"
    pg_port: int = 5432         # int 类型，pydantic 会自动把 .env 里的 "5432" 转成数字
    pg_user: str = "postgres"
    pg_password: str            # 必填
    pg_database: str = "autotuber"
    
    # === Application ===
    log_level: str = "INFO"
    
    # === pydantic-settings 行为配置 ===
    model_config = SettingsConfigDict(
        env_file=".env",                # 从这个文件读
        env_file_encoding="utf-8",      # 用 UTF-8 解码（避免 Windows 中文路径问题）
        env_prefix="AUTOTUBER_",        # .env 里 AUTOTUBER_PG_PORT 映射到字段 pg_port
        case_sensitive=False,           # 大小写不敏感，PG_PORT 也能映射
        extra="ignore",                 # .env 里多余的变量直接忽略，不报错
    )
    
    @property
    def database_url(self) -> str:
        """SQLAlchemy 兼容的 PostgreSQL 连接字符串。
        
        格式：postgresql+psycopg2://user:password@host:port/database
        其他模块直接用 settings.database_url 就能创建数据库引擎。
        """
        return (
            f"postgresql+psycopg2://"
            f"{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}"
            f"/{self.pg_database}"
        )


# 单例：模块首次 import 时执行一次，之后所有 import 共用这个对象
# 真正的"读 .env + 验证"发生在 Settings() 这次实例化里
settings = Settings()