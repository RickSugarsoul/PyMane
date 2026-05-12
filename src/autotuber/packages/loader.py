"""包加载器:按名加载,或加载默认包。"""
from pathlib import Path

from autotuber.config import PROJECT_ROOT
from autotuber.packages.package import ResearchPackage


PACKAGES_DIR = PROJECT_ROOT / "data" / "user_context" / "packages"


def list_packages() -> list[str]:
    """列出所有可用的包名。"""
    if not PACKAGES_DIR.exists():
        return []
    return sorted(
        p.name for p in PACKAGES_DIR.iterdir()
        if p.is_dir() and (p / "package.toml").exists()
    )


def load_package(name: str) -> ResearchPackage:
    """按名加载包。"""
    pkg_dir = PACKAGES_DIR / name
    if not pkg_dir.exists():
        available = list_packages()
        raise ValueError(
            f"包 '{name}' 不存在。可用: {available or '(还没有任何包)'}"
        )
    return ResearchPackage.from_dir(pkg_dir)


def load_default_package() -> ResearchPackage:
    """加载默认包(package.toml 里 is_default=true 的那个)。"""
    names = list_packages()
    if not names:
        raise ValueError(f"没有任何包。请在 {PACKAGES_DIR} 下创建。")
    
    for name in names:
        pkg = load_package(name)
        if pkg.is_default:
            return pkg
    
    # 没有显式标 default 的就取第一个
    return load_package(names[0])