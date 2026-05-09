"""
初始化数据库表。

第一次跑项目时执行,后续不需要再跑(除非删库重建)。
跑法: python scripts/init_db.py
"""
from sqlalchemy import inspect
from autotuber.db.models import create_all_tables, get_engine


def main():
    print("开始初始化数据库...")
    
    # 这一行就完成了所有建表工作
    create_all_tables()
    
    # 拿数据库 inspector 列出实际存在的表,用作验证
    inspector = inspect(get_engine())
    tables = inspector.get_table_names()
    
    print(f"\n✓ 初始化完成,数据库共 {len(tables)} 张表:")
    for t in sorted(tables):
        cols = [c["name"] for c in inspector.get_columns(t)]
        print(f"  📋 {t} ({len(cols)} 个字段)")


if __name__ == "__main__":
    main()