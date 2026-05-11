"""浏览论文库的内容。

用法:
    python scripts/show_library.py             # 列出最近 20 条
    python scripts/show_library.py --limit 50  # 列 50 条
"""
import argparse

from autotuber.library import PaperLibrary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    
    lib = PaperLibrary()
    topics = lib.list_recent(limit=args.limit)
    total = lib.count()
    
    print(f"📚 论文库共 {total} 条,显示最近 {len(topics)} 条")
    print("=" * 85)
    print(f"{'GH':>3} {'CONF':<13} {'SOURCE':<10} {'ID':<14} {'TITLE'}")
    print("-" * 85)
    
    for t in topics:
        gh = "✓" if t.has_github else "·"
        conf = f"[{t.conference_name[:11]}]" if t.has_conference else ""
        title = t.title[:50] + "..." if len(t.title) > 50 else t.title
        print(f"{gh:>3} {conf:<13} {t.source:<10} {t.source_id:<14} {title}")
    
    print("=" * 85)


if __name__ == "__main__":
    main()