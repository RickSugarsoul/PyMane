"""浏览论文库。

用法:
    python scripts/show_library.py                  # 按发现时间倒序
    python scripts/show_library.py --by-score       # 按评分倒序(只看已评分的)
    python scripts/show_library.py --limit 50       # 限定条数
"""
import argparse

from autotuber.library import PaperLibrary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--by-score", action="store_true",
        help="按评分倒序(只列已评分的)",
    )
    args = parser.parse_args()
    
    lib = PaperLibrary()
    total = lib.count()
    
    if args.by_score:
        topics = lib.list_top_scored(limit=args.limit)
        print(f"📚 库共 {total} 条,Top {len(topics)} 按评分倒序:")
    else:
        topics = lib.list_recent(limit=args.limit)
        print(f"📚 库共 {total} 条,最近 {len(topics)} 条按发现时间倒序:")
    
    print("=" * 95)
    print(f"{'SCORE':>6} {'GH':>3} {'CONF':<14} {'SOURCE':<10} {'ID':<14} TITLE")
    print("-" * 95)
    
    for t in topics:
        gh = "✓" if t.has_github else "·"
        conf = f"[{t.conference_name[:11]}]" if t.has_conference else ""
        score = f"{t.latest_score:.1f}" if t.latest_score is not None else "—"
        title = t.title[:45] + "…" if len(t.title) > 46 else t.title
        print(f"{score:>6} {gh:>3} {conf:<14} {t.source:<10} {t.source_id:<14} {title}")
    
    print("=" * 95)


if __name__ == "__main__":
    main()