"""
对论文打分,输出排序后的评分报告。

三种模式:
    # 模式 A: 命令行参数
    python scripts/score_papers.py 2506.05328 2502.12345
    
    # 模式 B: 文本文件
    python scripts/score_papers.py --file data/inputs/today.txt
    
    # 模式 C: 从库里挑未评分的
    python scripts/score_papers.py --from-library
    python scripts/score_papers.py --from-library --limit 5
    
    # 调阈值(任何模式都可加)
    python scripts/score_papers.py --from-library --threshold 70
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from autotuber.config import PROJECT_ROOT
from autotuber.sources.arxiv import ArxivSource
from autotuber.sources.base import Paper
from autotuber.llm.router import build_router
from autotuber.scoring.scorer import PaperScorer
from autotuber.scoring.base import ScoreCard
from autotuber.utils.user_context import load_user_context
from autotuber.library import PaperLibrary


OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "scoring"


def parse_input_file(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    return ids


def parse_args():
    parser = argparse.ArgumentParser(description="对一批论文打分")
    parser.add_argument("ids", nargs="*", help="arxiv ID 列表")
    parser.add_argument("--file", type=Path, help="包含 ID 的文本文件")
    parser.add_argument(
        "--from-library", action="store_true",
        help="从库里挑未评分的论文打分",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="from-library 模式下最多评分多少篇",
    )
    parser.add_argument("--threshold", type=int, default=60)

    parser.add_argument("--package", default=None,
                   help="使用哪个研究包打分(默认用 default 包)")

    parser.add_argument("--top", type=int, default=None,
                        help="无视阈值,只显示前 N 名(可与 --threshold 同用)")

    return parser.parse_args()


def collect_papers_from_args(args) -> tuple[list[Paper], list[str]]:
    """根据 args 收集要评分的 Paper 列表。
    
    返回 (papers, label_pairs)。每个 paper 配一个 'source/source_id' 标签便于回写。
    """
    papers, labels = [], []
    
    if args.from_library:
        # 从库里读未评分的
        lib = PaperLibrary()
        topics = lib.list_unscored(limit=args.limit)
        if not topics:
            print("📭 库里没有未评分的论文")
            return [], []
        print(f"📚 从库里挑了 {len(topics)} 篇未评分的论文\n")
        for t in topics:
            if not t.raw_data:
                print(f"   ⚠️  {t.source_id} 没有 raw_data,跳过")
                continue
            try:
                paper = Paper.model_validate_json(t.raw_data)
                papers.append(paper)
                labels.append(f"{t.source}/{t.source_id}")
            except Exception as e:
                print(f"   ⚠️  {t.source_id} raw_data 解析失败: {e}")
    else:
        # 模式 A + B
        ids = list(args.ids)
        if args.file:
            if not args.file.exists():
                print(f"❌ 文件不存在: {args.file}")
                sys.exit(1)
            ids.extend(parse_input_file(args.file))
        
        if not ids:
            print("❌ 没提供论文 ID")
            print("   用法见脚本顶部 docstring")
            sys.exit(1)
        
        # 去重保序
        seen = set()
        ids = [i for i in ids if not (i in seen or seen.add(i))]
        
        # 通过 ArxivSource 拿
        source = ArxivSource()
        for paper_id in ids:
            try:
                paper = source.fetch_by_id(paper_id)
                papers.append(paper)
                labels.append(f"arxiv/{paper.source_id}")
            except Exception as e:
                print(f"   ⚠️  抓取 {paper_id} 失败: {e}")
    
    return papers, labels


async def main():
    args = parse_args()

    from autotuber.packages.loader import load_package, load_default_package
    try:
        if args.package:
            pkg = load_package(args.package)
        else:
            pkg = load_default_package()
    except Exception as e:
        print(f"❌ 加载包失败: {e}")
        sys.exit(1)
    
    print(f"📦 研究包: {pkg.name}")
    print(f"   核心论文 {len(pkg.core_paper_ids)} 篇 | 参考论文 {len(pkg.reference_paper_ids)} 篇")
    
    user_ctx = load_user_context()
    if not user_ctx:
        print("❌ 没找到 data/user_context/research_profile.md")
        sys.exit(1)
    print(f"📋 用户档案 {len(user_ctx)} 字\n")
    
    papers, labels = collect_papers_from_args(args)
    if not papers:
        sys.exit(0)
    
    print(f"📥 共 {len(papers)} 篇待评分,阈值 {args.threshold}\n")
    
    scorer = PaperScorer(build_router())
    library = PaperLibrary()
    
    cards: list[ScoreCard] = []
    for i, (paper, label) in enumerate(zip(papers, labels), 1):
        print(f"[{i}/{len(papers)}] {label}")
        print(f"   📚 {paper.title[:60]}")
        try:
            card = await scorer.score(paper, user_ctx, threshold=args.threshold)
            cards.append(card)
            mark = "✓" if card.pass_threshold else "✗"
            print(f"   {mark} {card.final_score:.1f}/100\n")
            
            # 评分结果回写库(只有 from-library 模式才有意义,但全部回写也无害)
            library.save_score(
                source=paper.source,
                source_id=paper.source_id,
                score=card.final_score,
                reason=card.relevance_reason,
            )
        except Exception as e:
            print(f"   ❌ 失败: {e}\n")
    
    if not cards:
        sys.exit(1)
    
    cards.sort(key=lambda c: c.final_score, reverse=True)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = OUTPUT_DIR / f"{timestamp}.json"
    md_path = OUTPUT_DIR / f"{timestamp}.md"
    save_json(cards, json_path)
    save_markdown(cards, md_path, args.threshold, top_n=args.top)
    
    total_cost = sum(c.cost_cny for c in cards)
    pass_count = sum(1 for c in cards if c.pass_threshold)
    print("=" * 70)
    print(f"📊 完成: {pass_count}/{len(cards)} 通过阈值")
    print(f"💰 总花费: ¥{total_cost:.4f}")
    print(f"📄 报告: {md_path}")
    print("=" * 70)


def save_json(cards, path):
    data = [c.model_dump(mode="json") for c in cards]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_markdown(cards, path, threshold, top_n=None):
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# 论文评分报告 · {date_str}", "",
    ]
    
    if top_n is not None:
        # Top-N 模式:无视阈值,前 N 名标推荐
        top = cards[:top_n]
        rest = cards[top_n:]
        lines.append(f"⭐ Top {len(top)} | 总共评分 {len(cards)} 篇")
        lines.append("")
        lines.append("## ⭐ 推荐(Top N)")
        lines.append("")
        for i, c in enumerate(top, 1):
            lines.append(_format_card(c, i, passed=True))
        if rest:
            lines.append("## 其余")
            lines.append("")
            for i, c in enumerate(rest, 1):
                lines.append(_format_card(c, i, passed=False))
    else:
        # 原始阈值模式
        passed = [c for c in cards if c.pass_threshold]
        failed = [c for c in cards if not c.pass_threshold]
        lines.append(f"阈值 ≥ {threshold} | 共 {len(cards)} 篇 | 通过 {len(passed)}")
        lines.append("")
        if passed:
            lines.append("## ✅ 通过阈值")
            lines.append("")
            for i, c in enumerate(passed, 1):
                lines.append(_format_card(c, i, True))
        if failed:
            lines.append("## ❌ 未通过阈值")
            lines.append("")
            for i, c in enumerate(failed, 1):
                lines.append(_format_card(c, i, False))
    
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_card(c, rank, passed):
    pub = f"已发表 ({c.conference_name})" if c.is_published else "arxiv-only"
    w = c.weights_used
    gh = (f"✓ {c.github_url}" if c.github_alive 
          else (f"✗ {c.github_url}" if c.github_url else "✗ 未找到"))
    lab = f"匹配: {', '.join(c.matched_labs)}" if c.matched_labs else "未匹配"
    block = [
        f"### {rank}. {c.paper_title} — **{c.final_score:.1f}/100**", "",
        f"- arxiv ID: `{c.paper_source_id}`",
        f"- 类型: {pub}",
        f"- 权重: 相关性 {w.get('relevance',0)*100:.0f}% / GitHub {w.get('github',0)*100:.0f}% / 重点单位 {w.get('lab',0)*100:.0f}%",
        f"- 子分数:",
        f"  - 相关性 {c.relevance_score:.0f}/100 — {c.relevance_reason or '无'}",
        f"  - GitHub {c.github_score:.0f}/100 — {gh}",
        f"  - 重点单位 {c.lab_score:.0f}/100 — {lab}",
    ]
    if passed:
        block.append(f"- ▶️ 深读: `python scripts/check_research.py {c.paper_source_id}`")
    block.append("")
    return "\n".join(block)


if __name__ == "__main__":
    asyncio.run(main())