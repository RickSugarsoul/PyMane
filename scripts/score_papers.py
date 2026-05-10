"""
对一批论文打分,输出排序后的评分报告。

用法:
    # 模式 A: 命令行参数(适合 1-3 篇)
    python scripts/score_papers.py 2506.05328 2502.12345
    
    # 模式 B: 文本文件(适合每天的工作流)
    python scripts/score_papers.py --file data/inputs/today.txt
    
    # 调阈值
    python scripts/score_papers.py --file today.txt --threshold 70
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from autotuber.config import PROJECT_ROOT
from autotuber.sources.arxiv import ArxivSource
from autotuber.llm.router import build_router
from autotuber.scoring.scorer import PaperScorer
from autotuber.scoring.base import ScoreCard
from autotuber.utils.user_context import load_user_context


OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "scoring"


def parse_input_file(path: Path) -> list[str]:
    """从文件读取论文 ID 列表,跳过空行和 # 注释。"""
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    return ids


def parse_args():
    parser = argparse.ArgumentParser(description="对一批论文打分")
    parser.add_argument("ids", nargs="*", help="arxiv ID 列表(命令行模式)")
    parser.add_argument("--file", type=Path, help="包含 arxiv ID 的文件(每行一个)")
    parser.add_argument("--threshold", type=int, default=60, help="通过阈值(默认 60)")
    return parser.parse_args()


async def main():
    args = parse_args()
    
    # 收集所有 ID(命令行参数 + 文件)
    ids = list(args.ids)
    if args.file:
        if not args.file.exists():
            print(f"❌ 文件不存在: {args.file}")
            sys.exit(1)
        ids.extend(parse_input_file(args.file))
    
    if not ids:
        print("❌ 没有提供任何论文 ID")
        print("用法: python scripts/score_papers.py <id1> <id2> ...")
        print("    或 python scripts/score_papers.py --file <txt 文件>")
        sys.exit(1)
    
    # 去重保序
    seen, deduped = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            deduped.append(i)
    ids = deduped
    
    print(f"📥 共 {len(ids)} 篇论文待打分,阈值 {args.threshold}\n")
    
    # 加载用户研究档案(必须有,否则没法做相关性打分)
    user_ctx = load_user_context()
    if not user_ctx:
        print("❌ 没找到 data/user_context/research_profile.md")
        print("   请先在那里写你的研究档案,Phase D 才能跑相关性打分")
        sys.exit(1)
    print(f"📋 加载用户档案,{len(user_ctx)} 字\n")
    
    # 构建工具链
    source = ArxivSource()
    scorer = PaperScorer(build_router())
    
    # 逐篇抓 + 打分
    cards: list[ScoreCard] = []
    for i, paper_id in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] {paper_id}")
        try:
            paper = source.fetch_by_id(paper_id)
            print(f"   📚 {paper.title[:60]}...")
            card = await scorer.score(paper, user_ctx, threshold=args.threshold)
            cards.append(card)
            mark = "✓" if card.pass_threshold else "✗"
            print(f"   {mark} {card.final_score:.1f}/100\n")
        except Exception as e:
            print(f"   ❌ 失败: {e}\n")
    
    if not cards:
        print("\n❌ 所有论文打分都失败了")
        sys.exit(1)
    
    # 按总分降序排序
    cards.sort(key=lambda c: c.final_score, reverse=True)
    
    # 保存输出
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = OUTPUT_DIR / f"{timestamp}.json"
    md_path = OUTPUT_DIR / f"{timestamp}.md"
    save_json(cards, json_path)
    save_markdown(cards, md_path, args.threshold)
    
    # 总结
    total_cost = sum(c.cost_cny for c in cards)
    pass_count = sum(1 for c in cards if c.pass_threshold)
    print("=" * 70)
    print(f"📊 完成: {pass_count}/{len(cards)} 通过阈值")
    print(f"💰 总花费: ¥{total_cost:.4f}")
    print(f"📄 报告: {md_path}")
    print(f"📊 数据: {json_path}")
    print("=" * 70)


def save_json(cards: list[ScoreCard], path: Path):
    data = [c.model_dump(mode="json") for c in cards]
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_markdown(cards: list[ScoreCard], path: Path, threshold: int):
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    passed = [c for c in cards if c.pass_threshold]
    failed = [c for c in cards if not c.pass_threshold]
    
    lines = [
        f"# 论文评分报告 · {date_str}",
        "",
        f"阈值 ≥ {threshold} | 共 {len(cards)} 篇 | 通过 {len(passed)}",
        "",
    ]
    
    if passed:
        lines.append("## ✅ 通过阈值")
        lines.append("")
        for i, c in enumerate(passed, 1):
            lines.append(_format_card(c, rank=i, passed=True))
    
    if failed:
        lines.append("## ❌ 未通过阈值")
        lines.append("")
        for i, c in enumerate(failed, 1):
            lines.append(_format_card(c, rank=i, passed=False))
    
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_card(c: ScoreCard, rank: int, passed: bool) -> str:
    pub_label = f"已发表 ({c.conference_name})" if c.is_published else "arxiv-only"
    w = c.weights_used
    
    github_line = (
        f"✓ {c.github_url}" if c.github_alive
        else (f"✗ {c.github_url}" if c.github_url else "✗ 未找到 GitHub URL")
    )
    lab_line = (
        f"匹配: {', '.join(c.matched_labs)}"
        if c.matched_labs else "未匹配"
    )
    
    block = [
        f"### {rank}. {c.paper_title} — **{c.final_score:.1f}/100**",
        "",
        f"- arxiv ID: `{c.paper_source_id}`",
        f"- 类型: {pub_label}",
        f"- 权重: 相关性 {w.get('relevance', 0)*100:.0f}% / "
        f"GitHub {w.get('github', 0)*100:.0f}% / "
        f"重点单位 {w.get('lab', 0)*100:.0f}%",
        f"- 子分数:",
        f"  - 相关性 {c.relevance_score:.0f}/100 — {c.relevance_reason or '无'}",
        f"  - GitHub {c.github_score:.0f}/100 — {github_line}",
        f"  - 重点单位 {c.lab_score:.0f}/100 — {lab_line}",
    ]
    
    if passed:
        block.append(
            f"- ▶️ 触发深读: `python scripts/check_research.py {c.paper_source_id}`"
        )
    block.append("")
    return "\n".join(block)


if __name__ == "__main__":
    asyncio.run(main())