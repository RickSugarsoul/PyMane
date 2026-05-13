"""每日编排:一键完成 discover → score → deepread → 输出研究简报。

用法:
    python scripts/daily_run.py                          # 默认 default 包
    python scripts/daily_run.py --package agentic_rl     # 切包
    python scripts/daily_run.py --skip-discover          # 跳过抓取
    python scripts/daily_run.py --top-n 5                # 深读 top 5(默认 3)
    python scripts/daily_run.py --limit 50               # 评分库里最多 50 篇

成本提示:每次完整跑大约 ¥0.3-0.5(评分 30 篇 + 深读 3 篇)。
"""
import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger

from autotuber.config import PROJECT_ROOT
from autotuber.discovery.hf_daily import HfDailyDiscovery
from autotuber.discovery.arxiv_latest import ArxivLatestDiscovery
from autotuber.discovery.orchestrator import DiscoveryOrchestrator
from autotuber.library import PaperLibrary
from autotuber.packages.loader import load_package, load_default_package
from autotuber.scoring.scorer import PaperScorer
from autotuber.scoring.base import ScoreCard
from autotuber.llm.router import build_router
from autotuber.sources.base import Paper
from autotuber.agents.paper_reader.reader import PaperReader
from autotuber.agents.content_composer.research import ResearchComposer


DAILY_OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "daily"


def parse_args():
    parser = argparse.ArgumentParser(description="每日编排:发现+评分+深读+简报")
    parser.add_argument("--package", default=None, help="研究包名,默认 default")
    parser.add_argument(
        "--skip-discover", action="store_true",
        help="跳过新论文抓取,只评分库内未评分的",
    )
    parser.add_argument(
        "--limit", type=int, default=20,
        help="评分多少篇未评分论文(默认 20)",
    )
    parser.add_argument(
        "--top-n", type=int, default=3,
        help="评分后选 top N 做深读(默认 3)",
    )
    parser.add_argument(
        "--threshold", type=int, default=60,
        help="深读阈值(默认 60)",
    )
    return parser.parse_args()


async def step_discover(library, pkg) -> dict:
    """Step 1:发现新论文。失败不阻塞后续步骤。"""
    print("━━━ Step 1/3: 发现新论文 ━━━")
    try:
        orchestrator = DiscoveryOrchestrator(
            sources=[
                HfDailyDiscovery(),
                ArxivLatestDiscovery(max_results=30),
            ],
            library=library,
        )
        stats = await orchestrator.run()
        added = stats.get("added", 0)
        print(f"✓ 入库 {added} 篇\n")
        return stats
    except Exception as e:
        logger.exception("Discovery 步骤异常")
        print(f"⚠️  Discovery 失败({e}),继续到评分\n")
        return {}


async def step_score(library, pkg, limit: int, threshold: int):
    """Step 2:评分库内未评分的论文。返回 [(Paper, ScoreCard), ...]。"""
    print("━━━ Step 2/3: 评分未评分论文 ━━━")
    topics = library.list_unscored(limit=limit)
    if not topics:
        print("📭 库内没有未评分论文\n")
        return []
    
    print(f"📊 共 {len(topics)} 篇待评分")
    scorer = PaperScorer(build_router())
    ctx = pkg.to_llm_context()
    cards = []
    
    for i, t in enumerate(topics, 1):
        if not t.raw_data:
            continue
        try:
            paper = Paper.model_validate_json(t.raw_data)
        except Exception as e:
            print(f"  [{i}] {t.source_id} 反序列化失败: {e}")
            continue
        
        try:
            card = await scorer.score(paper, ctx, threshold=threshold)
            cards.append((paper, card))
            library.save_score(
                source=paper.source,
                source_id=paper.source_id,
                score=card.final_score,
                reason=card.relevance_reason,
            )
            mark = "✓" if card.pass_threshold else "·"
            print(f"  [{i}/{len(topics)}] {mark} {card.final_score:.0f} {paper.title[:55]}")
        except Exception as e:
            print(f"  [{i}/{len(topics)}] ❌ {paper.source_id}: {e}")
    
    print()
    return cards


async def step_deepread(cards, pkg, top_n: int, threshold: int):
    """Step 3:选 top N 做深读,返回深读结果列表。"""
    print(f"━━━ Step 3/3: Top {top_n} 深读 ━━━")
    # 按分数降序排,只取过线 + top N
    cards.sort(key=lambda pc: pc[1].final_score, reverse=True)
    qualified = [pc for pc in cards if pc[1].pass_threshold][:top_n]
    
    if not qualified:
        print(f"📭 没有评分 >= {threshold} 的论文,跳过深读\n")
        return []
    
    reader = PaperReader(build_router())
    composer = ResearchComposer()
    ctx = pkg.to_llm_context()
    reports = []
    
    for paper, card in qualified:
        print(f"  📖 {paper.source_id} ({card.final_score:.0f}/100) · {paper.title[:55]}")
        try:
            deep = await reader.read(paper, ctx)
            report = composer.compose(deep)
            report_path = Path(report.file_path)
            reports.append((paper, card, deep, report_path))
            print(f"     ✓ {report_path.name}")
        except Exception as e:
            logger.exception("深读失败")
            print(f"     ❌ {e}")
    
    print()
    return reports


def write_daily_report(path: Path, today: str, pkg, discovery_stats, cards, deep_reports):
    """汇总成 daily/{date}.md。"""
    lines = [
        f"# 研究简报 · {today}",
        "",
        f"研究包: `{pkg.name}` · {pkg.description}",
        "",
    ]
    
    # Discovery
    if discovery_stats:
        lines += [
            "## 📡 今日发现",
            f"- 候选总数 {discovery_stats.get('total_discovered', 0)}",
            f"- 已在库 {discovery_stats.get('already_in_library', 0)}",
            f"- 未过质量门 {discovery_stats.get('gate_failed', 0)}",
            f"- **入库 {discovery_stats.get('added', 0)} 篇**",
            "",
        ]
    
    # 评分概览
    if cards:
        passed = [pc for pc in cards if pc[1].pass_threshold]
        lines.append(f"## 📊 评分结果({len(passed)}/{len(cards)} 通过阈值)")
        for paper, card in sorted(cards, key=lambda x: x[1].final_score, reverse=True):
            mark = "✓" if card.pass_threshold else "·"
            lines.append(
                f"- {mark} **{card.final_score:.0f}** "
                f"[{paper.source_id}] {paper.title}"
            )
            if card.relevance_reason:
                lines.append(f"  - {card.relevance_reason}")
        lines.append("")
    
    # 深读
    if deep_reports:
        lines.append(f"## 📖 今日深读(Top {len(deep_reports)})")
        for paper, card, deep, report_path in deep_reports:
            lines.append("")
            lines.append(f"### {paper.title}  ·  {card.final_score:.0f}/100")
            lines.append("")
            lines.append(f"- arxiv: `{paper.source_id}`")
            lines.append(f"- 完整报告: `{report_path.name}`")
            lines.append("")
            
            # 容错:DeepReading 字段名可能略变,用 getattr
            for field, label in [
                ("one_liner", "**一句话总结**"),
                ("motivation", "**研究动机**"),
            ]:
                val = getattr(deep, field, None)
                if val:
                    lines.append(f"{label}: {val}")
                    lines.append("")
            
            contributions = getattr(deep, "contributions", None)
            if contributions:
                lines.append("**核心贡献**:")
                for c in contributions:
                    lines.append(f"- {c}")
                lines.append("")
            
            relevance = getattr(deep, "personal_relevance", None)
            if relevance:
                lines.append("**与我的研究**:")
                excerpt = relevance if len(relevance) <= 500 else relevance[:500] + "..."
                lines.append(excerpt)
                lines.append("")
    
    path.write_text("\n".join(lines), encoding="utf-8")


async def main():
    args = parse_args()
    today = datetime.now().strftime("%Y-%m-%d")
    
    print(f"\n━━━━━━━ Daily Run · {today} ━━━━━━━━━━━━━━━━━━━━")
    
    # 加载包
    try:
        pkg = load_package(args.package) if args.package else load_default_package()
    except Exception as e:
        print(f"❌ 加载包失败: {e}")
        sys.exit(1)
    print(f"📦 研究包: {pkg.name}\n")
    
    library = PaperLibrary()
    
    # 三步走
    discovery_stats = {}
    if not args.skip_discover:
        discovery_stats = await step_discover(library, pkg)
    else:
        print("⏭  跳过 discover (--skip-discover)\n")
    
    cards = await step_score(library, pkg, args.limit, args.threshold)
    deep_reports = await step_deepread(cards, pkg, args.top_n, args.threshold)
    
    # 写简报
    print("━━━ 生成简报 ━━━")
    DAILY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily_md = DAILY_OUTPUT_DIR / f"{today}.md"
    write_daily_report(daily_md, today, pkg, discovery_stats, cards, deep_reports)
    print(f"📄 简报: {daily_md}\n")
    
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"✅ Daily run 完成")
    print(f"   入库: {discovery_stats.get('added', 0)} 篇")
    print(f"   评分: {len(cards)} 篇")
    print(f"   深读: {len(deep_reports)} 篇")
    print(f"   简报: {daily_md}")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


if __name__ == "__main__":
    asyncio.run(main())