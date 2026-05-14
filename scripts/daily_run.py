"""每日编排 V2:多包独立运行版。

每次 run:
- 1 次 discover(共用,所有包都看新论文池)
- 每个包独立 score / deepread / xhs / 写自己的简报
- default 包: 输出走原路径(data/outputs/daily/{date}.md 等)
- 非 default 包: 输出走 {type}/{pkg_name}/... 子路径

用法:
    python scripts/daily_run.py                          # 处理所有包
    python scripts/daily_run.py --package default        # 只处理某一个(调试)
    python scripts/daily_run.py --skip-discover          # 跳过抓取
    python scripts/daily_run.py --skip-xhs               # 全局跳过 xhs
    python scripts/daily_run.py --top-n 5
    python scripts/daily_run.py --limit 50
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
from autotuber.packages.loader import load_package
from autotuber.scoring.scorer import PaperScorer
from autotuber.llm.router import build_router
from autotuber.sources.base import Paper
from autotuber.agents.paper_reader.reader import PaperReader
from autotuber.agents.content_composer.research import ResearchComposer
from autotuber.agents.content_composer.paper import XhsPaperComposer


DAILY_OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "daily"
RESEARCH_OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "research"
XHS_OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "xhs"
PACKAGES_DIR = PROJECT_ROOT / "data" / "user_context" / "packages"


def parse_args():
    parser = argparse.ArgumentParser(description="每日编排 V2:多包独立运行")
    parser.add_argument(
        "--package", default=None,
        help="只处理指定的某一个包(默认:处理所有包)",
    )
    parser.add_argument(
        "--skip-discover", action="store_true",
        help="跳过新论文抓取",
    )
    parser.add_argument(
        "--skip-xhs", action="store_true",
        help="跳过小红书改写",
    )
    parser.add_argument(
        "--limit", type=int, default=20,
        help="每个包评分多少篇未评分论文(默认 20)",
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


def list_all_packages():
    """枚举 data/user_context/packages/ 下所有有 package.toml 的目录。"""
    if not PACKAGES_DIR.exists():
        return []
    
    names = sorted(
        d.name for d in PACKAGES_DIR.iterdir()
        if d.is_dir() and (d / "package.toml").exists()
    )
    
    pkgs = []
    for name in names:
        try:
            pkgs.append(load_package(name))
        except Exception as e:
            logger.warning(f"加载包 {name} 失败,跳过: {e}")
    
    # default 包排在最前面(方便看输出)
    pkgs.sort(key=lambda p: (not getattr(p, "is_default", False), p.name))
    return pkgs


async def step_discover(library):
    """全局 discover:抓新论文入库。所有包共享这次的发现结果。"""
    print("━━━ Step 1: 发现新论文(全局) ━━━")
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
        logger.exception("Discovery 异常")
        print(f"⚠️  Discovery 失败({e}),继续到评分\n")
        return {}


async def process_package(library, pkg, args, today, discovery_stats):
    """对一个包跑完整管线:score → deepread → xhs → 写简报。
    
    返回该包本次运行的摘要 dict。
    """
    is_default = getattr(pkg, "is_default", False)
    tag = "默认" if is_default else "非默认"
    
    print(f"\n══════════ 📦 {pkg.name}({tag}) ══════════")
    
    # ---- Score ----
    cards = await _score_for_package(library, pkg, args, is_default)
    
    # ---- Deepread top N ----
    deep_reports = await _deepread_for_package(cards, pkg, args, is_default)
    
    # ---- XHS ----
    xhs_drafts = []
    if not args.skip_xhs:
        xhs_drafts = await _xhs_for_package(deep_reports, pkg, today, is_default)
    else:
        print(f"  ⏭  跳过 xhs 改写\n")
    
    # ---- Write simrep ----
    simrep_path = _simrep_path_for(pkg, today, is_default)
    simrep_path.parent.mkdir(parents=True, exist_ok=True)
    write_daily_report(
        simrep_path, today, pkg, discovery_stats,
        cards, deep_reports, xhs_drafts,
    )
    print(f"  📄 简报: {simrep_path}\n")
    
    return {
        "pkg_name": pkg.name,
        "is_default": is_default,
        "scored": len(cards),
        "deepread": len(deep_reports),
        "xhs": len(xhs_drafts),
        "simrep_path": simrep_path,
    }


async def _score_for_package(library, pkg, args, is_default: bool):
    """该包独立评分。结果写 paper_scores 表(default 额外写 topics.latest_score)。"""
    print(f"  ━━━ Step 2: 评分(本包未评分) ━━━")
    
    topics = library.list_unscored_by_package(pkg.name, limit=args.limit)
    if not topics:
        print(f"  📭 本包没有未评分论文\n")
        return []
    
    print(f"  📊 共 {len(topics)} 篇待评分")
    scorer = PaperScorer(build_router())
    ctx = pkg.to_llm_context()
    cards = []
    
    for i, t in enumerate(topics, 1):
        if not t.raw_data:
            continue
        try:
            paper = Paper.model_validate_json(t.raw_data)
        except Exception as e:
            print(f"    [{i}/{len(topics)}] {t.source_id} 反序列化失败: {e}")
            continue
        
        try:
            card = await scorer.score(paper, ctx, threshold=args.threshold)
            cards.append((paper, card))
            
            # 主存储:多包评分表
            library.save_package_score(
                source=paper.source,
                source_id=paper.source_id,
                package_name=pkg.name,
                score=card.final_score,
                reason=card.relevance_reason,
            )
            
            # 副存储:default 包同步更新 topics.latest_score(兼容已有查询)
            if is_default:
                library.save_score(
                    source=paper.source,
                    source_id=paper.source_id,
                    score=card.final_score,
                    reason=card.relevance_reason,
                )
            
            mark = "✓" if card.pass_threshold else "·"
            print(f"    [{i}/{len(topics)}] {mark} {card.final_score:.0f} {paper.title[:55]}")
        except Exception as e:
            print(f"    [{i}/{len(topics)}] ❌ {paper.source_id}: {e}")
    
    print()
    return cards


async def _deepread_for_package(cards, pkg, args, is_default: bool):
    """该包的 top N 做深读。非 default 包的报告 move 到子目录。"""
    print(f"  ━━━ Step 3: Top {args.top_n} 深读 ━━━")
    
    cards.sort(key=lambda pc: pc[1].final_score, reverse=True)
    qualified = [pc for pc in cards if pc[1].pass_threshold][:args.top_n]
    
    if not qualified:
        print(f"  📭 没有评分 >= {args.threshold} 的论文,跳过深读\n")
        return []
    
    reader = PaperReader(build_router())
    composer = ResearchComposer()
    ctx = pkg.to_llm_context()
    
    # 非 default 包的研究报告子目录
    research_subdir = None
    if not is_default:
        research_subdir = RESEARCH_OUTPUT_DIR / pkg.name
        research_subdir.mkdir(parents=True, exist_ok=True)
    
    reports = []
    for paper, card in qualified:
        print(f"    📖 {paper.source_id} ({card.final_score:.0f}/100) · {paper.title[:55]}")
        try:
            deep = await reader.read(paper, ctx)
            report = composer.compose(deep)
            original_path = Path(report.file_path)
            
            # 非 default 包:把文件移到子目录,避免和 default 撞同名
            if research_subdir is not None:
                new_path = research_subdir / original_path.name
                original_path.rename(new_path)
                report_path = new_path
            else:
                report_path = original_path
            
            reports.append((paper, card, deep, report_path))
            print(f"       ✓ {report_path.relative_to(PROJECT_ROOT)}")
        except Exception as e:
            logger.exception(f"[{pkg.name}] 深读失败")
            print(f"       ❌ {e}")
    
    print()
    return reports


async def _xhs_for_package(deep_reports, pkg, today: str, is_default: bool):
    """该包的深读结果改写成小红书草稿。非 default 包写到子目录。"""
    print(f"  ━━━ Step 4: 小红书改写 ━━━")
    
    if not deep_reports:
        print(f"  📭 没有深读结果,跳过 xhs\n")
        return []
    
    composer = XhsPaperComposer(build_router())
    
    if is_default:
        xhs_dir = XHS_OUTPUT_DIR / today
    else:
        xhs_dir = XHS_OUTPUT_DIR / pkg.name / today
    xhs_dir.mkdir(parents=True, exist_ok=True)
    
    drafts = []
    for paper, card, deep, report_path in deep_reports:
        print(f"    📱 {paper.source_id} · {paper.title[:55]}")
        try:
            content = await composer.compose(deep)
            
            safe_id = paper.source_id.replace("/", "_")
            file_path = xhs_dir / f"{safe_id}.md"
            file_path.write_text(_format_xhs_md(paper, content), encoding="utf-8")
            
            drafts.append((paper, card, content, file_path))
            print(f"       ✓ {file_path.relative_to(PROJECT_ROOT)}")
        except Exception as e:
            logger.exception(f"[{pkg.name}] xhs 失败")
            print(f"       ❌ {e}")
    
    print()
    return drafts


def _format_xhs_md(paper, content) -> str:
    """GeneratedContent → markdown(候选标题/正文/标签)。"""
    arxiv_url = f"https://arxiv.org/abs/{paper.source_id}"
    lines = [
        f"# {paper.title}",
        "",
        f"- 来源: `{paper.source_id}`",
        f"- arxiv: <{arxiv_url}>",
        "",
        "---",
        "",
        "## 候选标题",
        "",
    ]
    for i, t in enumerate(content.title_candidates, 1):
        lines.append(f"{i}. {t}")
    lines += [
        "",
        "---",
        "",
        "## 正文",
        "",
        content.body,
        "",
        "---",
        "",
        "## 标签",
        "",
        " ".join(f"#{t}" for t in content.tags),
        "",
    ]
    return "\n".join(lines)


def _simrep_path_for(pkg, today: str, is_default: bool) -> Path:
    """default → data/outputs/daily/{date}.md
       非 default → data/outputs/daily/{pkg_name}/{date}.md"""
    if is_default:
        return DAILY_OUTPUT_DIR / f"{today}.md"
    return DAILY_OUTPUT_DIR / pkg.name / f"{today}.md"


def write_daily_report(path, today, pkg, discovery_stats, cards, deep_reports, xhs_drafts):
    """写该包的每日简报。"""
    is_default = getattr(pkg, "is_default", False)
    tag = "默认" if is_default else "非默认"
    
    lines = [
        f"# 研究简报 · {today}",
        "",
        f"研究包: `{pkg.name}`({tag}) · {pkg.description}",
        "",
    ]
    
    if discovery_stats:
        lines += [
            "## 📡 今日发现(全局共享)",
            f"- 候选总数 {discovery_stats.get('total_discovered', 0)}",
            f"- 已在库 {discovery_stats.get('already_in_library', 0)}",
            f"- 未过质量门 {discovery_stats.get('gate_failed', 0)}",
            f"- **入库 {discovery_stats.get('added', 0)} 篇**",
            "",
        ]
    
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
    
    if deep_reports:
        lines.append(f"## 📖 今日深读(Top {len(deep_reports)})")
        for paper, card, deep, report_path in deep_reports:
            lines.append("")
            lines.append(f"### {paper.title}  ·  {card.final_score:.0f}/100")
            lines.append("")
            lines.append(f"- arxiv: `{paper.source_id}`")
            try:
                rel = report_path.relative_to(PROJECT_ROOT)
                lines.append(f"- 完整报告: `{rel}`")
            except ValueError:
                lines.append(f"- 完整报告: `{report_path.name}`")
            lines.append("")
            
            for field, label in [
                ("one_liner", "**一句话总结**"),
                ("one_line_summary", "**一句话总结**"),
                ("motivation", "**研究动机**"),
            ]:
                val = getattr(deep, field, None)
                if val:
                    lines.append(f"{label}: {val}")
                    lines.append("")
                    break  # 用第一个匹配的字段
            
            contributions = (
                getattr(deep, "contributions", None)
                or getattr(deep, "key_contributions", None)
            )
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
    
    if xhs_drafts:
        lines.append(f"## 📱 今日小红书草稿({len(xhs_drafts)} 篇)")
        for paper, card, content, file_path in xhs_drafts:
            lines.append("")
            lines.append(f"### [{paper.source_id}] {paper.title}")
            try:
                rel = file_path.relative_to(PROJECT_ROOT)
                lines.append(f"- 文件: `{rel}`")
            except ValueError:
                lines.append(f"- 文件: `{file_path.name}`")
            if content.title_candidates:
                lines.append("- 候选标题:")
                for t in content.title_candidates[:3]:
                    lines.append(f"  - {t}")
            if content.tags:
                lines.append("- 标签: " + " ".join(f"#{t}" for t in content.tags))
    
    path.write_text("\n".join(lines), encoding="utf-8")


async def main():
    args = parse_args()
    today = datetime.now().strftime("%Y-%m-%d")
    
    print(f"\n━━━━━━━ Daily Run V2 · {today} ━━━━━━━━━━━━━━━━━━━━")
    
    # ---- 加载包 ----
    all_packages = list_all_packages()
    if not all_packages:
        print("❌ 没有发现任何研究包(data/user_context/packages/ 是空的?)")
        sys.exit(1)
    
    if args.package:
        # 限定单包模式
        packages = [p for p in all_packages if p.name == args.package]
        if not packages:
            print(f"❌ 找不到包 '{args.package}'")
            print(f"   可用的包: {', '.join(p.name for p in all_packages)}")
            sys.exit(1)
    else:
        packages = all_packages
    
    print(f"📦 本次处理 {len(packages)} 个包: {', '.join(p.name for p in packages)}\n")
    
    library = PaperLibrary()
    
    # ---- Step 1: discover(全局) ----
    discovery_stats = {}
    if not args.skip_discover:
        discovery_stats = await step_discover(library)
    else:
        print("⏭  跳过 discover\n")
    
    # ---- Step 2-4: 每个包独立处理 ----
    summaries = []
    for pkg in packages:
        try:
            summary = await process_package(library, pkg, args, today, discovery_stats)
            summaries.append(summary)
        except Exception as e:
            logger.exception(f"包 {pkg.name} 处理失败")
            print(f"❌ 包 {pkg.name} 处理失败: {e}\n")
    
    # ---- 总结 ----
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"✅ Daily run 完成")
    print(f"   入库: {discovery_stats.get('added', 0)} 篇")
    for s in summaries:
        tag = "默认" if s["is_default"] else "非默认"
        print(
            f"   📦 {s['pkg_name']:<15}({tag}) | "
            f"评分 {s['scored']} · 深读 {s['deepread']} · xhs {s['xhs']}"
        )
        print(f"      简报: {s['simrep_path']}")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


if __name__ == "__main__":
    asyncio.run(main())