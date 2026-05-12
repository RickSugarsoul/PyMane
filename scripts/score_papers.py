"""
对论文打分,输出排序后的评分报告。

四种模式:
    # 模式 A: 命令行参数
    python scripts/score_papers.py 2506.05328 2502.12345
    
    # 模式 B: 文本文件
    python scripts/score_papers.py --file data/inputs/today.txt
    
    # 模式 C: 从库里挑未评分的
    python scripts/score_papers.py --from-library --limit 10
    
    # 模式 D: 多包对比表(任一其他模式都能叠加)
    python scripts/score_papers.py --from-library --packages default,agentic_rl --top 10

调阈值: 任何模式都可 --threshold N
显示前 N 名(无视阈值): --top N
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from autotuber.config import PROJECT_ROOT
from autotuber.sources.arxiv import ArxivSource
from autotuber.sources.base import Paper
from autotuber.llm.router import build_router
from autotuber.scoring.scorer import PaperScorer
from autotuber.scoring.base import ScoreCard
from autotuber.library import PaperLibrary
from autotuber.packages.loader import load_package, load_default_package


OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "scoring"


# === 参数解析 ===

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
    parser.add_argument(
        "--package", default=None,
        help="单包模式:使用哪个研究包",
    )
    parser.add_argument(
        "--packages", default=None,
        help="多包模式:逗号分隔包名,如 default,agentic_rl(会覆盖 --package)",
    )
    parser.add_argument(
        "--top", type=int, default=None,
        help="无视阈值,只显示前 N 名",
    )
    parser.add_argument(
        "--rescore", action="store_true",
        help="from-library 模式下也包括已评分的论文(重评)",
    )
    return parser.parse_args()


def parse_input_file(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    return ids


# === 论文收集 ===

def collect_papers(args) -> tuple[list[Paper], list[str]]:
    """根据 args 收集要评分的论文。返回 (papers, labels)。"""
    papers, labels = [], []
    
    if args.from_library:
        # 模式 C
        lib = PaperLibrary()
        if args.rescore:
            topics = lib.list_recent(limit=args.limit)   # 全部,包括已评分
        else:
            topics = lib.list_unscored(limit=args.limit) # 默认只未评分
        if not topics:
            print("📭 库里没有未评分的论文")
            return [], []
        print(f"📚 库里挑了 {len(topics)} 篇未评分论文")
        for t in topics:
            if not t.raw_data:
                print(f"   ⚠️ {t.source_id} 没有 raw_data,跳过")
                continue
            try:
                paper = Paper.model_validate_json(t.raw_data)
                papers.append(paper)
                labels.append(f"{t.source}/{t.source_id}")
            except Exception as e:
                print(f"   ⚠️ {t.source_id} 反序列化失败: {e}")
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
        
        source = ArxivSource()
        for paper_id in ids:
            try:
                paper = source.fetch_by_id(paper_id)
                papers.append(paper)
                labels.append(f"arxiv/{paper.source_id}")
            except Exception as e:
                print(f"   ⚠️ 抓取 {paper_id} 失败: {e}")
    
    return papers, labels


# === 主流程 ===

async def main():
    args = parse_args()
    
    # 1. 加载包(单包或多包)
    try:
        if args.packages:
            pkg_names = [n.strip() for n in args.packages.split(",") if n.strip()]
            packages = [load_package(n) for n in pkg_names]
        elif args.package:
            packages = [load_package(args.package)]
        else:
            packages = [load_default_package()]
    except Exception as e:
        print(f"❌ 加载包失败: {e}")
        sys.exit(1)
    
    is_multi = len(packages) > 1
    if is_multi:
        print(f"📦 多包对比模式: {', '.join(p.name for p in packages)}")
    else:
        pkg = packages[0]
        print(f"📦 研究包: {pkg.name}")
        print(
            f"   核心论文 {len(pkg.core_paper_ids)} 篇 | "
            f"参考论文 {len(pkg.reference_paper_ids)} 篇"
        )
        print(f"📋 用户档案 {len(pkg.to_llm_context())} 字 (来自 '{pkg.name}')")
    print()
    
    # 2. 收集要评分的论文
    papers, labels = collect_papers(args)
    if not papers:
        sys.exit(0)
    
    print(f"📥 共 {len(papers)} 篇待评分,阈值 {args.threshold}\n")
    
    # 3. 打分(每篇 × 每个包)
    scorer = PaperScorer(build_router())
    library = PaperLibrary()
    
    # multi_cards[i] = {pkg_name: ScoreCard} — 哪怕单包也用这个结构,统一处理
    multi_cards: list[dict[str, ScoreCard]] = []
    
    for i, (paper, label) in enumerate(zip(papers, labels), 1):
        print(f"[{i}/{len(papers)}] {label}")
        print(f"   📚 {paper.title[:60]}")
        
        paper_results: dict[str, ScoreCard] = {}
        for p in packages:
            ctx = p.to_llm_context()
            try:
                card = await scorer.score(paper, ctx, threshold=args.threshold)
                paper_results[p.name] = card
            except Exception as e:
                print(f"   ❌ 包 {p.name} 打分失败: {e}")
        
        if not paper_results:
            print()
            continue
        
        multi_cards.append(paper_results)
        
        # 控制台行内 summary
        if is_multi:
            summary = " | ".join(
                f"{name}: {c.final_score:.0f}"
                for name, c in paper_results.items()
            )
            print(f"   {summary}")
        else:
            c = next(iter(paper_results.values()))
            mark = "✓" if c.pass_threshold else "✗"
            print(f"   {mark} {c.final_score:.1f}/100")
        
        # 回写库(用 packages 列表里第一个包的分数)
        primary = paper_results.get(packages[0].name)
        if primary:
            try:
                library.save_score(
                    source=paper.source,
                    source_id=paper.source_id,
                    score=primary.final_score,
                    reason=primary.relevance_reason,
                )
            except Exception as e:
                print(f"   ⚠️ save_score 失败: {e}")
        print()
    
    if not multi_cards:
        sys.exit(1)
    
    # 4. 排序:按每行最高分降序
    multi_cards.sort(
        key=lambda d: max(c.final_score for c in d.values()),
        reverse=True,
    )
    
    # 5. 保存(分单包/多包两种输出格式)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if is_multi:
        json_path = OUTPUT_DIR / f"{timestamp}_multi.json"
        md_path = OUTPUT_DIR / f"{timestamp}_multi.md"
        save_multi_json(multi_cards, json_path)
        save_multi_markdown(
            multi_cards, md_path,
            [p.name for p in packages],
            args.threshold, top_n=args.top,
        )
    else:
        # 单包:把 multi_cards 拍平回 list[ScoreCard],走老格式
        cards = [next(iter(d.values())) for d in multi_cards]
        json_path = OUTPUT_DIR / f"{timestamp}.json"
        md_path = OUTPUT_DIR / f"{timestamp}.md"
        save_json(cards, json_path)
        save_markdown(cards, md_path, args.threshold, top_n=args.top)
    
    # 6. 总结
    total_cost = sum(c.cost_cny for d in multi_cards for c in d.values())
    print("=" * 70)
    if is_multi:
        print(f"📊 完成: {len(multi_cards)} 篇 × {len(packages)} 包评分")
    else:
        pass_count = sum(
            1 for d in multi_cards
            if next(iter(d.values())).pass_threshold
        )
        print(f"📊 完成: {pass_count}/{len(multi_cards)} 通过阈值")
    print(f"💰 总花费: ¥{total_cost:.4f}")
    print(f"📄 报告: {md_path}")
    print("=" * 70)


# === 单包输出(沿用之前格式) ===

def save_json(cards: list[ScoreCard], path: Path):
    data = [c.model_dump(mode="json") for c in cards]
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_markdown(
    cards: list[ScoreCard], path: Path,
    threshold: int, top_n: Optional[int] = None,
):
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# 论文评分报告 · {date_str}", ""]
    
    if top_n is not None:
        # Top-N 模式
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
        # 阈值模式
        passed = [c for c in cards if c.pass_threshold]
        failed = [c for c in cards if not c.pass_threshold]
        lines.append(
            f"阈值 ≥ {threshold} | 共 {len(cards)} 篇 | 通过 {len(passed)}"
        )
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


def _format_card(c: ScoreCard, rank: int, passed: bool) -> str:
    pub = f"已发表 ({c.conference_name})" if c.is_published else "arxiv-only"
    w = c.weights_used
    gh = (
        f"✓ {c.github_url}" if c.github_alive
        else (f"✗ {c.github_url}" if c.github_url else "✗ 未找到")
    )
    lab = f"匹配: {', '.join(c.matched_labs)}" if c.matched_labs else "未匹配"
    block = [
        f"### {rank}. {c.paper_title} — **{c.final_score:.1f}/100**", "",
        f"- arxiv ID: `{c.paper_source_id}`",
        f"- 类型: {pub}",
        f"- 权重: 相关性 {w.get('relevance',0)*100:.0f}% / "
        f"GitHub {w.get('github',0)*100:.0f}% / "
        f"重点单位 {w.get('lab',0)*100:.0f}%",
        f"- 子分数:",
        f"  - 相关性 {c.relevance_score:.0f}/100 — {c.relevance_reason or '无'}",
        f"  - GitHub {c.github_score:.0f}/100 — {gh}",
        f"  - 重点单位 {c.lab_score:.0f}/100 — {lab}",
    ]
    if passed:
        block.append(
            f"- ▶️ 深读: `python scripts/check_research.py {c.paper_source_id}`"
        )
    block.append("")
    return "\n".join(block)


# === 多包输出(新格式) ===

def save_multi_json(multi_cards: list[dict], path: Path):
    data = []
    for paper_results in multi_cards:
        first = next(iter(paper_results.values()))
        data.append({
            "source_id": first.paper_source_id,
            "title": first.paper_title,
            "scores": {
                pname: card.model_dump(mode="json")
                for pname, card in paper_results.items()
            },
        })
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_multi_markdown(
    multi_cards: list[dict], path: Path,
    package_names: list[str], threshold: int,
    top_n: Optional[int] = None,
):
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# 多包评分报告 · {date_str}", "",
        f"比较包: " + ", ".join(f"`{n}`" for n in package_names),
        f"阈值 ≥ {threshold} | 共 {len(multi_cards)} 篇评分", "",
    ]
    
    display = multi_cards[:top_n] if top_n else multi_cards
    
    # 概览表
    lines.append("## 评分概览")
    lines.append("")
    pkg_headers = " | ".join(f"**{n}**" for n in package_names)
    align_cells = " | ".join(["---:"] * len(package_names))
    lines.append(f"| # | 论文 | {pkg_headers} | Best |")
    lines.append(f"|---|---|{align_cells}|---:|")
    
    for i, paper_results in enumerate(display, 1):
        sample = next(iter(paper_results.values()))
        title = sample.paper_title[:42]
        if len(sample.paper_title) > 42:
            title += "..."
        
        max_score = max(c.final_score for c in paper_results.values())
        
        score_cells = []
        for pname in package_names:
            if pname in paper_results:
                s = paper_results[pname].final_score
                if s == max_score:
                    score_cells.append(f"**{s:.0f}**")
                else:
                    score_cells.append(f"{s:.0f}")
            else:
                score_cells.append("—")
        
        cols = " | ".join(score_cells)
        lines.append(
            f"| {i} | [{sample.paper_source_id}] {title} | {cols} | {max_score:.0f} |"
        )
    
    lines.append("")
    
    # 详细信息
    lines.append("## 详细打分")
    lines.append("")
    for i, paper_results in enumerate(display, 1):
        sample = next(iter(paper_results.values()))
        lines.append(f"### {i}. {sample.paper_title}")
        lines.append("")
        lines.append(f"- arxiv ID: `{sample.paper_source_id}`")
        for pname in package_names:
            if pname not in paper_results:
                continue
            c = paper_results[pname]
            mark = "✓" if c.pass_threshold else "✗"
            lines.append("")
            lines.append(f"#### 包 `{pname}` — {c.final_score:.1f}/100 {mark}")
            lines.append(
                f"- 相关性 {c.relevance_score:.0f}/100 — "
                f"{c.relevance_reason or '无'}"
            )
            lines.append(
                f"- GitHub {c.github_score:.0f}/100,"
                f"重点单位 {c.lab_score:.0f}/100"
            )
        lines.append("")
    
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())