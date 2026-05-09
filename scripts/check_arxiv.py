"""临时脚本:测试从 arxiv 抓取一篇论文。

用法:
    python scripts/check_arxiv.py 2501.12345
    python scripts/check_arxiv.py https://arxiv.org/abs/2501.12345
"""
import sys

from autotuber.sources.arxiv import ArxivSource


def main():
    # 默认测试 paper:'Attention Is All You Need'(Transformer 原论文,1706.03762)
    # 这篇必然存在,适合做 sanity check
    paper_id = sys.argv[1] if len(sys.argv) > 1 else "1706.03762"
    
    print(f"从 arxiv 抓取: {paper_id}\n")
    
    source = ArxivSource()
    paper = source.fetch_by_id(paper_id)
    
    print("=" * 70)
    print(f"标题: {paper.title}")
    print(f"分类: {', '.join(paper.categories)}")
    print(f"主分类: {paper.raw.get('primary_category', '?')}")
    print(f"发表: {paper.published_at}")
    print(f"更新: {paper.updated_at}")
    print(f"评论: {paper.comments or '(无 comments 字段)'}")
    print(f"PDF:  {paper.pdf_url}")
    print(f"页面: {paper.abs_url}")
    print()
    
    # 作者:多就缩写
    if len(paper.authors) <= 5:
        print(f"作者({len(paper.authors)}): {', '.join(paper.authors)}")
    else:
        print(f"作者({len(paper.authors)}): {', '.join(paper.authors[:3])}, ..., "
              f"{paper.authors[-1]}")
    print()
    
    # 摘要太长就截断
    abstract = paper.abstract
    if len(abstract) > 400:
        abstract = abstract[:400] + "..."
    print("摘要:")
    print(abstract)
    print("=" * 70)
    print(f"\n✓ 抓取成功 source={paper.source} source_id={paper.source_id}")


if __name__ == "__main__":
    main()