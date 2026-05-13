# PyMane: Papers You May Need

> Daily discovery + LLM-scored relevance + auto deep-read for academic papers.  
> 每天自动抓论文 + 按你的研究方向打分 + 深度阅读最相关的几篇,生成研究简报。

PyMane is a daily orchestrator that:

1. **Discovers** new papers from Hugging Face Daily Papers + arXiv recent submissions  
2. **Filters** through a quality gate (must have GitHub URL or top-conference signal)  
3. **Scores** each paper's relevance to YOUR research direction using LLM  
4. **Reads** top-N papers deeply (structured summaries: motivation / contributions / method / limitations)  
5. **Produces** a daily research briefing in markdown  

You write your research direction once (as a "**research package**" = notes + core papers + keywords). PyMane handles the rest, every day.

## What's distinctive

- **Research packages**: structured research profiles. Multi-package supported — you can compare a paper's relevance from multiple angles (your direction vs your advisor's vs a labmate's), output as a comparison table.
- **Two-stage filtering**: quality gate at ingestion (hard binary filter), LLM relevance at scoring time (soft per-user ranking).
- **Cost transparent**: every LLM call prints ¥ cost. Default DeepSeek model is fast and cheap.
- **Extensible providers**: BaseLLMProvider abstraction; DeepSeek default, Claude stub included, easy to add others.

## Quickstart

### Prerequisites
- Python 3.12+
- PostgreSQL 15+
- A DeepSeek API key (recommended; alternatives possible)

### Install

```bash
git clone https://github.com/<your-username>/PyMane.git
cd PyMane
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .\.venv\Scripts\Activate.ps1     # Windows PowerShell
pip install -e .
```

### Configure

Create a `.env` file at project root:

```env
AUTOTUBER_DEEPSEEK_API_KEY=sk-...
AUTOTUBER_GITHUB_TOKEN=ghp_...          # optional but recommended
AUTOTUBER_DB_HOST=localhost
AUTOTUBER_DB_PORT=5432
AUTOTUBER_DB_USER=postgres
AUTOTUBER_DB_PASSWORD=...
AUTOTUBER_DB_NAME=pymane
```

Then init DB:

```bash
python scripts/init_db.py
```

### Define your research package

Edit `data/user_context/packages/default/`:

- **`notes.md`** — your research direction, current progress, ideas (free text)
- **`keywords.txt`** — arXiv search keywords, one per line
- **`core_papers.txt`** — arxiv IDs of papers most important to you (one per line)
- **`reference_papers.txt`** — papers for background/comparison
- **`package.toml`** — metadata (`name`, `description`, `is_default = true`)

### Run

```bash
# One-shot: full daily pipeline (discover → score → top-3 deep read → briefing)
python scripts/daily_run.py

# Just discover and add to library
python scripts/discover.py

# Score and rank papers in library
python scripts/score_papers.py --from-library --top 10

# Multi-package comparison (default vs another)
python scripts/score_papers.py --from-library --packages default,labmate --top 10

# Just deep-read one paper
python scripts/check_research.py <arxiv_id>
```

## Architecture

```
src/autotuber/
├── llm/                 LLM abstraction (DeepSeek default, Claude stub)
├── sources/             paper fetching (arxiv, with cache)
├── discovery/           candidate paper discovery
│   ├── hf_daily.py      Hugging Face Daily Papers
│   ├── arxiv_latest.py  arXiv recent by category + keywords
│   ├── quality_gate.py  hard filter (github URL or conf signal)
│   └── orchestrator.py  run all sources, dedup, gate, ingest
├── scoring/             multi-dim paper scoring
│   ├── github_checker.py
│   ├── conference.py
│   ├── lab_matcher.py
│   └── scorer.py
├── packages/            research package abstraction
├── agents/              paper reader, content composer
├── library.py           Repository over PostgreSQL topics table
└── db/models.py         SQLModel schema

scripts/
├── daily_run.py         end-to-end orchestrator (the main one)
├── discover.py          run discovery only
├── score_papers.py      score papers (CLI / file / library / multi-package)
├── check_research.py    deep-read one paper
├── show_library.py      browse the library
└── init_db.py
```

## Roadmap

- [x] HF Daily + arxiv recent discovery
- [x] Quality gate (GitHub URL / conference signal)
- [x] LLM-based relevance scoring with research packages
- [x] Multi-package comparison mode
- [x] Deep-read top-N + research report generation
- [x] Daily orchestrator (`daily_run.py`)
- [ ] Anthropic Claude provider (stub in `llm/providers/claude.py`)
- [ ] OpenReview source
- [ ] Auto-extract author affiliations (lab matching beyond abstract regex)
- [ ] RedNote (小红书) content composer → will release as **autotuber**

## Cost guide

Approximate per-day cost (with DeepSeek):

| Scale | Estimate |
|---|---|
| 30 papers scored | ¥0.27 |
| Top-3 deep read | ¥0.03 |
| **Daily total** | **~¥0.30** |
| Monthly | ~¥9 |

(Costs scale with your research package's `notes.md` size — larger context = better relevance judgment but higher token cost.)

## License

MIT — see [LICENSE](./LICENSE).

## Acknowledgments

Built with [DeepSeek](https://www.deepseek.com/), [arxiv-py](https://github.com/lukasschwab/arxiv.py), [Hugging Face Daily Papers](https://huggingface.co/papers).
