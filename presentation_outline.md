# Presentation outline (~20 min)

**Format:** screen-share `workbook.html` (scroll through it as you talk) — optionally 2–3 title slides. Speak in your own words; bullets are prompts, not a script (rubric penalizes presentations that feel auto-generated). Times are targets; total ≈ 20 min. Speaker split is a suggestion for 4 people — merge if fewer.

---

## Intro + Section 1: Predictive task — Speaker 1 (~3.5 min)
Notebook: title cell → "1. Predictive task"
- Hook: pro draft = 10 bans, 10 picks; coaches prep "what will they pick next?" → we build a recommender for that.
- Task: given draft state → rank all **legal** champions for the next pick. One correct answer per query.
- Personalization: the "user" is the drafting team + its players (pros have small pools).
- Metrics: Hit@1/5/10 + MRR. Why not accuracy only (too harsh, coaches prep a shortlist)? Why not AUC (dominated by easy off-meta negatives)?
- Baselines preview: random, popularity, meta, role-aware meta, player pool, co-occurrence, BPR.
- Validity: **temporal split** + **causal features** (only past games). Test set includes Worlds 2026.

## Section 2: Data & EDA — Speaker 2 (~5 min)
Notebook: "2. Data" through "EDA takeaways"
- Oracle's Elixir: free yearly CSVs of pro games from Riot esports data; 12 rows/game. We use 2025 + 2026 (~240k rows → ~17.7k clean games, 50+ leagues).
- Processing (spend time here — it's the non-obvious part):
  - Picks are stored per team; we **reconstruct the interleaved draft order** (A1 B1 B2 A2 A3 B3 | B4 A4 A5 B5).
  - **First selection rule (2026):** ~30% of games red side picks first → use `firstPick` column, don't assume blue.
  - **Fearless Draft:** champion reuse within a series is 0.000 → every league is Fearless → up to 40 champions locked in game 5. We detect series and remove those champions.
  - Dropped leagues whose pick order looks like role order (bad data).
- Plots to show + one sentence each:
  - games per league / month
  - long-tail popularity (top-10 champs ≈ big share of picks), highest presence
  - meta-shift heatmap by patch → popularity must be *recent*
  - player pool concentration → personalization should help
  - role-by-slot heatmap → slot + open roles constrain the pick
  - blue side 53.6% win rate; first-pick team 52.4%

## Section 3: Modeling — Speaker 3 (~5 min)
Notebook: "3. Modeling" through "Model trade-offs"
- Formulation: query = (draft state, team, slot); candidates = legal champs; score & rank (implicit-feedback recsys from class).
- Feature table: walk through each row and the course concept it maps to (popularity, temporal decay, user history, co-occurrence/Markov, BPR).
- Causal streaming pipeline: compute features from past games → record event → update counts. Explain `Decayed` class (exponential half-life).
- BPR: player × champion, trained on 2025 only; AUC 0.92 on 2026 picks (sanity check).
- Learned rankers: pointwise LTR = logistic regression & gradient-boosted trees on (true pick + 20 sampled legal negatives). Tuned on validation MRR.
- Be upfront about the leak/simplification: we assume roles of *earlier* picks are known (flex picks make this optimistic).
- Trade-offs slide/cell: simple vs. personalized vs. learned; linear vs. trees.

## Section 4: Evaluation — Speaker 4 (~4.5 min)
Notebook: "4. Evaluation" through side study
- Main results table (test, ~10.5k picks, ~151 legal champions on average):

  | Model | Hit@1 | Hit@5 | Hit@10 | MRR |
  |---|---|---|---|---|
  | Random | .006 | .032 | .064 | .036 |
  | Global popularity | .025 | .145 | .264 | .108 |
  | Recent meta | .064 | .265 | .444 | .180 |
  | Role-aware meta | .098 | .418 | .641 | .256 |
  | Player pool | .090 | .315 | .497 | .213 |
  | Co-occurrence | .100 | .200 | .294 | .171 |
  | BPR | .045 | .193 | .321 | .135 |
  | **LogReg ranker** | .228 | .568 | .750 | .386 |
  | **GBT ranker** | **.240** | **.596** | **.778** | **.403** |

- Talking points: recent meta ≫ all-time popularity (meta moves fast); learned ranker ~+0.15 MRR over best baseline, bootstrap CI excludes 0.
- Breakdowns: MRR by slot (later picks easier: fewer open roles + more context), by game in series (Fearless), subgroups — support picks easiest (bot/sup duo synergy), top hardest (counterpick role); cold players much harder.
- Ablation: co-occurrence most important, then slot prior, player pool, meta. BPR & team pool add ~0 (redundant with raw player counts) — honest negative result.
- Worlds example drafts: model top-5 vs actual.
- **Robustness (§4.1): what if roles are unknown (flex picks)?** Retrain with role-agnostic features → GBT MRR 0.403 → 0.359, Hit@5 0.60 → 0.54; still ≫ recent meta (0.180). Biggest drop at last picks (B5 0.43 → 0.32), almost none at first pick. Without roles, LogReg (0.370) beats GBT (0.359) — trees relied on role interactions. Good "we checked our own assumption" moment.
- Side study (win prediction): always-blue 53.9%, draft-only 58.1% / AUC .61, Elo 63.9% / AUC .68, Elo+draft AUC .69 → who's playing matters far more than what they pick.

## Section 5: Related work + conclusion — Speaker 1 (~2 min)
Notebook: "5. Related work" + "Conclusion"
- DraftRec (WWW 2022): closest work, solo-queue, Transformer, personalization helps — we agree, but draft context matters at least as much in pro play.
- Dota 2 next-pick prediction (Summerville et al., AIIDE 2016), association-rule hero recommendation (Hanke & Chaimowicz, AIIDE 2017), MCTS drafting (Chen et al., RecSys 2018), draft-based win prediction with factorization machines (Semenov et al., AIST 2016). All citations verified.
- Course methods: BPR, FPMC/Markov, temporal dynamics.
- Limitations & future work: flex picks, static BPR, no ban modeling, sequence models (SASRec).

---

## Submission checklist
- [ ] Record (Zoom → mp4), upload to Google Drive, set "Anyone with the link".
- [ ] Paste link into `video_url.txt` (single line).
- [ ] Submit `workbook.html` + `video_url.txt` to Gradescope.
- [ ] Peer grading next week (`responses.txt`).
