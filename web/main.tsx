import { useState } from "react";
import {
  Clapperboard,
  Users,
  Target,
  Compass,
  ChartNoAxesCombined,
} from "lucide-react";
import {
  mount,
  Shell,
  useApi,
  n,
  pct,
  query,
  Heading,
  Select,
  Waiting,
  Export,
  title,
  Metric,
} from "./shared";
import { Recommender } from "./Recommender";

type Meta = {
  run_id: string;
  mode: string;
  local_model_ready: boolean;
  algorithms: string[];
  splits: string[];
  slices: string[];
  k_values: number[];
  source_landing_url: string;
};
type Point = {
  algorithm: string;
  novelty_weight: number;
  diversity_weight: number;
  recall_at_k: number;
  ndcg_at_k: number;
  catalog_coverage_at_k: number;
  novelty_at_k_bits: number;
  diversity_at_k: number;
  head_rec_share: number;
  tail_rec_share: number;
};
type Row = Point & {
  n_users: number;
  recall_ci_low: number;
  recall_ci_high: number;
  recall_delta_vs_baseline: number;
  ndcg_ci_low: number;
  ndcg_ci_high: number;
  ndcg_delta_vs_baseline: number;
  hit_rate_at_k: number;
  fallback_rate: number;
  precision_at_k: number;
  mid_rec_share: number;
};
type Compare = { rows: Row[]; slice_description: string; k: number };
type Dataset = {
  relevance_threshold: number;
  bootstrap_samples: number;
  split_summary: {
    cutoff_timestamp_utc: string;
    n_train_events: number;
    n_test_events: number;
    n_warm_eval_users: number;
    n_cold_eval_users: number;
  };
  dataset_summary: {
    n_ratings: number;
    n_users: number;
    n_movies_catalog: number;
    rating_histogram: { rating: number; count: number }[];
  };
  cold_start_audit: {
    cold_user_share: number;
    cold_user_positive_event_share: number;
    cold_item_count: number;
    total_test_items: number;
    warm_item_recall_ceiling: number;
  };
};
const splitLabels: Record<string, string> = {
  global_chronological_strict: "Global time cutoff",
  per_user_chronological: "Per-user cutoff",
};
const names: Record<string, string> = {
  all_warm: "All warm users",
  cold_user: "Cold users",
  light_user: "Light users",
  medium_user: "Medium users",
  heavy_user: "Heavy users",
  head_item_targets: "Popular targets",
  mid_item_targets: "Mid-range targets",
  tail_item_targets: "Long-tail targets",
};
const delta = (v: number) =>
  v === 0 ? "0.00 pp" : (v > 0 ? "+" : "") + (v * 100).toFixed(2) + " pp";
function App() {
  const [tab, select] = useState("Benchmark");
  const meta = useApi<Meta>("/api/meta"),
    m = meta.data;
  return (
    <Shell
      name="TasteMap"
      logo={<Clapperboard />}
      tabs={["Benchmark", "Re-ranking", "Recommender", "Methods"]}
      tab={tab}
      setTab={select}
      source={
        <>
          Research use · <a href={m?.source_landing_url}>MovieLens small</a> ·
          Harper & Konstan (2015) · {m?.run_id}
        </>
      }
    >
      {!m ? (
        <Waiting {...meta} />
      ) : tab === "Benchmark" ? (
        <Benchmark m={m} />
      ) : tab === "Re-ranking" ? (
        <Explore m={m} />
      ) : tab === "Recommender" ? (
        <Recommender
          ready={m.local_model_ready}
          back={() => select("Benchmark")}
        />
      ) : (
        <Methods />
      )}
    </Shell>
  );
}
function Benchmark({ m }: { m: Meta }) {
  const [split, setSplit] = useState(m.splits[0]),
    [slice, setSlice] = useState("all_warm"),
    [k, count] = useState("10"),
    [base, compare] = useState("popularity");
  const [metric, change] = useState<"recall" | "ndcg">("recall");
  const state = useApi<Compare>(
      "/api/benchmark/compare?" + query({ split, slice, k, baseline: base }),
    ),
    d = state.data;
  const rows = d?.rows ?? [],
    eligible = rows[0]?.n_users ?? 0;
  const best = (key: "recall_at_k" | "catalog_coverage_at_k" | "ndcg_at_k") =>
    [...rows].sort((a, b) => b[key] - a[key])[0];
  const leader = (
    key: "recall_at_k" | "catalog_coverage_at_k" | "ndcg_at_k",
  ) => {
    const ties = rows.filter((r) => r[key] === best(key)[key]);
    return ties.length > 1
      ? ties.length + " methods tied"
      : title(ties[0].algorithm);
  };
  const point = (r: Row) => (metric === "recall" ? r.recall_at_k : r.ndcg_at_k);
  const low = (r: Row) =>
    metric === "recall" ? r.recall_ci_low : r.ndcg_ci_low;
  const high = (r: Row) =>
    metric === "recall" ? r.recall_ci_high : r.ndcg_ci_high;
  const max = Math.min(
    1,
    Math.max(1, ...rows.map((r) => Math.ceil(100 * high(r)))) / 100,
  );
  const label = metric === "recall" ? "Recall" : "NDCG";
  return (
    <>
      <Heading
        over="MovieLens   /   Offline evaluation"
        title="Recommendation benchmark"
        desc="Compare three ranking methods on future ratings. Change the audience or list size to see which results hold up."
      >
        {d && eligible > 0 && (
          <Export
            name="TasteMap benchmark"
            run={m.run_id}
            context={[
              splitLabels[split],
              names[slice],
              "K = " + k,
              "Baseline = " + title(base),
              "MovieLens small, Harper & Konstan (2015)",
            ].join(" | ")}
            headers={[
              "Model",
              "Users",
              "Recall",
              "Low 95%",
              "High 95%",
              "Recall delta",
              "NDCG",
              "Hit rate",
              "Coverage",
              "Diversity",
              "Novelty (bits)",
            ]}
            rows={rows.map((r) => [
              title(r.algorithm),
              r.n_users,
              r.recall_at_k,
              r.recall_ci_low,
              r.recall_ci_high,
              r.recall_delta_vs_baseline,
              r.ndcg_at_k,
              r.hit_rate_at_k,
              r.catalog_coverage_at_k,
              r.diversity_at_k,
              r.novelty_at_k_bits,
            ])}
          />
        )}
      </Heading>
      <div className="panel filters">
        <Select
          label="Evaluation split"
          items={m.splits.map((v) => [v, splitLabels[v]])}
          value={split}
          onChange={setSplit}
        />
        <Select
          label="Audience"
          value={slice}
          onChange={setSlice}
          items={m.slices.map((v) => [v, names[v]])}
        />
        <Select
          label="Baseline"
          items={m.algorithms.map((v) => [v, title(v)])}
          value={base}
          onChange={compare}
        />
        <div className="field">
          <span>List size (K)</span>
          <div className="seg">
            {m.k_values.map((v) => (
              <button
                key={v}
                aria-pressed={k === String(v)}
                onClick={() => count(String(v))}
              >
                {v}
              </button>
            ))}
          </div>
        </div>
      </div>
      {split === "per_user_chronological" && (
        <div className="callout">
          This sensitivity check splits each user’s ratings separately. Other
          users may contribute later events to training. Use the global cutoff
          for strict time separation.
        </div>
      )}
      {!d ? (
        <Waiting {...state} />
      ) : !eligible ? (
        <div className="panel empty">
          <h2>No eligible users</h2>
          <p>This audience is empty under the selected split.</p>
          <button onClick={() => setSlice("all_warm")}>Show warm users</button>
        </div>
      ) : (
        <>
          <div className="metrics">
            <Metric
              icon={<Users />}
              label="Eligible users"
              value={n(eligible)}
              hint={names[slice]}
            />
            <Metric
              icon={<Target />}
              label={"Best recall @" + k}
              value={pct(best("recall_at_k").recall_at_k, 2)}
              hint={leader("recall_at_k")}
            />
            <Metric
              icon={<ChartNoAxesCombined />}
              label={"Best NDCG @" + k}
              value={best("ndcg_at_k").ndcg_at_k.toFixed(4)}
              hint={leader("ndcg_at_k")}
            />
            <Metric
              icon={<Compass />}
              label="Widest coverage"
              value={pct(
                best("catalog_coverage_at_k").catalog_coverage_at_k,
                2,
              )}
              hint={leader("catalog_coverage_at_k")}
            />
          </div>
          <div className="compare">
            <section className="panel stack">
              <div className="between">
                <h2>Ranking quality</h2>
                <div className="seg">
                  <button
                    aria-pressed={metric === "recall"}
                    onClick={() => change("recall")}
                  >
                    Recall
                  </button>
                  <button
                    aria-pressed={metric === "ndcg"}
                    onClick={() => change("ndcg")}
                  >
                    NDCG
                  </button>
                </div>
              </div>
              <small>
                Mean {label}@{k} and 95% bootstrap interval · change vs{" "}
                {title(base).toLowerCase()}
              </small>
              <div className="intervals">
                {rows.map((r) => (
                  <div className="interval" key={r.algorithm} tabIndex={0}>
                    <span>{title(r.algorithm)}</span>
                    <div className="axis">
                      <i
                        style={{
                          left: pct(low(r) / max, 3),
                          width: pct((high(r) - low(r)) / max, 3),
                        }}
                      />
                      <b style={{ left: pct(point(r) / max, 3) }} />
                    </div>
                    <div className="stat">
                      <strong>
                        {metric === "recall"
                          ? pct(point(r), 2)
                          : point(r).toFixed(4)}
                      </strong>
                      <small>
                        {r.algorithm === base
                          ? "Baseline"
                          : metric === "recall"
                            ? delta(r.recall_delta_vs_baseline)
                            : (r.ndcg_delta_vs_baseline > 0 ? "+" : "") +
                              r.ndcg_delta_vs_baseline.toFixed(4)}
                      </small>
                    </div>
                    <span className="tip">
                      {title(r.algorithm)} · {label} interval{" "}
                      {metric === "recall" ? pct(low(r), 2) : low(r).toFixed(4)}{" "}
                      –{" "}
                      {metric === "recall"
                        ? pct(high(r), 2)
                        : high(r).toFixed(4)}
                    </span>
                  </div>
                ))}
                <div className="scale">
                  <div className="between">
                    {[0, 0.25, 0.5, 0.75, 1].map((x) => (
                      <span key={x}>
                        {metric === "recall" ? pct(max * x, 2) : n(max * x, 4)}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </section>
            <section className="panel stack">
              <h2>Catalog coverage</h2>
              <small>Share of training items recommended at least once</small>
              {rows.map((r) => (
                <div className="coverage" key={r.algorithm}>
                  <div className="between">
                    <span>{title(r.algorithm)}</span>
                    <strong>{pct(r.catalog_coverage_at_k, 2)}</strong>
                  </div>
                  <span className="meter">
                    <i
                      style={{
                        width: pct(
                          r.catalog_coverage_at_k /
                            (best("catalog_coverage_at_k")
                              .catalog_coverage_at_k || 1),
                        ),
                      }}
                    />
                  </span>
                </div>
              ))}
              <small>
                Bars scale to the widest coverage in this selection.
              </small>
            </section>
          </div>
          <div className="callout">
            <b>{names[slice]} · </b>
            {d.slice_description}{" "}
            {eligible < 50
              ? "The cohort is small. Use the intervals to assess uncertainty before choosing a model."
              : ""}{" "}
            {slice === "cold_user"
              ? "Users with no training history receive the popularity fallback."
              : ""}
          </div>
          <section className="panel">
            <h2>Recommendation profile</h2>
            <p>
              Hit rate counts users with at least one relevant result. Novelty
              measures how uncommon the results are. Diversity compares genres
              within each list.
            </p>
            <div className="tablebox">
              <table>
                <thead>
                  <tr>
                    {[
                      "Method",
                      "Hit rate",
                      "Precision",
                      "Novelty (bits)",
                      "Diversity",
                      "Popular items",
                      "Long tail",
                      "Fallback",
                    ].map((s) => (
                      <th key={s}>{s}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.algorithm}>
                      <td>{title(r.algorithm)}</td>
                      <td>{pct(r.hit_rate_at_k)}</td>
                      <td>{pct(r.precision_at_k)}</td>
                      <td>{n(r.novelty_at_k_bits, 3)}</td>
                      <td>{n(r.diversity_at_k, 3)}</td>
                      <td>{pct(r.head_rec_share)}</td>
                      <td>{pct(r.tail_rec_share)}</td>
                      <td>{pct(r.fallback_rate)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  );
}
const axes = {
  recall_at_k: "Recall",
  diversity_at_k: "Diversity",
  catalog_coverage_at_k: "Coverage",
};
function Explore({ m }: { m: Meta }) {
  const [algo, pick] = useState("factorization"),
    [metric, select] = useState<keyof typeof axes>("recall_at_k");
  const [nov, novel] = useState(0),
    [div, diverse] = useState(0);
  const state = useApi<{ points: Point[] }>(
    "/api/benchmark/tradeoff?k=10&algorithm=" + algo,
  );
  const points = state.data?.points ?? [];
  const grid = [...new Set(points.map((p) => p.novelty_weight))].sort(
    (a, b) => a - b,
  );
  const get = (x: number, y: number) =>
    points.find((p) => p.novelty_weight === x && p.diversity_weight === y)!;
  const active = get(nov, div),
    original = get(0, 0),
    min = Math.min(...points.map((p) => p[metric])),
    max = Math.max(...points.map((p) => p[metric]));
  return (
    <>
      <Heading
        over="Ranking experiment   /   Top 10"
        title="Re-ranking trade-offs"
        desc="Explore measured outcomes for warm users under the global time cutoff. Each cell represents one tested combination of weights."
      >
        {active && (
          <Export
            name="TasteMap weight sweep"
            run={m.run_id}
            context={
              title(algo) +
              " | Top 10 | Global cutoff | All warm users | MovieLens small, Harper & Konstan (2015)"
            }
            headers={[
              "Novelty weight",
              "Diversity weight",
              "Recall",
              "NDCG",
              "Coverage",
              "Novelty (bits)",
              "Diversity",
            ]}
            rows={points.map((p) => [
              p.novelty_weight,
              p.diversity_weight,
              p.recall_at_k,
              p.ndcg_at_k,
              p.catalog_coverage_at_k,
              p.novelty_at_k_bits,
              p.diversity_at_k,
            ])}
          />
        )}
      </Heading>
      <div className="between">
        <Select
          label="Ranking method"
          value={algo}
          onChange={pick}
          items={m.algorithms.map((v) => [v, title(v)])}
        />
        <div className="seg">
          {(Object.keys(axes) as (keyof typeof axes)[]).map((v) => (
            <button
              key={v}
              aria-pressed={metric === v}
              onClick={() => select(v)}
            >
              {axes[v]}
            </button>
          ))}
        </div>
      </div>
      {!active ? (
        <Waiting {...state} />
      ) : (
        <div className="two">
          <section className="panel stack">
            <h2>{axes[metric]} by weight</h2>
            <p>
              Select a cell. Columns increase novelty and rows increase
              diversity.
            </p>
            <div className="gridmap">
              <span>↓ / →</span>
              {grid.map((x) => (
                <b key={x}>{x}</b>
              ))}
              {grid.flatMap((y) => [
                <b key={"r" + y}>{y}</b>,
                ...grid.map((x) => {
                  const p = get(x, y);
                  return (
                    <button
                      key={x + "," + y}
                      className="cell"
                      aria-label={"Novelty " + x + ", diversity " + y}
                      aria-pressed={p === active}
                      title={axes[metric] + " " + pct(p[metric], 3)}
                      onClick={() => {
                        novel(x);
                        diverse(y);
                      }}
                      style={{
                        background:
                          "color-mix(in srgb,var(--accent) " +
                          (5 + (38 * (p[metric] - min)) / (max - min || 1)) +
                          "%,var(--surface))",
                      }}
                    >
                      {pct(p[metric], 1)}
                    </button>
                  );
                }),
              ])}
            </div>
            <small>
              Shading runs from {pct(min, 2)} to {pct(max, 2)} within this grid.
            </small>
          </section>
          <section className="panel stack">
            <div className="between">
              <h2>Selected weights</h2>
              <button
                onClick={() => {
                  novel(0);
                  diverse(0);
                }}
              >
                Reset
              </button>
            </div>
            <div className="row">
              <span className="chip">Novelty {nov}</span>
              <span className="chip">Diversity {div}</span>
            </div>
            <div className="tablebox">
              <table>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Original</th>
                    <th>Selected</th>
                  </tr>
                </thead>
                <tbody>
                  {(Object.keys(axes) as (keyof typeof axes)[]).map((k) => (
                    <tr key={k}>
                      <td>{axes[k]}</td>
                      <td>{pct(original[k], 2)}</td>
                      <td>{pct(active[k], 2)}</td>
                    </tr>
                  ))}
                  <tr>
                    <td>Novelty (bits)</td>
                    <td>{n(original.novelty_at_k_bits, 2)}</td>
                    <td>{n(active.novelty_at_k_bits, 2)}</td>
                  </tr>
                  <tr>
                    <td>Long-tail share</td>
                    <td>{pct(original.tail_rec_share)}</td>
                    <td>{pct(active.tail_rec_share)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p>
              The novelty weight rewards less popular movies. The diversity
              weight penalizes genre overlap with movies already selected.
              Changes in offline scores do not establish viewer satisfaction.
            </p>
          </section>
        </div>
      )}
    </>
  );
}
function Methods() {
  const state = useApi<Dataset>("/api/benchmark");
  if (!state.data) return <Waiting {...state} />;
  const d = state.data,
    s = d.split_summary,
    a = d.cold_start_audit,
    c = d.dataset_summary;
  return (
    <>
      <Heading
        over="Evidence and limitations"
        title="How the benchmark works"
        desc={
          "The global holdout separates training from evaluation at " +
          s.cutoff_timestamp_utc.slice(0, 10) +
          " UTC. Ratings of " +
          d.relevance_threshold +
          " stars or higher count as relevant."
        }
      />
      <div className="metrics">
        <Metric
          label="Ratings"
          value={n(c.n_ratings)}
          hint={n(c.n_users) + " users"}
        />
        <Metric
          label="Movies"
          value={n(c.n_movies_catalog)}
          hint="MovieLens small"
        />
        <Metric
          label="Training ratings"
          value={n(s.n_train_events)}
          hint="Before or at cutoff"
        />
        <Metric
          label="Test ratings"
          value={n(s.n_test_events)}
          hint="After cutoff"
        />
      </div>
      <div className="two">
        <section className="panel prose">
          <h2>Cold-start audit</h2>
          <p>
            Only {n(s.n_warm_eval_users)} users with relevant test ratings also
            appear in training. The other {n(s.n_cold_eval_users)} users account
            for {pct(a.cold_user_positive_event_share)} of positive test events.
            For users without history, every method recommends popular movies.
          </p>
          <p>
            Of {n(a.total_test_items)} test movies, {n(a.cold_item_count)} had
            never appeared in training. Those items stay in the evaluation. A
            training-only catalog could recover at most{" "}
            {pct(a.warm_item_recall_ceiling)} of positive test events overall.
          </p>
          <h2>What counts as a hit?</h2>
          <p>
            Recall is the fraction of a user’s relevant test items found in the
            top K. NDCG rewards placing relevant titles earlier in the list. The
            charts average users and show 95% percentile intervals from{" "}
            {n(d.bootstrap_samples)} bootstrap samples. A difference in means
            alone does not establish superiority.
          </p>
        </section>
        <section className="panel prose">
          <h2>Ranking methods</h2>
          <p>
            <b>Popularity</b> ranks movies by positive training feedback and
            supplies the cold-start fallback.
          </p>
          <p>
            <b>Item similarity</b> uses cosine similarity between rating
            patterns, discounting weak overlap.
          </p>
          <p>
            <b>Factorization</b> uses a truncated singular value decomposition
            of the positive-feedback matrix to score unseen items in a smaller
            latent space.
          </p>
          <h2>Data and scope</h2>
          <p>
            The global split protects against future information. The per-user
            split provides a sensitivity check. Interactive recommendations use
            a separate refit on the full local sample.
          </p>
          <p>
            <a href="https://grouplens.org/datasets/movielens/latest/">
              GroupLens MovieLens small
            </a>{" "}
            ·{" "}
            <a href="https://doi.org/10.1145/2827872">
              Harper &amp; Konstan (2015)
            </a>
            . Research use only. No endorsement by GroupLens or the University
            of Minnesota.
          </p>
        </section>
      </div>
    </>
  );
}
mount(<App />);
