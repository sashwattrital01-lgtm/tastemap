import { useState } from "react";
import { Plus, X, SlidersHorizontal } from "lucide-react";
import {
  useApi,
  useDebounce,
  useResult,
  request,
  query,
  n,
  pct,
  title,
  Heading,
  Select,
  Slider,
  Waiting,
  Metric,
} from "./shared";
type Control = { min: number; max: number; step: number; default: number };
type Controls = {
  k_control: Control;
  novelty_control: Control;
  diversity_control: Control;
  max_seed_movies: number;
  algorithm_default: string;
  algorithms: string[];
};
type Film = {
  movie_id: number;
  title: string;
  genres: string[];
  positive_count: number;
  year: number | null;
  mean_rating: number | null;
  rating_count: number;
};
type Rec = Film & {
  rank: number;
  reason: string;
  novelty_bits: number;
  base_score: number;
  diversity_penalty: number;
  final_score: number;
  shared_genres: string[];
  matched_seeds: { seed_title: string; similarity: number }[];
};
type Ranking = {
  recommendations: Rec[];
  slate_summary: {
    used_popularity_fallback: boolean;
    cold_seed_ids: number[];
    mean_novelty_bits: number;
    intra_list_diversity: number;
    tail_share: number;
  };
};
export function Recommender({
  ready,
  back,
}: {
  ready: boolean;
  back: () => void;
}) {
  const s = useApi<Controls>(ready ? "/api/controls" : null);
  if (!ready)
    return (
      <>
        <Heading
          over="Local setup"
          title="Build a personal movie list"
          desc="The public download contains the aggregate benchmark. Enable title search and personalized lists by preparing the official MovieLens sample on this computer."
        />
        <section className="panel prose stack">
          <h2>Enable the local recommender</h2>
          <p>
            From the project directory, stop the dashboard and run these
            commands. The first command downloads data from GroupLens, and the
            second fits a model on the local catalog. For Docker users, follow
            the native setup in the README for this mode.
          </p>
          <code>
            {
              "uv run tastemap bootstrap\nuv run tastemap build\nuv run tastemap verify --strict-full\nuv run uvicorn serve:app --host 127.0.0.1 --port 8000"
            }
          </code>
          <p>
            Reload this page once the service starts. Keep local files and
            results private. Review the{" "}
            <a href="https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html">
              MovieLens research terms
            </a>{" "}
            before downloading.
          </p>
          <div className="row">
            <button onClick={back}>View benchmark</button>
            <button className="primary" onClick={() => location.reload()}>
              Check again
            </button>
          </div>
        </section>
      </>
    );
  return !s.data ? <Waiting {...s} /> : <Picker c={s.data} />;
}
function Picker({ c }: { c: Controls }) {
  const [term, search] = useState(""),
    [seeds, save] = useState<Film[]>([]),
    [genre, pick] = useState("");
  const [algo, set] = useState(c.algorithm_default),
    [novelty, novel] = useState(c.novelty_control.default),
    [diversity, diverse] = useState(c.diversity_control.default),
    [k, count] = useState(c.k_control.default);
  const genres = useApi<{ genres: { genre: string }[] }>("/api/movies/genres");
  const text = useDebounce(term, 220);
  const movies = useApi<{ items: Film[]; total_matches: number }>(
    "/api/movies/search?" + query({ q: text.trim(), genre, limit: 8 }),
  );
  const body = JSON.stringify({
    seed_movie_ids: seeds.map((s) => s.movie_id),
    algorithm: algo,
    k,
    novelty,
    diversity,
  });
  const stable = useDebounce(body, 200);
  const run = useResult<Ranking>(
    seeds.length && stable === body ? stable : null,
    (signal) =>
      request("/api/recommend", signal, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: stable,
      }),
  );
  const summary = run.data?.slate_summary;
  function remove(i: Film) {
    save(seeds.filter((s) => s.movie_id !== i.movie_id));
  }
  return (
    <>
      <Heading
        over="Full catalog   /   Local model"
        title="Your movie list"
        desc="Choose movies you enjoyed. The recommender scores unseen titles and adjusts the ranking as you change the weights. Selections reset when you leave this view."
      />
      <section className="panel stack">
        <div className="filters">
          <label className="field">
            Search by title
            <input
              type="search"
              value={term}
              placeholder="Type a few letters"
              maxLength={120}
              onChange={(e) => search(e.target.value)}
            />
          </label>
          {genres.data ? (
            <Select
              label="Genre"
              items={[
                ["", "All genres"],
                ...genres.data.genres.map((g) => g.genre),
              ]}
              value={genre}
              onChange={pick}
            />
          ) : (
            <Waiting {...genres} />
          )}
        </div>
        {!movies.data || term !== text ? (
          <Waiting {...movies} />
        ) : (
          <>
            <div className="between">
              <h3>Matches</h3>
              <small>
                {n(movies.data.total_matches)} found · showing{" "}
                {movies.data.items.length}
              </small>
            </div>
            <div className="choices">
              {movies.data.items.map((f) => {
                const selected = seeds.some((s) => s.movie_id === f.movie_id);
                return (
                  <button
                    key={f.movie_id}
                    aria-pressed={selected}
                    disabled={!selected && seeds.length >= c.max_seed_movies}
                    onClick={() => (selected ? remove(f) : save([...seeds, f]))}
                  >
                    {selected ? <X /> : <Plus />}
                    <span>
                      {f.title}
                      <small>{f.genres.join(" · ")}</small>
                    </span>
                  </button>
                );
              })}
            </div>
          </>
        )}
        <div className="row seeds">
          <b>
            Selected {seeds.length} / {c.max_seed_movies}
          </b>
          {seeds.map((i) => (
            <button
              key={i.movie_id}
              onClick={() => remove(i)}
              aria-label={"Remove " + i.title}
            >
              {i.title}
              <X />
            </button>
          ))}
        </div>
      </section>
      <div className="sidebar">
        <section className="panel stack">
          <h2 className="row">
            <SlidersHorizontal /> Ranking
          </h2>
          <Select
            label="Algorithm"
            value={algo}
            items={c.algorithms.map((a) => [a, title(a)])}
            onChange={set}
          />
          <Slider
            label="List size"
            min={c.k_control.min}
            max={c.k_control.max}
            step={c.k_control.step}
            value={k}
            onChange={count}
          />
          <Slider
            label="Novelty"
            min={c.novelty_control.min}
            max={c.novelty_control.max}
            step={c.novelty_control.step}
            value={novelty}
            caption={pct(novelty, 0)}
            onChange={novel}
          />
          <Slider
            label="Diversity"
            min={c.diversity_control.min}
            max={c.diversity_control.max}
            step={c.diversity_control.step}
            value={diversity}
            caption={pct(diversity, 0)}
            onChange={diverse}
          />
          <small>
            Novelty favors less popular movies. Diversity reduces repeated
            genres in the list.
          </small>
          <button
            onClick={() => {
              set(c.algorithm_default);
              count(c.k_control.default);
              novel(c.novelty_control.default);
              diverse(c.diversity_control.default);
            }}
          >
            Reset ranking
          </button>
        </section>
        {!seeds.length ? (
          <div className="panel empty">
            <h2>Pick at least one movie</h2>
            <p>Use the plus buttons above to build your list.</p>
          </div>
        ) : !run.data || !summary ? (
          <Waiting {...run} />
        ) : (
          <div className="stack">
            <div className="metrics">
              <Metric
                label="Results"
                value={run.data.recommendations.length}
                hint={title(algo)}
              />
              <Metric
                label="Novelty"
                value={n(summary.mean_novelty_bits, 2)}
                hint="Bits per movie"
              />
              <Metric
                label="Diversity"
                value={pct(summary.intra_list_diversity)}
                hint="Genre distance"
              />
              <Metric
                label="Long tail"
                value={pct(summary.tail_share)}
                hint="Share of results"
              />
            </div>
            {(summary.used_popularity_fallback ||
              summary.cold_seed_ids.length > 0) && (
              <div className="callout">
                {summary.cold_seed_ids.length > 0 && (
                  <span>
                    {summary.cold_seed_ids.length} selections have no positive
                    ratings.{" "}
                  </span>
                )}
                {summary.used_popularity_fallback &&
                  "The ranking uses popularity."}
              </div>
            )}
            <section className="panel stack">
              <div className="between">
                <h2>Ranked movies</h2>
                <small>Expand any title for evidence</small>
              </div>
              {run.data.recommendations.map((r) => (
                <details key={r.movie_id}>
                  <summary>
                    <b className="mono emph">#{r.rank}</b>
                    <span>
                      {r.title}
                      <small>{r.genres.join(" · ")}</small>
                    </span>
                    <strong className="mono">{n(r.final_score, 4)}</strong>
                  </summary>
                  <div className="callout">
                    <b>{title(r.reason)}</b> · Base score {n(r.base_score, 4)} ·
                    Novelty {n(r.novelty_bits, 2)} bits · Diversity penalty{" "}
                    {n(r.diversity_penalty, 3)}
                    <p>
                      {n(r.rating_count)} ratings averaging{" "}
                      {n(r.mean_rating, 2)} out of 5. Scores rank candidates and
                      do not predict star ratings.
                    </p>
                    {r.shared_genres.length > 0 && (
                      <p>Shared genres · {r.shared_genres.join(", ")}</p>
                    )}
                    {r.matched_seeds.map((s) => (
                      <p key={s.seed_title}>
                        {s.seed_title} · similarity {n(s.similarity, 3)}
                      </p>
                    ))}
                  </div>
                </details>
              ))}
            </section>
          </div>
        )}
      </div>
    </>
  );
}
