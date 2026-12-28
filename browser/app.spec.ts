import { test, expect } from "@playwright/test";
import { capture, downloads, layout, theme } from "./check";
test("chronological results, baseline, cohort, exports and uncertainty", async ({
  page,
  request,
}, info) => {
  const response = await (await request.get("/api/benchmark/compare")).json();
  await page.goto("/");
  const rows = page.locator(".interval");
  await expect(rows).toHaveCount(response.rows.length);
  await expect(page.locator(".metric strong").first()).toHaveText(
    String(response.rows[0].n_users),
  );
  await expect(rows.first()).toContainText(
    (response.rows[0].recall_at_k * 100).toFixed(2) + "%",
  );
  await capture(page, info.project.name);
  await downloads(page, response.run_id);
  await page.getByRole("button", { name: "NDCG", exact: true }).click();
  await rows.first().focus();
  await expect(rows.first().locator(".tip")).toContainText(
    response.rows[0].ndcg_ci_low.toFixed(4),
  );
  await page.getByRole("button", { name: "20", exact: true }).click();
  await page.getByLabel("Baseline").selectOption("factorization");
  await expect(rows.last()).toContainText("Baseline");
  await page.getByLabel("Audience").selectOption("cold_user");
  await expect(page.getByText(/popularity fallback/)).toBeVisible();
  await page
    .getByLabel("Evaluation split")
    .selectOption("per_user_chronological");
  await expect(page.getByText("No eligible users")).toBeVisible();
  await page.getByText("Show warm users").click();
  await expect(rows).toHaveCount(response.rows.length);
  await theme(page);
});
test("re-ranking sweep and cold-start audit", async ({ page, request }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Re-ranking" }).click();
  await expect(page.locator(".cell")).toHaveCount(25);
  await page
    .getByRole("button", { name: "Novelty 0.5, diversity 0.75" })
    .click();
  await expect(page.getByText("Diversity 0.75", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Coverage", exact: true }).click();
  await page.getByLabel("Ranking method").selectOption("item_similarity");
  const points = await (
    await request.get("/api/benchmark/tradeoff?k=10&algorithm=item_similarity")
  ).json();
  const match = points.points.find(
    (p: any) => p.novelty_weight === 0.5 && p.diversity_weight === 0.75,
  );
  await expect(page.locator("tbody tr").nth(2).locator("td").last()).toHaveText(
    (match.catalog_coverage_at_k * 100).toFixed(2) + "%",
  );
  await layout(page);
  await page.getByRole("button", { name: "Methods" }).click();
  await expect(page.getByText("Cold-start audit")).toBeVisible();
  await layout(page);
});
test("recommender respects data availability", async ({ page, request }) => {
  const meta = await (await request.get("/api/meta")).json();
  await page.goto("/");
  await page.getByRole("button", { name: "Recommender", exact: true }).click();
  if (!meta.local_model_ready) {
    await expect(page.locator("code")).toContainText(
      "uv run tastemap bootstrap",
    );
    await expect(page.getByRole("searchbox")).toHaveCount(0);
    await layout(page);
    await page.getByText("View benchmark").click();
    await expect(page.locator(".interval")).toHaveCount(3);
    return;
  }
  await page.getByRole("searchbox").fill("the");
  const found = await (
    await request.get("/api/movies/search?q=the&limit=8")
  ).json();
  const choices = page.locator(".choices button");
  await expect(choices.first()).toContainText(found.items[0].title);
  await choices.first().click();
  await page.getByLabel("Algorithm").selectOption("item_similarity");
  await page
    .getByRole("slider", { name: "Novelty", exact: true })
    .press("ArrowRight");
  await page
    .getByRole("slider", { name: "Diversity", exact: true })
    .press("ArrowRight");
  await page
    .getByRole("slider", { name: "List size", exact: true })
    .press("ArrowRight");
  const results = page.locator("details");
  await expect(results).toHaveCount(11);
  const ranked = await (
    await request.post("/api/recommend", {
      data: {
        seed_movie_ids: [found.items[0].movie_id],
        algorithm: "item_similarity",
        k: 11,
        novelty: 0.05,
        diversity: 0.05,
      },
    })
  ).json();
  await expect(results.first()).toContainText(ranked.recommendations[0].title);
  await results.first().locator("summary").click();
  await expect(results.first().locator(".callout")).toBeVisible();
  await layout(page);
  await page.locator(".seeds button").first().click();
  await expect(page.getByText("Pick at least one movie")).toBeVisible();
});
