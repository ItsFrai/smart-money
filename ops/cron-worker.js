// Outside scheduler for the nightly site update (a Cloudflare Worker with Cron Triggers).
// GitHub's own cron has skipped whole days, so this pokes the workflow from outside.
// NOT deployed by the site: you deploy it once by hand (see DEPLOY_GITHUB_PAGES.md, "Outside scheduler").
//
// It only asks GitHub to run update_site.yml with only_if_stale=true. The workflow's first job
// checks the LIVE site and does nothing if prices are already current, so extra pokes are cheap
// and three a night never make three builds.
// Secret needed: GITHUB_TOKEN = a fine-grained token for ItsFrai/smart-money with ONLY
// "Actions: Read and write" (nothing else). Never put the token in this file.

const REPO = "ItsFrai/smart-money";
const WORKFLOW = "update_site.yml";

async function dispatch(env) {
  const res = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GITHUB_TOKEN}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "smart-money-cron-worker",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ref: "main", inputs: { only_if_stale: "true" } }),
  });
  if (res.status !== 204) {
    // Throwing makes the failure show in the Worker's logs and the Cloudflare dashboard.
    throw new Error(`GitHub dispatch failed: ${res.status} ${await res.text()}`);
  }
  return res.status;
}

module.exports = {
  // Cron Triggers call this (schedule is in ops/wrangler.toml).
  async scheduled(event, env, ctx) {
    await dispatch(env);
  },
  // Opening the Worker URL does nothing, so nobody can trigger runs by visiting it.
  async fetch() {
    return new Response("smart-money cron worker: runs on a schedule only.", { status: 200 });
  },
};
