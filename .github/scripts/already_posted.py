"""Skip a report run when this period's report has already been posted.

A report job can now be started twice for the same period: once on time by the
external dispatcher (see dispatcher/README.md) and once, hours later, by GitHub's
own cron, which is kept as a backup. Whichever start comes first posts the
report; this check makes the later one stop before it posts a duplicate.

"Already posted" means: this same workflow has a successful run that was created
since the start of the current reporting period (the 1st of the month, or the
Monday of the week, on the report's own clock).

Reads from the environment:
  PERIOD           "month" or "week"
  TZ_OFFSET_HOURS  the report's clock as a fixed UTC offset, e.g. 8 for SGT, 0 for UTC
  FORCE            "true" to post regardless (the workflow_dispatch `force` input)
  EXPLICIT_PERIOD  set when the run was asked for a specific period; never skipped
  GH_TOKEN         the workflow's GITHUB_TOKEN (needs `actions: read`)

Writes `skip=true|false` to $GITHUB_OUTPUT. If the check itself fails it does
not skip: a duplicate post is better than a missing report.
"""

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone


def period_start_utc(period, offset_hours, now):
  local = now + timedelta(hours=offset_hours)
  midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
  if period == "month":
    start = midnight.replace(day=1)
  elif period == "week":
    start = midnight - timedelta(days=midnight.weekday())
  else:
    raise ValueError(f"PERIOD must be 'month' or 'week', got {period!r}")
  return start - timedelta(hours=offset_hours)


def earlier_successful_runs(since):
  repo = os.environ["GITHUB_REPOSITORY"]
  workflow_file = os.environ["GITHUB_WORKFLOW_REF"].split("@")[0].split("/")[-1]
  api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
  created = urllib.parse.quote(">=" + since.strftime("%Y-%m-%dT%H:%M:%SZ"))
  url = f"{api}/repos/{repo}/actions/workflows/{workflow_file}/runs?status=success&created={created}&per_page=20"
  request = urllib.request.Request(url, headers={
    "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
    "Accept": "application/vnd.github+json",
  })
  with urllib.request.urlopen(request, timeout=30) as response:
    runs = json.load(response)["workflow_runs"]
  this_run = os.environ.get("GITHUB_RUN_ID", "")
  return [r for r in runs if str(r["id"]) != this_run]


def decide(now=None):
  if os.environ.get("FORCE", "").strip().lower() == "true":
    return False, "Forced run: posting without checking for an earlier report."
  if os.environ.get("EXPLICIT_PERIOD", "").strip():
    return False, f"Run asked for {os.environ['EXPLICIT_PERIOD'].strip()}: posting without checking."

  period = os.environ["PERIOD"]
  offset = int(os.environ.get("TZ_OFFSET_HOURS", "0"))
  since = period_start_utc(period, offset, now or datetime.now(timezone.utc))
  try:
    runs = earlier_successful_runs(since)
  except Exception as error:  # fail open
    return False, f"Could not check earlier runs ({error}); posting anyway."

  if runs:
    first = runs[-1]
    return True, (
      f"This {period}'s report already posted: run {first['id']} ({first['event']}, "
      f"{first['created_at']}) {first['html_url']}. Skipping. "
      "Start the workflow by hand with force=true to post again."
    )
  return False, f"No successful run since {since:%Y-%m-%d %H:%M} UTC: posting."


def main():
  skip, reason = decide()
  print(reason)
  with open(os.environ["GITHUB_OUTPUT"], "a") as out:
    out.write(f"skip={'true' if skip else 'false'}\n")
  if "GITHUB_STEP_SUMMARY" in os.environ:
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
      summary.write(reason + "\n")


if __name__ == "__main__":
  main()
