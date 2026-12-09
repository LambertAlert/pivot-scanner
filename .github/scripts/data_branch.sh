#!/usr/bin/env bash
# data_branch.sh — move pipeline output between the job's checkout and the
# `data` branch, so main only ever gets code commits.
#
#   data_branch.sh pull           copy data/ and pivot_data.db from the data
#                                 branch into the working tree
#   data_branch.sh push <label>   publish data/ and pivot_data.db as a single
#                                 commit on the data branch (no parent, so the
#                                 branch never grows), if anything changed
#
# The workflow's concurrency group runs one job at a time, so each push
# replaces exactly the commit its pull started from (--force-with-lease).
set -euo pipefail

BRANCH="${DATA_BRANCH:-data}"
cmd="${1:-}"

remote_sha() {
  git ls-remote --heads origin "$BRANCH" | awk '{print $1}'
}

case "$cmd" in
  pull)
    sha="$(remote_sha)"
    if [ -z "$sha" ]; then
      # First run after the move: seed from the last main commit that still
      # held the data. The push at the end of the job creates the branch.
      echo "No '$BRANCH' branch yet; looking for the data in main's history."
      git fetch --quiet --deepen=500 origin
      if git cat-file -e "HEAD:pivot_data.db" 2>/dev/null; then
        src=HEAD
      else
        src="$(git rev-list -1 HEAD -- pivot_data.db)^"   # parent of the commit that removed it
      fi
      if ! git cat-file -e "$src:pivot_data.db" 2>/dev/null; then
        echo "::error::No '$BRANCH' branch on origin and no data found in main's history."
        exit 1
      fi
      rm -rf data pivot_data.db
      git archive "$src" -- data pivot_data.db | tar -x
      : > "${RUNNER_TEMP:-/tmp}/data_branch_base"
      echo "Seeded data from main@$(git rev-parse --short "$src"): $(find data -type f | wc -l) files."
      exit 0
    fi
    git fetch --quiet --depth=1 origin "refs/heads/$BRANCH"
    rm -rf data pivot_data.db
    git archive FETCH_HEAD -- data pivot_data.db | tar -x
    echo "$sha" > "${RUNNER_TEMP:-/tmp}/data_branch_base"
    echo "Restored data from $BRANCH@${sha:0:7}: $(find data -type f | wc -l) files."
    ;;

  push)
    label="${2:?usage: data_branch.sh push <label>}"
    base="$(cat "${RUNNER_TEMP:-/tmp}/data_branch_base" 2>/dev/null || true)"
    stage="$(mktemp -d)"
    cp -a data "$stage/data"
    [ -f pivot_data.db ] && cp pivot_data.db "$stage/"
    cat > "$stage/README.md" <<'MD'
# Pivot Scanner data

Written by the scheduled jobs in `.github/workflows/pipeline.yml` on `main`.
Each run replaces this branch with a single commit, so it holds only the
latest data. The dashboard downloads it through `data_sync.py`.
MD

    export GIT_INDEX_FILE="$(mktemp -u)"
    gitdir="$(git rev-parse --absolute-git-dir)"
    (cd "$stage" && git --git-dir="$gitdir" --work-tree=. add -A .)
    tree="$(git write-tree)"
    rm -f "$GIT_INDEX_FILE"; unset GIT_INDEX_FILE

    if [ -n "$base" ] && [ "$(git rev-parse "$base^{tree}" 2>/dev/null || true)" = "$tree" ]; then
      echo "No data changes to publish."
      exit 0
    fi

    commit="$(git -c user.name='GitHub Actions Bot' -c user.email='actions@github.com' \
      commit-tree "$tree" -m "data update [$label] $(date -u +%Y-%m-%dT%H:%MZ)")"
    if ! git push --force-with-lease="refs/heads/$BRANCH:$base" origin "$commit:refs/heads/$BRANCH"; then
      echo "::error::Could not publish to '$BRANCH': it moved since this job pulled it."
      exit 1
    fi
    echo "$commit" > "${RUNNER_TEMP:-/tmp}/data_branch_base"
    echo "Published $BRANCH@${commit:0:7} [$label]."
    ;;

  *)
    echo "usage: $0 pull | push <label>" >&2
    exit 2
    ;;
esac
