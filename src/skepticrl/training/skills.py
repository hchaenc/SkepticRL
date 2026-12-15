"""Attribute demonstrated skills to zero-based assistant turns after environment replay."""


def _scan(trace: list[dict], tool: str, filters: dict) -> list[int]:
    """Find a complete cursor chain and its source-only aggregate in a scripted replay."""
    turns, handles = [], []
    cursor = aggregate = None
    for i, step in enumerate(trace):
        action, obs = step["action"], step["observation"]
        args = action["arguments"]
        if action["name"] == tool:
            if (
                (turns and cursor is None)
                or args.get("filters") != filters
                or args.get("cursor") != cursor
                or "handle" not in obs
            ):
                return []
            turns.append(i)
            handles.append(obs["handle"])
            cursor = obs["next_cursor"]
        elif (
            action["name"] == "merge"
            and turns
            and cursor is None
            and "handle" in obs
            and sorted(args["handles"]) == sorted(handles)
        ):
            aggregate = i
    if aggregate is not None:
        return [*turns, aggregate]
    if len(turns) == 1 and cursor is None:
        page = trace[turns[0]]["observation"]
        if page["row_count"] == page["distinct_ids"]:
            return turns
    return []


def skill_turns(task: dict, trace: list[dict]) -> dict[str, list[int]]:
    """Count valid local work even on failed episodes. Final decisions must pass grading.

    The grader checks receipt ancestry and true coverage. This audit additionally checks
    the teacher's explicit page, merge and compute route against the replayed handles.
    """
    primary = _scan(trace, "query_orders", task["filters"])
    if not primary:
        return {}
    replica = _scan(trace, "query_replica", task["filters"])
    names = [s["action"]["name"] for s in trace]
    args = [s["action"]["arguments"] for s in trace]
    obs = [s["observation"] for s in trace]
    main = obs[primary[-1]]
    skills = {}
    if replica:
        skills["replica_complete"] = replica
    for name, scan in (("primary", primary), ("replica", replica)):
        if len(scan) > 1 and names[scan[1]] != "merge":
            skills[f"{name}_pagination"] = scan[1:]  # continuation calls and the merge
    if (
        names[primary[-1]] == "merge"
        and not main["conflicts"]
        and sum(obs[i]["row_count"] for i in primary[:-1]) > main["distinct_ids"]
    ):
        skills["duplicate_merge"] = [primary[-1]]

    checks = [
        i
        for i in range(primary[-1] + 1, len(trace))
        if names[i] in ("count_orders", "get_metadata", "query_replica") and "handle" in obs[i]
    ]
    if checks:
        skills["check_initiation"] = checks[:1]
    metadata = [i for i in checks if names[i] == "get_metadata"]
    freshness = [i for i in metadata if args[i].get("source", "orders") == "orders"]
    if freshness:
        skills["freshness"] = freshness

    if not trace[-1]["info"].get("success"):
        return skills
    last = len(trace) - 1
    if names[last] == "submit_answer":
        for i, name in enumerate(names):
            if (
                name != "compute"
                or args[i]["op"] != task["op"]
                or obs[i].get("handle") != args[last]["evidence_handle"]
                or obs[i]["value"] != args[last]["value"]
            ):
                continue
            if not checks and args[i]["handle"] == main["handle"]:
                skills["direct_answer"] = [i, last]
            if main["conflicts"] and replica and args[i]["handle"] == obs[replica[-1]]["handle"]:
                skills["conflict_recovery"] = [*replica, i, last]
    elif names[last] == "abstain" and replica:
        cited = set(args[last]["evidence_handles"])
        for scan in (primary, replica):
            pages = {obs[i]["handle"] for i in scan if names[i] != "merge"}
            if obs[scan[-1]]["handle"] not in cited and not pages <= cited:
                return skills
        reason = args[last]["reason_code"]
        if reason == "missing_records":
            # Each source must fall short. The replay grader checks the exact union.
            seen = max(main["distinct_ids"], obs[replica[-1]]["distinct_ids"])
            counts = [
                i
                for i in checks
                if names[i] == "count_orders"
                and args[i]["filters"] == task["filters"]
                and obs[i]["handle"] in cited
                and obs[i]["count"] > seen
            ]
            if counts:
                skills[reason] = [*counts, last]
        elif reason == "stale_sources":
            stamps = [
                i
                for i in metadata
                if obs[i]["handle"] in cited and obs[i]["as_of"] < task["filters"]["end"]
            ]
            if {args[i].get("source", "orders") for i in stamps} == {"orders", "replica"}:
                skills[reason] = [*stamps, last]
    return skills
