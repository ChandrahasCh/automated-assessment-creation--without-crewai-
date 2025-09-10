from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Callable

from knowledge import load_catalog, trait_duration_map
from llm import AsyncLLM
from models import FinalOutput


JOB_DESC_SYSTEM = """
You are an HR and technical writing expert. Write a concise, accurate job description for the given role.
Limit to 150-250 words.
""".strip()


TRAIT_LIST_SYSTEM = """
You are an occupational psychologist. Given a role and its job description, list the most relevant traits
(technical, personality, cognitive, reasoning, english language, motives). Respond as a comma-separated list of short trait names.
Avoid verbosity.
""".strip()


SUGGEST_MATCH_SYSTEM = """
You are given a list of candidate trait names and a catalog of available traits identified by IDs.
Return a JSON with keys 'suggested_traits' (list of trait IDs only) and 'reasoning' (concise explanation).
Only include IDs that exist in the catalog.
Select traits across different modules where relevant, not overly concentrating in a single module unless justified by the role and JD.
""".strip()


OPTIMIZE_SYSTEM = """
You are optimizing a list of trait IDs under a total duration constraint (in minutes).
Given a set of candidate trait IDs with durations (some modules share time except 'mob-42' which stacks),
return a JSON with 'suggested_traits' and 'reasoning'. Start with all; if over time, drop the least relevant.
Be decisive and keep within the limit.

If we are way below the limit, you can consider adding traits to the list. But do not add traits just to meet the linit. Only add traits if you have a good reason to do so.
Aim for appropriate coverage across modules where it improves assessment quality for the role; avoid unnecessary clustering in one module.
""".strip()


REASON_TRAITS_SYSTEM = """
You are an occupational psychologist writing a concise, role-specific justification.
Given a job role, its job description, and a final list of trait IDs with names and brief descriptions,
explain why these traits are the best fit for assessing the candidate for this role.
Keep it focused, 4-6 sentences, and avoid boilerplate.
""".strip()


@dataclass
class AsyncAssessmentPipeline:
    catalog_csv: Path
    model: str = "gpt-4o-mini"

    async def run(self, role: str, duration_minutes: int, job_description: str | None = None, log_callback: Optional[Callable[[str, str], None]] = None) -> FinalOutput:
        traits = load_catalog(self.catalog_csv)
        trait_map = trait_duration_map(traits)
        llm = AsyncLLM(model=self.model)

        if not job_description:
            jd = await llm.chat(JOB_DESC_SYSTEM, f"Role: {role}")
            if log_callback:
                log_callback("job_description", jd)
        else:
            jd = job_description

        trait_list_csv = await llm.chat(
            TRAIT_LIST_SYSTEM,
            f"Role: {role}\nJob Description:\n{jd}"
        )
        if log_callback:
            log_callback("trait_list", trait_list_csv)

        # Provide richer catalog context to help the model map names->IDs and consider modules
        catalog_view = "\n".join([
            f"{t.trait_id}: {t.trait_name} (factor={t.factor_name}, module={t.measured_in})" for t in traits
        ])
        match_json = await llm.chat(
            SUGGEST_MATCH_SYSTEM,
            (
                "Candidate trait names (comma-separated):\n" + trait_list_csv +
                "\n\nCatalog (id: name):\n" + catalog_view
            ),
        )
        if log_callback:
            log_callback("match_ids", match_json)

        suggested_ids: List[str] = []
        reasoning_match = ""
        try:
            payload = json.loads(match_json)
            if isinstance(payload, dict):
                suggested_ids = [tid for tid in payload.get("suggested_traits", []) if tid in trait_map]
                reasoning_match = payload.get("reasoning", "")
        except Exception:
            pass

        # Build a general relevance scoring from the trait list tokens (used for filtering additions)
        def tokenize(s: str) -> set[str]:
            return set(
                x for x in (
                    s.replace("-", " ").replace("_", " ")
                     .replace("/", " ").replace(",", " ")
                     .lower().split()
                ) if len(x) > 2
            )

        lowered = [s.strip().lower() for s in trait_list_csv.split(",") if s.strip()]
        query_tokens = [tokenize(s) for s in lowered]
        # include factor name tokens to improve relevance
        trait_tokens = {t.trait_id: (tokenize(t.trait_name) | tokenize(t.factor_name)) for t in traits}

        def relevance_score(tid: str) -> float:
            toks = trait_tokens.get(tid, set())
            if not toks:
                return 0.0
            score_val = 0.0
            for qt in query_tokens:
                inter = len(qt & toks)
                if inter:
                    score_val += inter / max(1, len(qt))
            return score_val

        if not suggested_ids:
            # fallback: heuristic name matching using tokens
            name_to_id = {t.trait_name.lower(): t.trait_id for t in traits}
            for name in lowered:
                if name in name_to_id:
                    suggested_ids.append(name_to_id[name])
            if len(suggested_ids) < 5:
                scored: list[tuple[str, float]] = []
                for tid in trait_tokens.keys():
                    score = relevance_score(tid)
                    if score > 0:
                        scored.append((tid, score))
                scored.sort(key=lambda x: x[1], reverse=True)
                for tid, _ in scored[:10]:
                    if tid not in suggested_ids:
                        suggested_ids.append(tid)

        optimized_ids, total_secs = await self._llm_iterative_optimize(
            llm=llm,
            role=role,
            job_description=jd,
            initial_ids=suggested_ids,
            trait_map=trait_map,
            limit_minutes=duration_minutes,
            traits=traits,
            log_callback=log_callback,
            relevance_fn=relevance_score,
        )

        # Build role/JD-specific reasoning for chosen traits
        id_to_trait = {t.trait_id: t for t in traits}
        chosen_lines = []
        for tid in optimized_ids:
            t = id_to_trait.get(tid)
            if not t:
                continue
            line = f"{tid}: {t.trait_name} - {t.description or ''}"
            chosen_lines.append(line)
        chosen_block = "\n".join(chosen_lines)

        detailed_reason = await llm.chat(
            REASON_TRAITS_SYSTEM,
            (
                f"Role: {role}\n" +
                (f"Job Description:\n{jd}\n" if jd else "") +
                "\nChosen traits (id: name - brief):\n" + chosen_block
            )
        )
        if log_callback:
            log_callback("final_reasoning", detailed_reason)

        duration_str = self._format_hhmmss(total_secs)
        duration_note = f"Total duration: {duration_str} (limit {self._format_hhmmss(duration_minutes * 60)})."

        reasoning = (reasoning_match + "\n\n" + detailed_reason + "\n\n" + duration_note).strip()
        return FinalOutput(suggested_traits=optimized_ids, reasoning=reasoning)

    async def _llm_iterative_optimize(
        self,
        llm,
        role: str,
        job_description: str,
        initial_ids: List[str],
        trait_map: dict[str, Tuple[str, int]],
        limit_minutes: int,
        traits: List,
        max_iters: int = 3,
        log_callback: Optional[Callable[[str, str], None]] = None,
        relevance_fn: Optional[Callable[[str], float]] = None,
    ) -> Tuple[List[str], int]:
        limit_seconds = limit_minutes * 60

        def total_seconds(ids: List[str]) -> int:
            counted_modules = set()
            total = 0
            for tid in ids:
                if tid not in trait_map:
                    continue
                module, seconds = trait_map[tid]
                if module == "mob-42":
                    total += seconds
                elif module not in counted_modules:
                    total += seconds
                    counted_modules.add(module)
            return total

        # Start with the full initial set (deduplicated, valid)
        current = list(dict.fromkeys([t for t in initial_ids if t in trait_map]))
        if not current:
            return [], 0

        # Fast path: already within limit but we may try to add later
        if total_seconds(current) <= limit_seconds and total_seconds(current) > 0:
            pass

        # Build compact catalog view for LLM context
        id_to_name = {t.trait_id: t.trait_name for t in traits}
        id_to_desc = {t.trait_id: (t.description or "") for t in traits}

        # 1) Reduce if over time; otherwise skip directly to add phase
        if total_seconds(current) > limit_seconds:
            for _ in range(max_iters):
                # Provide current list, durations, and constraint; ask LLM to adjust
                current_desc = ", ".join([f"{tid}:{id_to_name.get(tid,'')}" for tid in current])
                # Provide per-id durations for transparency
                per_id = ", ".join([
                    f"{tid}={trait_map[tid][1]}s" for tid in current if tid in trait_map
                ])

                prompt = (
                    f"Role: {role}\n" +
                    (f"Job Description:\n{job_description}\n" if job_description else "") +
                    f"\nCurrent trait IDs with names:\n{current_desc}\n" +
                    f"Per-id durations (seconds): {per_id}\n" +
                    f"Constraint: {limit_minutes} minutes.\n" +
                    "Return JSON with 'suggested_traits' only (list of IDs). Keep best coverage for the role while meeting the limit."
                )

                try:
                    resp = await llm.chat(OPTIMIZE_SYSTEM, prompt)
                    if log_callback:
                        log_callback("opt_shrink_response", resp)
                    candidate_ids: List[str] = []
                    data = json.loads(resp)
                    if isinstance(data, dict) and isinstance(data.get("suggested_traits"), list):
                        candidate_ids = [tid for tid in data["suggested_traits"] if tid in trait_map]
                except Exception:
                    candidate_ids = []

                if not candidate_ids:
                    # fallback to deterministic trim
                    candidate_ids = current[:-1] if len(current) > 1 else current

                secs = total_seconds(candidate_ids)
                if secs <= limit_seconds and candidate_ids:
                    return candidate_ids, secs

                # If still over limit, trim deterministically and continue
                current = candidate_ids if candidate_ids else current
                while total_seconds(current) > limit_seconds and len(current) > 1:
                    current.pop()

        # 2) Add if sufficiently under time (conservative)
        under_seconds = limit_seconds - total_seconds(current)
        add_threshold = max(int(0.25 * limit_seconds), 300)  # require at least 25% slack or 5 minutes
        if under_seconds >= add_threshold:
            # available extras: prefer initial_ids first (in their order), then remaining catalog
            extras_pool = [tid for tid in initial_ids if tid in trait_map and tid not in current]
            # filter extras by relevance
            if relevance_fn is not None:
                extras_pool = [tid for tid in extras_pool if relevance_fn(tid) > 0]
            # do NOT expand to the whole catalog unless still very few relevant extras
            if len(extras_pool) < 3:
                more = [t.trait_id for t in traits if t.trait_id not in current and t.trait_id in trait_map]
                if relevance_fn is not None:
                    more = [tid for tid in more if relevance_fn(tid) > 0]
                # sort catalog extras by relevance descending and take top 50
                if relevance_fn is not None:
                    more = sorted(more, key=lambda tid: relevance_fn(tid), reverse=True)
                extras_pool.extend(more)
            # limit pool size for prompt brevity
            extras_pool = extras_pool[:50]

            # if still empty, nothing to add; return current
            if not extras_pool:
                return current, total_seconds(current)

            for _ in range(max_iters):
                if total_seconds(current) >= limit_seconds:
                    break
                current_desc = ", ".join([f"{tid}:{id_to_name.get(tid,'')}" for tid in current])
                extras_desc = ", ".join([f"{tid}:{id_to_name.get(tid,'')}" for tid in extras_pool])
                per_id = ", ".join([
                    f"{tid}={trait_map[tid][1]}s" for tid in current if tid in trait_map
                ])
                extras_per_id = ", ".join([
                    f"{tid}={trait_map[tid][1]}s" for tid in extras_pool if tid in trait_map
                ])
                prompt_add = (
                    f"Role: {role}\n" +
                    (f"Job Description:\n{job_description}\n" if job_description else "") +
                    f"\nCurrent trait IDs with names:\n{current_desc}\n" +
                    f"Available extras (ids:names):\n{extras_desc}\n" +
                    f"Per-id durations (seconds): {per_id}\n" +
                    f"Extras durations (seconds): {extras_per_id}\n" +
                    f"Constraint: {limit_minutes} minutes.\n" +
                    "Return JSON with 'suggested_traits' containing the full revised list (current + additions), staying within the limit and maximizing coverage."
                )

                try:
                    resp = await llm.chat(OPTIMIZE_SYSTEM, prompt_add)
                    if log_callback:
                        log_callback("opt_add_response", resp)
                    data = json.loads(resp)
                    candidate = []
                    if isinstance(data, dict) and isinstance(data.get("suggested_traits"), list):
                        candidate = [tid for tid in data["suggested_traits"] if tid in trait_map]
                        if relevance_fn is not None:
                            candidate = [tid for tid in candidate if relevance_fn(tid) > 0]
                except Exception:
                    candidate = []

                if not candidate:
                    # deterministic greedy add smallest-duration extras
                    # sort extras by effective contribution (module unique vs mob-42 stacking)
                    def effective_seconds(tid: str, chosen: list[str]) -> int:
                        mod, secs = trait_map[tid]
                        if mod == "mob-42":
                            return secs
                        # if module already present, extra cost is 0
                        existing_modules = {trait_map[x][0] for x in chosen if x in trait_map}
                        return 0 if mod in existing_modules else secs

                    # filter by relevance before sorting
                    filtered_extras = [e for e in extras_pool if (relevance_fn(e) > 0 if relevance_fn else True)]
                    extras_sorted = sorted(filtered_extras, key=lambda x: effective_seconds(x, current))
                    for e in extras_sorted:
                        if e in current:
                            continue
                        trial = current + [e]
                        if total_seconds(trial) <= limit_seconds:
                            current = trial
                    break

                secs = total_seconds(candidate)
                if secs <= limit_seconds and len(candidate) >= len(current):
                    current = candidate
                else:
                    # trim to fit while keeping order
                    while total_seconds(candidate) > limit_seconds and len(candidate) > 1:
                        candidate.pop()
                    if total_seconds(candidate) <= limit_seconds and len(candidate) >= len(current):
                        current = candidate

        return current, total_seconds(current)

    def _format_hhmmss(self, total_seconds: int) -> str:
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return f"{hours:01d}:{minutes:02d}:{seconds:02d}"


