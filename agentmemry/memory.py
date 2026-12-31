"""
memory.py: The main AgentMemry interface.
This is the only class most users will ever need to touch.

Quick start:
    from agentmemry import Memory

    mem = Memory()
    mem.add("User prefers concise answers")
    mem.add("Project uses FastAPI and PostgreSQL")

    results = mem.search("what backend stack are we using?")
    context = mem.get_context("what backend stack are we using?")
"""

from __future__ import annotations

from typing import Iterable, Optional, Union

from .dedupe import group_duplicates
from .embeddings import embed, to_bytes
from .fields import TimeLike, check_importance, normalize_tags, to_timestamp
from .retrieval import _check_recency_options, mmr_search, search
from .storage import MemoryStorage


class Memory:
    """
    Local-first agent memory.  All data lives in a SQLite file on disk.
    The first embedding may download model weights.

    Args:
        agent_id:   Namespace for this agent's memories. Use different IDs
                    for different agents sharing the same db file.
        db_path:    Path to the SQLite database file.
        model:      sentence-transformers model name for embeddings.
        top_k:      Default number of results returned by search().
        threshold:  Minimum similarity score (0–1) for search results.
    """

    def __init__(
        self,
        agent_id: str = "default",
        db_path: str = "agentmemry.db",
        model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        threshold: float = 0.15,
    ):
        self.agent_id = agent_id
        self.model = model
        self.top_k = top_k
        self.threshold = threshold
        self._storage = MemoryStorage(db_path)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def add(
        self,
        content: str,
        metadata: Optional[dict] = None,
        *,
        tags: Union[str, Iterable[str], None] = None,
        source: Optional[str] = None,
        importance: float = 0.5,
        created_at: Optional[TimeLike] = None,
    ) -> str:
        """
        Store a new memory.

        Args:
            content:   The text to remember (a fact, preference, event, etc.)
            metadata:  Optional dict of extra fields (e.g. {"ticket": 42}).
            tags:      Labels to filter by later. Stored in lowercase.
            source:    Where the memory came from (e.g. "user", "slack").
            importance: 0.0 (trivial) to 1.0 (critical). Stored and usable as
                       a filter; it does not change search ranking.
            created_at: When it happened, if not now. A datetime, date or
                       Unix timestamp. Useful when importing old notes.

        Returns:
            The unique memory ID (UUID string).
        """
        tags = normalize_tags(tags)
        importance = check_importance(importance)
        created = to_timestamp(created_at)
        vector = embed(content, self.model)
        blob = to_bytes(vector)
        memory_id = self._storage.insert(
            content=content,
            embedding=blob,
            agent_id=self.agent_id,
            metadata=metadata,
            tags=tags,
            source=source,
            importance=importance,
            created_at=created,
        )
        return memory_id

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        diverse: bool = False,
        *,
        tags: Union[str, Iterable[str], None] = None,
        match_all_tags: bool = False,
        source: Optional[str] = None,
        since: Optional[TimeLike] = None,
        until: Optional[TimeLike] = None,
        min_importance: Optional[float] = None,
        recency_weight: float = 0.0,
        half_life_days: float = 30.0,
    ) -> list[dict]:
        """
        Retrieve the most relevant memories for a query.

        Args:
            query:      Natural-language query string.
            top_k:      Override the default limit. Zero returns no results.
            threshold:  Override the default minimum similarity score.
            diverse:    If True, use Maximal Marginal Relevance to
                        return a more varied set of results.
            tags:       Only memories with at least one of these tags.
            match_all_tags: Require every tag instead of any one of them.
            source:     Only memories with exactly this source.
            since:      Only memories created at or after this time.
            until:      Only memories created before this time.
            min_importance: Only memories at least this important.
            recency_weight: How much newer memories are favoured, from 0.0
                        (not at all) to 1.0 (order by age only).
            half_life_days: Age at which the recency boost has halved.

        Returns:
            List of memory dicts (keys include id, content, metadata, tags,
            source, importance, score, rank_score, created_at,
            updated_at). "score" is always plain similarity; "rank_score" also
            includes recency and decides the order.
        """
        k = self.top_k if top_k is None else top_k
        if k < 0:
            raise ValueError("top_k must be non-negative")
        # Checked here too, so a bad value fails even with nothing to search.
        _check_recency_options(recency_weight, half_life_days)
        if k == 0:
            return []
        t = threshold if threshold is not None else self.threshold

        candidates = self._storage.get_for_ranking(
            self.agent_id,
            tags=normalize_tags(tags),
            match_all_tags=match_all_tags,
            source=source,
            since=to_timestamp(since),
            until=to_timestamp(until),
            min_importance=min_importance,
        )
        if not candidates:
            return []
        query_vec = embed(query, self.model)

        ranking = {"recency_weight": recency_weight, "half_life_days": half_life_days}
        if diverse:
            ranked = mmr_search(query_vec, candidates, top_k=k, threshold=t, **ranking)
        else:
            ranked = search(query_vec, candidates, top_k=k, threshold=t, **ranking)

        # Ranking used a light version of each row; load the winners in full.
        results = []
        for hit in ranked:
            row = self.get_by_id(hit["id"])
            if row is not None:  # another process may have just deleted it
                results.append({**row, "score": hit["score"], "rank_score": hit["rank_score"]})
        return results

    def get_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        prefix: str = "Relevant memory: ",
        separator: str = "\n",
        **search_options,
    ) -> str:
        """
        Return a formatted string of relevant memories ready to inject
        into a system prompt or context window.

        Example output:
            Relevant memory: User prefers concise answers
            Relevant memory: Project uses FastAPI and PostgreSQL

        Args:
            query:     The current user message or task description.
            top_k:     Number of memories to include.
            prefix:    String prepended to each memory line.
            separator: String between memory lines.
            search_options: Any other keyword argument of search(), such as
                       tags or since.

        Returns:
            A plain-text block you can prepend to any LLM prompt.
        """
        results = self.search(query, top_k=top_k, **search_options)
        if not results:
            return ""
        lines = [f"{prefix}{r['content']}" for r in results]
        return separator.join(lines)

    def update(
        self,
        memory_id: str,
        content: str,
        metadata: Optional[dict] = None,
        *,
        tags: Union[str, Iterable[str], None] = None,
        source: Optional[str] = None,
        importance: Optional[float] = None,
    ) -> bool:
        """
        Overwrite an existing memory's content and re-embed it.

        Args:
            memory_id: The ID returned by add().
            content:   New text content.
            metadata:  New metadata dict (replaces old one entirely).
            tags:      New tags. Leave out to keep the current ones, or pass
                       [] to remove them all.
            source:    New source. Leave out to keep the current one.
            importance: New importance. Leave out to keep the current one.

        Returns:
            True if the memory existed for this agent and was updated.
        """
        if tags is not None:
            tags = normalize_tags(tags)
        if importance is not None:
            importance = check_importance(importance)
        vector = embed(content, self.model)
        return self._storage.update(
            memory_id,
            content,
            to_bytes(vector),
            metadata,
            agent_id=self.agent_id,
            tags=tags,
            source=source,
            importance=importance,
        )

    def delete(self, memory_id: str) -> bool:
        """Remove one of this agent's memories. Returns True if it existed."""
        return self._storage.delete(memory_id, agent_id=self.agent_id)

    def forget(
        self,
        *,
        tags: Union[str, Iterable[str], None] = None,
        match_all_tags: bool = False,
        source: Optional[str] = None,
        since: Optional[TimeLike] = None,
        until: Optional[TimeLike] = None,
        max_importance: Optional[float] = None,
        dry_run: bool = False,
    ) -> list[dict]:
        """
        Delete every memory that matches all the given filters.

        Args:
            tags, match_all_tags, source, since, until: As in search().
            max_importance: Only memories at most this important.
            dry_run:   Return the matches without deleting them.

        Returns:
            The memories that were deleted (or would be, with dry_run).

        Raises:
            ValueError: If no filter is given (use clear() to delete
                       everything), if tags is an empty list, or if
                       max_importance is outside 0.0 to 1.0.
        """
        if all(v is None for v in (tags, source, since, until, max_importance)):
            raise ValueError("forget() needs at least one filter; use clear() to delete everything")
        # search() ignores an empty tag list. Here that would delete more than asked.
        if tags is not None:
            tags = normalize_tags(tags)
            if not tags:
                raise ValueError("forget() got an empty list of tags; leave tags out to match any")
        if max_importance is not None:
            max_importance = check_importance(max_importance)
        matches = self.get_all(
            tags=tags, match_all_tags=match_all_tags, source=source, since=since, until=until
        )
        if max_importance is not None:
            matches = [m for m in matches if m["importance"] <= max_importance]
        if not dry_run:
            self._storage.delete_many([m["id"] for m in matches], agent_id=self.agent_id)
        return matches

    def find_duplicates(self, threshold: float = 0.97) -> list[list[dict]]:
        """
        Group memories that say nearly the same thing, without changing them.

        Args:
            threshold: Similarity needed to count as a duplicate. Texts with
                       different numbers in them never count.

        Returns:
            A list of groups. The first memory in each group is the one
            deduplicate() would keep: the most important, then the newest.
        """
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be above 0.0 and at most 1.0, got {threshold}")
        return group_duplicates(self.get_all(), threshold)

    def deduplicate(self, threshold: float = 0.97) -> list[dict]:
        """
        Delete near-identical memories, keeping one from each group.
        The kept memory gains the tags of the ones removed. Similar wording can
        still mean different things, so check find_duplicates() first if the
        data matters.

        Returns:
            The memories that were deleted.
        """
        removed = []
        for keeper, *extras in self.find_duplicates(threshold):
            tags = normalize_tags([t for m in (keeper, *extras) for t in m["tags"]])
            if tags != keeper["tags"]:
                self._storage.set_tags(keeper["id"], tags, agent_id=self.agent_id)
            removed += extras
        self._storage.delete_many([m["id"] for m in removed], agent_id=self.agent_id)
        return removed

    def clear(self):
        """Delete all memories for this agent."""
        self._storage.clear(self.agent_id)

    def get_all(
        self,
        *,
        tags: Union[str, Iterable[str], None] = None,
        match_all_tags: bool = False,
        source: Optional[str] = None,
        since: Optional[TimeLike] = None,
        until: Optional[TimeLike] = None,
        min_importance: Optional[float] = None,
    ) -> list[dict]:
        """
        Return this agent's memories, newest first.
        Takes the same filters as search(); with none, returns everything.
        """
        return self._storage.get_all(
            self.agent_id,
            tags=normalize_tags(tags),
            match_all_tags=match_all_tags,
            source=source,
            since=to_timestamp(since),
            until=to_timestamp(until),
            min_importance=min_importance,
        )

    def get_by_id(self, memory_id: str) -> Optional[dict]:
        """Fetch one of this agent's memories by its ID, or None."""
        return self._storage.get_by_id(memory_id, agent_id=self.agent_id)

    # ------------------------------------------------------------------
    # Stats / introspection
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """Return basic stats about the memory store."""
        all_mems = self.get_all()
        return {
            "agent_id": self.agent_id,
            "total_memories": len(all_mems),
            "db_path": str(self._storage.db_path),
            "model": self.model,
        }

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"Memory(agent_id={s['agent_id']!r}, "
            f"memories={s['total_memories']}, "
            f"db={s['db_path']!r})"
        )

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._storage.close()
