"""Record one built pair table in this recipe's input identity.

The launcher refuses to train on a table whose parsed pairs, splits or ordered encoder
inputs differ from what this recipe recorded, which is what makes a returned fit traceable
to an input. That record therefore has to be produced from the built table itself rather
than written by hand, and adding a table to the recipe has to be an operation someone can
repeat and check.

This reads a built table from ``Code/stage4/data/pairs/<name>/``, derives its table record,
its three splits under the recipe's split seed and each side's ordered encoder inputs, and
writes the entry into ``input-identity.json`` beside the tables already there. No encoder
weights are loaded: the fingerprint is over the strings an encoder would read, so this runs
on a laptop in a second.

Usage, from the repository root:

    python -B execution/arcc/pair_tables/record_table_identity.py robin-rna
    python -B execution/arcc/pair_tables/record_table_identity.py robin-rna --check

``--check`` recomputes the entry and reports whether the stored one still matches, without
writing. Run it after rebuilding a table to find out whether the recorded identity went
stale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

RECIPE = Path(__file__).resolve().parent
REPO = RECIPE.parents[2]
IDENTITY = RECIPE / "input-identity.json"
TABLES_DIR = REPO / "Code/stage4/data/pairs"


def pinned_revisions(record):
    """The revision each encoder is already recorded at, which a new table has to match.

    One recipe embeds one encoder from one commit, whichever table is being read: a second
    revision in the same workspace would make two tables' caches incomparable. ESM-2 150M is
    pinned here at the commit the RPI2241 extraction used rather than at the registry's, so
    the recorded entries, not the registry, are what a new table is held to.
    """
    revisions = {}
    for table, entry in record["tables"].items():
        for side in entry["entities"].values():
            previous = revisions.setdefault(side["encoder"], side["revision"])
            if previous != side["revision"]:
                raise ValueError(f"{side['encoder']} is recorded at two revisions; fix "
                                 f"{IDENTITY.name} before adding a table")
    return revisions


def entry_for(name, *, split_seed, max_tokens, pinned=None):
    """The recorded identity of one built table: what it is, how it splits, what it reads."""
    sys.path.insert(0, str(REPO / "Code"))
    from shared_code.fusion import entity_embeddings, pair_sources, pair_study, pair_tasks

    frame = pair_sources.read_pair_dataset(TABLES_DIR / name)
    if frame.name != name:
        raise ValueError(f"{name}: the built table calls itself {frame.name!r}")
    splits = {held: pair_tasks.disjoint_split(frame, held_out=held, seed=split_seed)
              for held in pair_tasks.HELD_OUT}
    entities, reading = {}, {}
    for side in pair_tasks.SIDES:
        encoder = entity_embeddings.encoder_for(frame.modality(side))
        names, texts = entity_embeddings.inputs_for(encoder, frame.sequences(side))
        revision = (pinned or {}).get(encoder.key, encoder.revision)
        if revision is None:
            raise ValueError(f"{encoder.key} has no recorded or registered revision to pin")
        limit = entity_embeddings.token_limit(encoder, max_tokens)
        # The stored entry holds exactly what the launcher checks, in the shape the recipe's
        # other tables already use. The token counts are reported to the person running this
        # and belong in the recipe's guide, not in the identity the launcher compares.
        entities[side] = {"modality": frame.modality(side), "encoder": encoder.key,
                          "checkpoint": encoder.checkpoint, "revision": revision,
                          "entities": len(names),
                          "input_sha256": entity_embeddings.identity_fingerprint(names, texts)}
        reading[side] = {"token_limit": limit,
                         "at_token_limit": sum(1 for text in texts if len(text) >= limit)}
    return {"table": pair_study.table_record(frame),
            "recorded_splits": {held: pair_study.split_record(split)
                                for held, split in splits.items()},
            "entities": entities}, reading


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", help="the built table's folder name under Code/stage4/data/pairs")
    parser.add_argument("--check", action="store_true",
                        help="compare with the stored entry instead of writing it")
    options = parser.parse_args(argv)

    record = json.loads(IDENTITY.read_bytes())
    entry, reading = entry_for(options.table, split_seed=record["split_seed"],
                               max_tokens=record["config"]["max_tokens"],
                               pinned=pinned_revisions(record))
    stored = record["tables"].get(options.table)
    if options.check:
        if stored is None:
            raise SystemExit(f"{options.table} is not in {IDENTITY.name}")
        if stored != entry:
            differing = sorted(key for key in entry if stored.get(key) != entry[key])
            raise SystemExit(f"{options.table}: the built table no longer matches the recorded "
                             f"identity ({', '.join(differing)})")
        print(f"{options.table}: the built table matches the recorded identity.")
        return
    if stored is not None and stored != entry:
        print(f"{options.table}: replacing an entry that no longer matches the built table.")
    record["tables"][options.table] = entry
    IDENTITY.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    summary = entry["table"]
    rows = {held: split["rows"] for held, split in entry["recorded_splits"].items()}
    print(f"Recorded {options.table}: {summary['pairs']} pairs ({summary['kind']}), "
          f"{ {side: side_entry['encoder'] for side, side_entry in entry['entities'].items()} }")
    for held, counts in rows.items():
        print(f"  {held} held out: {counts}")
    for side, side_entry in entry["entities"].items():
        counts = reading[side]
        print(f"  {side}: {side_entry['entities']} entities, "
              f"{counts['at_token_limit']} at the {counts['token_limit']}-token limit")


if __name__ == "__main__":
    main()
