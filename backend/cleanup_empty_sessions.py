"""
One-time maintenance script: remove empty/duplicate chat sessions.

Background: earlier versions could create a fresh "New Chat" session on
every app/container restart. Those never got a message, so they sit in
Mongo as duplicates with the default title. The restart-loads-most-recent
fix (db.get_most_recent_session_id) stops NEW duplicates from appearing,
but it can't remove the ones already there -- that's what this does.

A session is considered empty if it has zero rows in the messages
collection. Empty sessions are deleted (their titles are still the
placeholder, so nothing meaningful is lost).

Usage (from the backend/ directory, same env as the API):

    python cleanup_empty_sessions.py          # dry run -- only reports
    python cleanup_empty_sessions.py --apply   # actually delete
"""

import sys

import db


def find_empty_session_ids() -> list[str]:
    dbh = db.get_db()
    empty = []
    for s in dbh.sessions.find():
        if dbh.messages.count_documents({"session_id": s["_id"]}) == 0:
            empty.append(s["_id"])
    return empty


def main():
    apply = "--apply" in sys.argv

    empty_ids = find_empty_session_ids()
    if not empty_ids:
        print("No empty sessions found. Nothing to clean up.")
        return

    print(f"Found {len(empty_ids)} empty session(s):")
    for sid in empty_ids:
        print(f"  - {sid}")

    if not apply:
        print("\nDry run. Re-run with --apply to delete these sessions.")
        return

    result = db.get_db().sessions.delete_many({"_id": {"$in": empty_ids}})
    print(f"\nDeleted {result.deleted_count} empty session(s).")


if __name__ == "__main__":
    main()
