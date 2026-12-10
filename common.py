"""Shared settings for the figure-reuse screen.

Paths: everything is written under $SA_DATA (default ./data).
Database (optional): $SA_DSN, a PostgreSQL connection string for a local OpenAlex snapshot (tables work, authorship) and the
Retraction Watch dataset (table retraction_watch). Without it, works are fetched from the OpenAlex API and the
retraction-notice and author-overlap columns are left empty.
Network: anonymous requests with a generic User-Agent; nothing identifies the operator."""
import os, time, pathlib, urllib.request

DATA = pathlib.Path(os.environ.get('SA_DATA', 'data')).resolve()
UA = {'User-Agent': 'figure-screen/0.1'}


def get(url, tries=4):
    for i in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception as e:
            if getattr(e, 'code', 0) in (403, 404): return None   # the S3 bucket answers 403 for a key it does not hold
            time.sleep(3 * (i + 1))
    return None


def conn():
    """PostgreSQL connection from $SA_DSN, or None."""
    dsn = os.environ.get('SA_DSN')
    if not dsn: return None
    import psycopg
    c = psycopg.connect(dsn, autocommit=True)
    if os.environ.get('SA_SCHEMA'): c.execute(f"set search_path = {os.environ['SA_SCHEMA']}")
    return c
