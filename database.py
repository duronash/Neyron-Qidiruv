import sqlite3

def save(rows):
    with sqlite3.connect('data/corpus.db') as c:
        c.execute('CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, text TEXT)')
        c.executemany('INSERT OR REPLACE INTO documents VALUES (?,?)',[(r['id'],r['text']) for r in rows])
