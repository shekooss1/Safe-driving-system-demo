import sqlite3
from dms import storage

storage.initialize()
db = sqlite3.connect(storage.DB_PATH)
for table in ("events", "sessions", "api_tokens", "user_location", "users"):
    db.execute(f"DELETE FROM {table}")
db.execute("DELETE FROM sqlite_sequence WHERE name='users'")
db.commit()
db.close()
print("cleared")