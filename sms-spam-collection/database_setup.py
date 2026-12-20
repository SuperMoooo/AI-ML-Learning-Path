import sqlite3

ROOT = "sms-spam-collection"

conn = sqlite3.connect(f"{ROOT}/sms-spam.db")
cur = conn.cursor()

cur.execute("""
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        label TEXT NOT NULL,
        message TEXT NOT NULL
        )
""")
conn.commit()


with open(f"{ROOT}/SMSSpamCollection", encoding="utf-8") as spam_file:
    for line in spam_file:
        label, message = line.rstrip("\n").split("\t", 1)
        cur.execute(
            "INSERT INTO messages (label, message) VALUES (?, ?)", (label, message)
        )

conn.commit()
conn.close()
