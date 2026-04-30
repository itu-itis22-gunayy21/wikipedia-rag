import sqlite3
import os

DB_PATH = "data/wikipedia.db"

if not os.path.exists(DB_PATH):
    print("❌ Database not found")
    exit()

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# tabloları listele
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()

print("Tables in DB:", tables)

# en kritik kontrol: veri var mı
cursor.execute("SELECT COUNT(*) FROM sqlite_master;")
total_tables = cursor.fetchone()[0]

# chunk sayısını bulmaya çalış
chunk_count = 0
for table in tables:
    try:
        cursor.execute(f"SELECT COUNT(*) FROM {table[0]}")
        count = cursor.fetchone()[0]
        print(f"{table[0]}: {count} rows")
        chunk_count += count
    except:
        pass

print("\nTotal rows across tables:", chunk_count)

if chunk_count > 1000:
    print("\nREADY: core submission checks passed.")
else:
    print("\n❌ Data seems insufficient.")

conn.close()