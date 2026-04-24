import psycopg2
conn = psycopg2.connect(
    host="localhost", port=5433,
    dbname="amazon_semantic",
    user="postgres", password="postgres"
)
with conn, conn.cursor() as cur:
    cur.execute("SELECT current_database(), version();")
    print(cur.fetchone())
print("Connected OK")
