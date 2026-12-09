# Demo posts: SYNTHETIC, NOT REAL DATA

`demo_fake_seed.csv` holds 40 short posts written for this project in the **style** of common online hoaxes (health myths, giveaway scams, fake jobs, panic rumours, clickbait). They mention **no real people or real events**.

They exist only so the full pipeline runs before any real data is labelled. `build-dataset` adds them automatically **only while fewer than 30 real fake posts exist**, and marks them with `is_demo = True`. Models trained on them get near-perfect scores that mean nothing. Never report those numbers.
